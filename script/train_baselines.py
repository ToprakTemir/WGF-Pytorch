import os
import hydra
import wandb
import numpy as np
from omegaconf import DictConfig, OmegaConf
from stable_baselines3 import SAC, PPO, TD3, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from wandb.integration.sb3 import WandbCallback

import gymnasium as gym
from env.gym_utils import make_async


class SB3CustomVecEnvAdapter(VecEnv):
    """
    Bridges your custom make_async vector environment with Stable Baselines3.
    It flattens multi-step observations and actions, sanitizes info dicts,
    and translates Gymnasium 5-tuples.
    """

    def __init__(self, venv, n_envs, flat_obs_dim, action_dim, act_steps):
        self.venv = venv
        self.action_dim = action_dim
        self.act_steps = act_steps

        obs_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(flat_obs_dim,), dtype=np.float32
        )

        flat_action_dim = action_dim * act_steps
        action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(flat_action_dim,), dtype=np.float32
        )

        super().__init__(n_envs, obs_space, action_space)

    def reset(self):
        obs = self.venv.reset()
        if isinstance(obs, tuple) and len(obs) == 2:
            obs = obs[0]
        return self._extract_and_flatten(obs)

    def step_async(self, actions):
        self.actions = actions.reshape(self.num_envs, self.act_steps, self.action_dim)

    def step_wait(self):
        step_returns = self.venv.step(self.actions)

        # 1. Unpack and handle 5-tuple vs 4-tuple
        if len(step_returns) == 5:
            obs, rewards, terminated, truncated, infos = step_returns
            # Ensure flat 1D arrays (num_envs,)
            dones = (terminated | truncated).flatten()
            truncated = truncated.flatten()

            info_list = self._sanitize_infos(infos, truncated)
        else:
            obs, rewards, dones, infos = step_returns
            dones = dones.flatten()

            info_list = self._sanitize_infos(infos, None)

        # Ensure rewards are flat 1D arrays (num_envs,) to prevent broadcasting errors
        rewards = rewards.flatten()

        return self._extract_and_flatten(obs), rewards, dones, info_list

    def _sanitize_infos(self, infos, truncated_array):
        """
        Forces arrays of shape (1,) into pure scalars and explicitly
        handles the TimeLimit.truncated key for SB3 bootstrapping.
        """
        info_list = []

        # Handle dict of arrays
        if isinstance(infos, dict):
            for i in range(self.num_envs):
                env_info = {}
                for k, v in infos.items():
                    val = v[i]
                    # Flatten 1D arrays/lists to pure python scalars
                    if isinstance(val, np.ndarray) and val.size == 1:
                        val = val.item()
                    elif isinstance(val, list) and len(val) == 1:
                        val = val[0]
                    env_info[k] = val

                # Explicitly inject the truncation flag for SB3
                if truncated_array is not None:
                    env_info["TimeLimit.truncated"] = bool(truncated_array[i])
                elif "TimeLimit.truncated" in env_info:
                    env_info["TimeLimit.truncated"] = bool(env_info["TimeLimit.truncated"])

                info_list.append(env_info)

        # Handle list of dicts
        else:
            for i in range(self.num_envs):
                env_info = infos[i].copy()
                # Ensure existing truncation keys are pure booleans
                if "TimeLimit.truncated" in env_info:
                    env_info["TimeLimit.truncated"] = bool(np.asarray(env_info["TimeLimit.truncated"]).item())

                # Explicitly inject the truncation flag for SB3 if 5-tuple was used
                if truncated_array is not None:
                    env_info["TimeLimit.truncated"] = bool(truncated_array[i])

                info_list.append(env_info)

        return info_list

    def _extract_and_flatten(self, obs):
        if isinstance(obs, list):
            states = np.stack([o['state'] for o in obs])
        else:
            states = obs['state']
        return states.reshape(self.num_envs, -1)

    def close(self):
        self.venv.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.venv, attr_name)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.venv, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return getattr(self.venv, method_name)(*method_args, **method_kwargs)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def setup_sb3_env(cfg, is_eval=False):
    n_envs = 1 if is_eval else cfg.env.n_envs
    env_type = cfg.env.get("env_type", None)

    raw_venv = make_async(
        cfg.env.name,
        env_type=env_type,
        num_envs=n_envs,
        asynchronous=True,
        max_episode_steps=cfg.env.max_episode_steps,
        wrappers=cfg.env.get("wrappers", None),
        robomimic_env_cfg_path=cfg.get("robomimic_env_cfg_path", None),
        shape_meta=cfg.get("shape_meta", None),
        use_image_obs=cfg.env.get("use_image_obs", False),
        render=cfg.env.get("render", False),
        render_offscreen=cfg.env.get("save_video", False),
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
        **cfg.env.specific if "specific" in cfg.env else {},
    )

    if not env_type == "furniture":
        seed = cfg.get("seed", 42)
        raw_venv.seed([seed + i for i in range(n_envs)])

    flat_obs_dim = cfg.obs_dim * cfg.cond_steps

    # Pass the action dimensions down to the new adapter
    sb3_venv = SB3CustomVecEnvAdapter(
        raw_venv,
        n_envs,
        flat_obs_dim,
        cfg.action_dim,
        cfg.act_steps
    )

    monitored_env = VecMonitor(sb3_venv)

    return monitored_env



@hydra.main(config_path=".", config_name="baseline_config")
def main(cfg: DictConfig):
    # -----------------------------------------
    # 1. Weights & Biases Initialization
    # -----------------------------------------
    # We pass the group from your config/CLI so your plotting script can find it

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        sync_tensorboard=True,
        name=f"{cfg.env_name}_{cfg.get('algorithm', 'SAC')}_{cfg.seed}"
    )

    # -----------------------------------------
    # 2. Environment Setup
    # -----------------------------------------
    train_env = setup_sb3_env(cfg, is_eval=False)
    eval_env = setup_sb3_env(cfg, is_eval=True)

    total_timesteps = cfg.train.n_train_itr * cfg.train.n_steps * cfg.env.n_envs

    # -----------------------------------------
    # 3. Callbacks Setup
    # -----------------------------------------
    # Callback 1: WandB (Saves models and captures hyperparams)
    wandb_callback = WandbCallback(
        gradient_save_freq=0,
        model_save_path=f"models/{run.id}",
        verbose=2,
    )

    # Callback 2: EvalCallback (Logs 'eval/mean_reward' periodically)
    # We set eval_freq to match your validation frequency in steps
    eval_freq = max(cfg.train.val_freq * cfg.train.n_steps // cfg.env.n_envs, 1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"models/{run.id}/best",
        log_path=f"logs/{run.id}/eval",
        eval_freq=eval_freq,
        deterministic=True,
        render=False
    )

    # Bundle callbacks
    callbacks = CallbackList([eval_callback, wandb_callback])

    # -----------------------------------------
    # 4. Initialize Algorithm
    # -----------------------------------------
    algo_str = cfg.get("algorithm", "SAC").upper()
    pi_arch = cfg.model.actor.mlp_dims
    qf_arch = cfg.model.critic.mlp_dims

    algo_kwargs = {
        "env": train_env,
        "tensorboard_log": f"runs/{run.id}",
        "seed": cfg.seed,
        "device": cfg.device
    }

    if algo_str == "SAC":
        model = SAC("MlpPolicy", policy_kwargs=dict(net_arch=dict(pi=pi_arch, qf=qf_arch)), **algo_kwargs)
    elif algo_str == "PPO":
        model = PPO("MlpPolicy", n_steps=cfg.train.n_steps, policy_kwargs=dict(net_arch=dict(pi=pi_arch, vf=qf_arch)),
                    **algo_kwargs)
    elif algo_str == "TD3":
        model = TD3("MlpPolicy", policy_kwargs=dict(net_arch=dict(pi=pi_arch, qf=qf_arch)), **algo_kwargs)
    elif algo_str == "DDPG":
        model = DDPG("MlpPolicy", policy_kwargs=dict(net_arch=dict(pi=pi_arch, qf=qf_arch)), **algo_kwargs)
    else:
        raise ValueError(f"Unknown algorithm: {algo_str}")

    # -----------------------------------------
    # 5. Train Model
    # -----------------------------------------
    print(f"Starting {algo_str} training for {total_timesteps} steps...")

    # The combination of sync_tensorboard=True and EvalCallback guarantees
    # 'eval/mean_reward' will appear exactly where your script expects it.
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
    )

    run.finish()


if __name__ == "__main__":
    main()