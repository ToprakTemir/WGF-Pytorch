import numpy as np
import torch
import logging
import einops
import wandb
import math
from copy import deepcopy
from torch import optim
import torch.nn.functional as F
from torch.distributions import Normal, Independent, kl_divergence

from util.timer import Timer
from agent.finetune.train_wpo_agent import TrainWPOAgent, ReplayBuffer
from model.diffusion.sampling import make_timesteps, extract

log = logging.getLogger(__name__)

# --- Replay Buffer ---
class DiffusionReplayBuffer:
    def __init__(self, obs_dim, act_dim, max_size=100000, device="cpu"):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.device = device

        self.k = np.zeros((max_size, 1), dtype=np.float32)
        self.obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.action = np.zeros((max_size, act_dim), dtype=np.float32) # Current noisy action
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, k, obs, action, reward, next_obs, done):
        # Handle vector env inputs
        n_samples = obs.shape[0]
        indices = np.arange(self.ptr, self.ptr + n_samples) % self.max_size

        self.k[indices] = k
        self.obs[indices] = obs
        self.action[indices] = action
        self.rewards[indices] = reward
        self.next_obs[indices] = next_obs
        self.dones[indices] = done

        self.ptr = (self.ptr + n_samples) % self.max_size
        self.size = min(self.size + n_samples, self.max_size)

    # YK: Ileride buraya `sadece su indeksten sonrasini samplela` tarzi 
    # bir sey koyabiliriz bence, finetune icin
    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.k[ind]).to(self.device),
            torch.FloatTensor(self.obs[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.rewards[ind]).to(self.device),
            torch.FloatTensor(self.next_obs[ind]).to(self.device),
            torch.FloatTensor(self.dones[ind]).to(self.device)
        )

class TrainWPODiffusionAgent(TrainWPOAgent):
    def __init__(self, cfg):
        super().__init__(cfg)

        self.ft_denoising_steps = cfg.ft_denoising_steps
        
        self.replay_buffer = DiffusionReplayBuffer(
            obs_dim=self.obs_dim * self.n_cond_step,      
            act_dim=self.action_dim * self.horizon_steps, 
            max_size=cfg.train.replay_buffer_size,
            device=self.device
        )

    def run(self):
        """
        Combination of PPO Data Collection (Diffusion Sampling) 
        and WPO Replay Buffer storage.
        """
        #prev_obs_venv = self.reset_env_all()
        # Initialization stuff

        # Main loop
        while self.itr < self.n_train_itr:

            eval_mode = self.itr % self.val_freq == 0 and not self.force_train
            if eval_mode:
                self.model.eval()
                # Run evaluation logic (simplified for brevity, usually involves separate rollout loop)
                pass
            else:
                self.model.train()
            
            # ==========================
            # 1. Collect data
            # ==========================
            # 1.1: Reset environment
            prev_obs_venv = self.reset_env_all() # ! I am a bit unsure about where this should come !

            # Reset env before iteration starts (1) if specified, (2) at eval mode, or (3) right after eval mode
            firsts_trajs = np.zeros((self.n_steps + 1, self.n_envs))
            #if self.reset_at_iteration or eval_mode or last_itr_eval: # Taken from DPPO
            #    prev_obs_venv = self.reset_env_all(options_venv=options_venv)
            #    firsts_trajs[0] = 1
            #else:
            #    # if done at the end of last iteration, the envs are just reset
            #    firsts_trajs[0] = done_venv

            # 1.2: Create buffers
            obs_trajs = {"state": np.zeros((self.n_steps, self.n_envs, self.n_cond_step, self.obs_dim))}
            chains_trajs = np.zeros((self.n_steps, self.n_envs,self.model.ft_denoising_steps + 1,self.horizon_steps,self.action_dim,))
            terminated_trajs = np.zeros((self.n_steps, self.n_envs))
            reward_trajs = np.zeros((self.n_steps, self.n_envs))
            #if self.save_full_observations:  # state-only # Taken from DPPO
            #    obs_full_trajs = np.empty((0, self.n_envs, self.obs_dim))
            #    obs_full_trajs = np.vstack((obs_full_trajs, prev_obs_venv["state"][:, -1][None]))

            # 1.3: Collect a set of trajectories from env
            for step in range(self.n_steps):
                if step % 100 == 0:
                   log.info(f"Collecting step {step}/{self.n_steps}")
                
                # 1.3.1: Select action 
                with torch.no_grad():
                    flat_curr_obs = prev_obs_venv["state"].reshape(self.n_envs, -1)
                    cond = {"state": torch.from_numpy(prev_obs_venv["state"]).float().to(self.device)}
                    samples = self.model(cond=cond,deterministic=eval_mode,return_chain=True,)
                    # Be careful about horizon-based potential issues
                    output_venv = (samples.trajectories.cpu().numpy())  # n_env x horizon x act
                    chains_venv = (samples.chains.cpu().numpy())  # n_env x denoising x horizon x act
                action_venv = output_venv[:, :self.act_steps] # Same indexing done in DPPO

                # 1.3.2: Apply multi-step action
                obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = self.venv.step(action_venv)
                done_venv = terminated_venv | truncated_venv

                flat_curr_obs = prev_obs_venv["state"].reshape(self.n_envs, -1)
                obs_trajs["state"][step] = prev_obs_venv["state"]
                chains_trajs[step] = chains_venv
                reward_trajs[step] = reward_venv
                terminated_trajs[step] = terminated_venv
                firsts_trajs[step + 1] = done_venv

                # 1.3.3: Store in Buffer 
                # We flatten observation for the buffer to match network input
                flat_next_obs = obs_venv["state"].reshape(self.n_envs, -1)

                # Get chain parameters
                # chains_venv shape: (n_envs, n_denoising_steps + 1, horizon, act_dim)
                # We flatten the horizon/act_dim part into a single vector for the "action" part of the tuple
                K_steps = chains_venv.shape[1] - 1
                flat_chain = chains_venv.reshape(self.n_envs, K_steps + 1, -1)

                for k_idx in range(K_steps):
                    current_k = K_steps - k_idx
                    
                    # The "State" component: a_t^k (Current noisy sample)
                    curr_noisy = flat_chain[:, k_idx] 
                    
                    # The "Action" component: a_t^{k-1} (Next cleaner sample)
                    next_cleaner = flat_chain[:, k_idx + 1]
                    
                    # --- Case 1: Intermediate Denoising Step (k > 0) ---
                    if current_k > 0:
                        r_step = np.zeros((self.n_envs, 1), dtype=np.float32) # Reward is 0
                        d_step = np.zeros((self.n_envs, 1), dtype=np.float32) # Done is 0 (we are still in the same timestep t)
                        nxt_obs_step = flat_curr_obs # Next state observation is SAME as current (s_t)
                        next_action = next_cleaner # Next state noisy action is the cleaner version we just calculated

                    # --- Case 2: Final Environment Step (k = 0) ---
                    # executing a^0 in env and getting s_{t+1}
                    else:
                        r_step = reward_venv[:, None]
                        d_step = done_venv[:, None] # Done is REAL environment done
                        nxt_obs_step = flat_next_obs # Next state is NEW env observation s_{t+1}
                        next_action = np.random.randn(*curr_noisy.shape).astype(np.float32)
                        
                    self.replay_buffer.add(
                        k=current_k,
                        obs=flat_curr_obs,
                        action=curr_noisy,
                        reward=r_step,
                        next_obs=nxt_obs_step,
                        done=d_step
                    )

                # 1.3.4: Update for next step
                prev_obs_venv = obs_venv

            # 1.4: Collect rewards (copy-pasted from DPPO training)
            episodes_start_end = []
            for env_ind in range(self.n_envs):
                env_steps = np.where(firsts_trajs[:, env_ind] == 1)[0]
                for i in range(len(env_steps) - 1):
                    start = env_steps[i]
                    end = env_steps[i + 1]
                    if end - start > 1:
                        episodes_start_end.append((env_ind, start, end - 1))
            if len(episodes_start_end) > 0:
                reward_trajs_split = [
                    reward_trajs[start : end + 1, env_ind]
                    for env_ind, start, end in episodes_start_end
                ]
                num_episode_finished = len(reward_trajs_split)
                episode_reward = np.array(
                    [np.sum(reward_traj) for reward_traj in reward_trajs_split]
                )
                if (
                    self.furniture_sparse_reward
                ):  # only for furniture tasks, where reward only occurs in one env step
                    episode_best_reward = episode_reward
                else:
                    episode_best_reward = np.array(
                        [
                            np.max(reward_traj) / self.act_steps
                            for reward_traj in reward_trajs_split
                        ]
                    )
                avg_episode_reward = np.mean(episode_reward)
                avg_best_reward = np.mean(episode_best_reward)
                success_rate = np.mean(
                    episode_best_reward >= self.best_reward_threshold_for_success
                )
            else:
                episode_reward = np.array([])
                num_episode_finished = 0
                avg_episode_reward = 0
                avg_best_reward = 0
                success_rate = 0
                log.info("[WARNING] No episode completed within the iteration!")
            
            # ==========================
            # 2. Training Step (Update)
            # ==========================
            if self.total_env_steps >= self.warmup_steps:
                update_stats = {}
                n_updates = self.n_steps

                for u in range(n_updates):
                    break
                    stats = self._update()

                    # Hard Target Update
                    if (self.total_env_steps - self.n_steps + u) % self.target_update_period == 0:
                         self.model.hard_update_targets()

                    # Soft Target Update
                    self.model.soft_update_targets(tau=self.tau)

                    # Aggregate stats
                    if u == 0:
                        update_stats = stats
                    else:
                        for k, v in stats.items():
                            update_stats[k] += v

                # Average stats
                for k in update_stats.keys():
                    break
                    update_stats[k] /= n_updates

            else:
                pass
            #    update_stats = {}

            # ==========================
            # 3. Logging and Saving
            # ==========================
            # Might be directly copy pasted from one of the proposed models
            # (like either dppo or wpo, will depend on our models)
            log.info(f"We`ll goin our operation against the occupation")


            self.itr += 1
        
    def _update(self):
        # Sample Batch mi gelecek buraya
        obs, action, rewards, next_obs, dones = self.replay_buffer.sample(self.batch_size)
        # We might need to take the final action from multi-step part

        # ==========================
        # A. Critic Update
        # ==========================
        with torch.no_grad():
            N_TARGET_SAMPLES = 32

            # 1. Get Target Denoised Actions
            cond = {"state": next_obs} # shape [B, D_obs]

            #next_actions_sampled = []
            #for i in range(N_TARGET_SAMPLES):
            #    trajectory, _ = self.model(cond, return_chain=False, actor_name=self.model.target_actor)
            #    for action in trajectory:
            #        next_actions_sampled.append(action)

            # vectorized version instead of the previous loop
            # Expand next_obs: [B, D] -> [B * N, D]
            next_obs_expanded = next_obs.repeat_interleave(N_TARGET_SAMPLES, dim=0)
            cond_expanded = {"state": next_obs_expanded}

            # trajectories shape: [B * N, Horizon, Action_Dim]
            trajectories, _= self.model(
                cond_expanded, 
                return_chain=False, 
                network=self.model.target_actor
            )
            # [B * N, H, A] -> [B * N, H * A]
            next_actions_flat = trajectories.reshape(self.batch_size * N_TARGET_SAMPLES, -1)

            target_q1, target_q2 = self.model.get_q(
                next_obs_expanded, 
                next_actions_flat, 
                target=True
            )

            # 5. Aggregate Target Values (Clipped Double Q + Expectation)
            # Reshape back to separate Batch and Samples: [B * N, 1] -> [B, N, 1]
            target_q1 = target_q1.reshape(self.batch_size, N_TARGET_SAMPLES, -1).mean(dim=1, keepdim=True)
            target_q2 = target_q2.reshape(self.batch_size, N_TARGET_SAMPLES, -1).mean(dim=1, keepdim=True)
            target_q = torch.min(target_q1, target_q2)

            # Bellman
            y = rewards + self.gamma * (1 - dones) * target_q
        

        # obs: [B, D], actions: [B, H*A] (already flat from buffer)
        q1, q2 = self.model.get_q(obs, action)
        q1 = q1.unsqueeze(1)
        q2 = q2.unsqueeze(1)

        q1_loss = F.mse_loss(q1, y)
        q2_loss = F.mse_loss(q2, y)
        q_loss = q1_loss + q2_loss

        self.critic_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.critic.parameters(), max_norm=10.0)
        self.critic_optimizer.step()
            

        # ==========================
        # B. Actor Update
        # ==========================
        
        N_ACTOR_SAMPLES = 32

        actor_cond = {"state": obs} # shape [B, D_obs]
        obs_expanded = obs.repeat_interleave(N_ACTOR_SAMPLES, dim=0)
        actor_cond_expanded = {"state": obs_expanded}

        actor_trajectory, actor_chain = self.model(
            actor_cond_expanded, 
            return_chain = True, 
            network=self.model.actor
        )

        next_actor_actions_flat = actor_trajectory.reshape(self.batch_size * N_TARGET_SAMPLES, -1)


        
        
        # Expand : [B, D] -> [B, N, D] -> [B*N, D]
        obs_exp = obs.unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1).reshape(-1, obs.shape[1])
        k_exp = k.unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1).reshape(-1, 1)
        
        # 3. Calculate Q-Gradient (Drift)
        # Flatten for Critic Input: [B*N, D]
        flat_denoised = actions_sampled.reshape(-1, self.action_dim)
        flat_denoised_for_Q = flat_denoised.detach().requires_grad_(True) # YK: Burasi
        
        q_values = self.model.critic(
            obs_exp, 
            noisy_action_exp, 
            flat_denoised_for_Q, 
            k_exp
        )
        
        # Compute Gradients: dQ / d_action
        q_sum = q_values.sum()
        grads_flat = torch.autograd.grad(q_sum, flat_denoised_for_Q, create_graph=False)[0]
        
        # Reshape Gradients back to [B, N, D]
        q_grads = grads_flat.reshape(k.shape[0], N_ACTOR_SAMPLES, -1)

        # 4. WPO Loss Calculation
        # Now we have everything: Distributions and Q-gradients
        total_loss, stats = self.wpo_loss(
            policy_dist, 
            target_dist, 
            q_grads.detach() # Gradients are treated as constants in the loss formula
        )

        # Optimization Step
        self.actor_optimizer.zero_grad()
        self.dual_optimizer.zero_grad()
        
        total_loss.backward()

        # Clipping
        torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), max_norm=10.0)
        if self.per_dim_constraining:
             torch.nn.utils.clip_grad_norm_([self.model.log_alpha_mean, self.model.log_alpha_std], max_norm=10.0)

        self.actor_optimizer.step()
        self.dual_optimizer.step()

        return stats