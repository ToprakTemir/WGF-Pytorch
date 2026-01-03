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
        # (I am a bit unsure whether we should add the (residual) noise as well or not)
        self.denoised_action = np.zeros((max_size, act_dim), dtype=np.float32)
        self.next_action = np.zeros((max_size, act_dim), dtype=np.float32) # Denoised action of (if at the end) Gaussian noise
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, k, obs, action, denoised_action, next_action, reward, next_obs, done):
        # Handle vector env inputs
        n_samples = obs.shape[0]
        indices = np.arange(self.ptr, self.ptr + n_samples) % self.max_size

        self.k[indices] = k
        self.obs[indices] = obs
        self.action[indices] = action
        self.denoised_action[indices] = denoised_action
        self.next_action[indices] = next_action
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
            torch.FloatTensor(self.denoised_action[ind]).to(self.device),
            torch.FloatTensor(self.next_action[ind]).to(self.device),
            torch.FloatTensor(self.rewards[ind]).to(self.device),
            torch.FloatTensor(self.next_obs[ind]).to(self.device),
            torch.FloatTensor(self.dones[ind]).to(self.device)
        )

class TrainWPODiffusionAgent(TrainWPOAgent):
    def __init__(self, cfg):
        super().__init__(cfg)

        # ==========================
        # Initialization stuff
        # ==========================



        pass

    def run(self):
        """
        Combination of PPO Data Collection (Diffusion Sampling) 
        and WPO Replay Buffer storage.
        """
        #prev_obs_venv = self.reset_env_all()
        # Initialization stuff

        # Main loop
        while self.itr < self.n_train_itr:
            # --- 1. Evaluation Mode --- # Dursun simdilik, senden aldim burayi, dppo da da mevcut bu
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
            # 1.1: Reset your environment
            prev_obs_venv = self.reset_env_all() # ! I am a bit unsure about where this should come !

            # Reset env before iteration starts (1) if specified, (2) at eval mode, or (3) right after eval mode
            firsts_trajs = np.zeros((self.n_steps + 1, self.n_envs))
            #if self.reset_at_iteration or eval_mode or last_itr_eval: # Taken from DPPO
            #    prev_obs_venv = self.reset_env_all(options_venv=options_venv)
            #    firsts_trajs[0] = 1
            #else:
            #    # if done at the end of last iteration, the envs are just reset
            #    firsts_trajs[0] = done_venv

            # 1.2: Create holders
            obs_trajs = {"state": np.zeros((self.n_steps, self.n_envs, self.n_cond_step, self.obs_dim))}
            chains_trajs = np.zeros((self.n_steps, self.n_envs,self.model.ft_denoising_steps + 1,self.horizon_steps,self.action_dim,))
            terminated_trajs = np.zeros((self.n_steps, self.n_envs))
            reward_trajs = np.zeros((self.n_steps, self.n_envs))
            #if self.save_full_observations:  # state-only # Taken from DPPO
            #    obs_full_trajs = np.empty((0, self.n_envs, self.obs_dim))
            #    obs_full_trajs = np.vstack((obs_full_trajs, prev_obs_venv["state"][:, -1][None]))

            # 1.3: Collect a set of trajectories from env
            for step in range(self.n_steps):
                if step % 10 == 0:
                    print(f"Processed step {step} of {self.n_steps}")
                #if step % 100 == 0:
                #    log.info(f"Collecting step {step}/{self.n_steps}")
                
                # 1.3.1: Select action 
                with torch.no_grad():
                    flat_curr_obs = prev_obs_venv["state"].reshape(self.n_envs, -1)
                    
                    cond = {"state": torch.from_numpy(prev_obs_venv["state"]).float().to(self.device)}
                    # This should invoke the forward of VPGDiffusion
                    samples = self.model(cond=cond,deterministic=eval_mode,return_chain=True,)
                    # Be careful about horizon-based potential issues
                    # Output doesn`t seem to be used for now
                    output_venv = (samples.trajectories.cpu().numpy())  # n_env x horizon x act
                    chains_venv = (samples.chains.cpu().numpy())  # n_env x denoising x horizon x act
                action_venv = output_venv[:, : self.act_steps] # DPPO version
                #action_venv = output_venv[:, 0, :]  # New version for taking only final action (not sure it works well)
                # Alternatively: The old version can be preserved, however during sampling buffer
                # at _update, we can just use the final actions taken


                # 1.3.2: Apply multi-step action (will it still be multi-step?)
                # I am not so sure
                obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = self.venv.step(action_venv)
                done_venv = terminated_venv | truncated_venv

                # Note: Some of these were used during result calculation, maybe we might
                # use some of them or change evaluation mechanics as well
                #flat_curr_obs = prev_obs_venv["state"].reshape(self.n_envs, -1)
                #obs_trajs["state"][step] = prev_obs_venv["state"]
                #chains_trajs[step] = chains_venv
                #reward_trajs[step] = reward_venv
                #terminated_trajs[step] = terminated_venv
                #firsts_trajs[step + 1] = done_venv

                # 1.3.3: Store in Buffer 
                # We flatten observation for the buffer to match network input
                flat_next_obs = obs_venv["state"].reshape(self.n_envs, -1)

                # Get chain parameters
                # chains_venv shape: (n_envs, n_denoising_steps + 1, horizon, act_dim)
                # We flatten the horizon/act_dim part into a single vector for the "action" part of the tuple
                K_steps = chains_venv.shape[1] - 1
                flat_chain = chains_venv.reshape(self.n_envs, K_steps + 1, -1)

                # === Loop through the denoising chain ===
                # Corresponds to: for k = K-1 to 0 in your pseudocode
                # Note: chains usually go [Noise, ..., Clean]. 
                # So index 0 is x_K, index 1 is x_{K-1}, ..., index K is x_0

                for k_idx in range(K_steps):
                    # Determine the "k" value (High k means more noise)
                    # If index 0 is max noise (K), then current k = K - k_idx
                    current_k = K_steps - k_idx
                    
                    # The "State" component: a_t^k (Current noisy sample)
                    curr_noisy = flat_chain[:, k_idx] 
                    
                    # The "Action" component: a_t^{k-1} (Next cleaner sample)
                    next_cleaner = flat_chain[:, k_idx + 1]
                    
                    # --- Case 1: Intermediate Denoising Step (k > 0) ---
                    if k_idx < K_steps - 1:
                        r_step = np.zeros((self.n_envs, 1), dtype=np.float32) # Reward is 0
                        d_step = np.zeros((self.n_envs, 1), dtype=np.float32) # Done is 0 (we are still in the same timestep t)
                        nxt_obs_step = flat_curr_obs # Next state observation is SAME as current (s_t)
                        # Next state noisy action is the cleaner version we just calculated
                        #nxt_noisy_step = next_cleaner 
                        
                        # Add internal transition
                        self.replay_buffer.add(
                            k=current_k,
                            obs=flat_curr_obs,
                            action=curr_noisy,
                            denoised_action=next_cleaner,
                            next_action=next_cleaner, 
                            reward=r_step,
                            next_obs=nxt_obs_step,
                            done=d_step
                        )

                    # --- Case 2: Final Environment Step (k = 0) ---
                    else:
                        # This corresponds to executing a^0 in env and getting s_{t+1}
                        # Reward is REAL environment reward
                        r_step = reward_venv[:, None]
                        d_step = done_venv[:, None] # Done is REAL environment done
                        nxt_obs_step = flat_next_obs # Next state is NEW env observation s_{t+1}
                        
                        # IMPORTANT: The pseudocode says next state includes "New Gaussian Noise" (a_{t+1}^K)
                        # You must sample new noise here to complete the tuple (s', a^K)
                        # Assuming gaussian noise
                        new_noise = np.random.randn(*curr_noisy.shape).astype(np.float32)
                        
                        # Add terminal/external transition
                        self.replay_buffer.add(
                            k=0, # Note: Or 1, depending on how you define the last step index
                            obs=flat_curr_obs,
                            action=curr_noisy,
                            denoised_action=next_cleaner, # This is x_0 (cleanest)
                            next_action=new_noise, # s_{t+1}'s paired noise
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
            # (is written as a separate function)
            # ==========================

            # ==========================
            # 3. Logging and Saving
            # ==========================
            # Might be directly copy pasted from one of the proposed models
            # (like either dppo or wpo, will depend on our models)
  
            
            
            # Back to the lab again...
            self.itr += 1 
        
    # Gozumun nuru
    def _update(self):
        # Sample Batch mi gelecek buraya
        k, obs, noisy_action, denoised_action, next_noisy_action, rewards, next_obs, dones = self.replay_buffer.sample(self.batch_size)
        # We might need to take the final action from multi-step part

        # ==========================
        # A. Critic Update
        # ==========================
        with torch.no_grad():
            N_TARGET_SAMPLES = 8

            # --- 1. Determine "Next" Diffusion Step (k') ---
            # If current k > 0, next is k-1. If current k == 0, next is K_max.
            # We assume self.model.K is the max diffusion step (e.g., 100 or 1000)
            # YK: Buranin olayini tam cozemedim
            max_steps = self.model.ft_denoising_steps 
            next_k = torch.where(k > 0, k - 1, max_steps * torch.ones_like(k))

            # --- 2. Determine Dynamic Gamma ---
            # If k > 0, this is an internal denoising step (gamma=1, reward=0)
            # If k == 0, this is a real env step (gamma=0.99, reward=real)
            # Note: dones usually only apply when k=0 as well
            # YK: Bu konustugumuz dynamic gamma muhabbeti
            step_gamma = torch.where(
                k > 0, torch.ones_like(rewards), 
                torch.tensor(self.gamma, device=self.device)
            )

            # --- 3. Evaluate Target Critic ---
            # Critic Q(s', a', k') inputs:
            # s' = (next_obs, next_noisy_action)
            # a' = next_denoised_sampled
            # k' = next_k
            # YK: TO-DO: Q networkun yapisi ayarlanacak!!!

            # Expand state components for N samples
            # next_obs: [B, D_o] -> [B*N, D_o]
            # YK: Ben bu expand squeeze reshape kisimlarinda biraz koptum,
            # umarim oralarda sacma sapan bir sey yoktur
            next_obs_exp = next_obs.unsqueeze(1).expand(-1, N_TARGET_SAMPLES, -1).reshape(-1, obs.shape[1])
            cond_exp = {"state": next_obs_exp}

            # next_noisy: [B, D_a] -> [B*N, D_a]
            next_noisy_exp = next_noisy_action.unsqueeze(1).expand(-1, N_TARGET_SAMPLES, -1).reshape(-1, noisy_action.shape[1])

            # next_k: [B, 1] -> [B*N, 1]
            next_k_exp = next_k.unsqueeze(1).expand(-1, N_TARGET_SAMPLES, -1).reshape(-1, 1)

            # Identify which samples are denoising (k > 0) vs reset (k = 0)
            # (You still need this mask because p_mean_var can't handle the k=0 reset case)
            # YK: Bura galiba finetune ayiklamasi yapiyor, ama tam anlamadim acikcasi
            is_pure_noise = (next_k_exp >= self.model.ft_denoising_steps).squeeze()
            denoise_indices = torch.nonzero(~is_pure_noise).squeeze()
            
            # Prepare Output Container
            # Initialize with standard Gaussian noise (Handles Case B: Reset)
            next_denoised_sampled = torch.randn_like(next_noisy_exp)

            if len(denoise_indices) > 0:
                # Get valid inputs
                x_input = next_noisy_exp[denoise_indices]
                t_input = next_k_exp[denoise_indices].flatten().long()
                c_input = {key: val[denoise_indices] for key, val in cond_exp.items()}

                # === CALL THE MODIFIED FUNCTION ===
                # We pass self.model.target_actor here!
                mu, logvar, _ = self.model.p_mean_var(
                    x=x_input, 
                    t=t_input, 
                    cond=c_input, 
                    network_override=self.model.target_actor
                )

                # === REPARAMETERIZE (Sample) ===
                std = torch.exp(0.5 * logvar)
                
                # Apply your minimum std constraint (Important for exploration/smoothing)
                min_std = self.model.get_min_sampling_denoising_std()
                if isinstance(min_std, float):
                    std = torch.clip(std, min=min_std)

                noise = torch.randn_like(x_input)
                next_denoised_sampled[denoise_indices] = mu + std * noise

            # Reshape back for Critic
            #next_denoised_sampled = next_denoised_sampled.reshape(self.batch_size, N_TARGET_SAMPLES, self.action_dim)
                
            # Flatten sampled actions: [B*N, D_a]
            #flat_next_denoised = next_denoised_sampled.reshape(-1, self.action_dim)
            flat_next_denoised = next_denoised_sampled

            # Get Q values
            target_q_values = self.model.target_critic(
                next_obs_exp, 
                next_noisy_exp, 
                flat_next_denoised, 
                next_k_exp
            )

            # Reshape back [B, N] and average
            target_q_mean = target_q_values.reshape(
                self.batch_size, N_TARGET_SAMPLES
            ).mean(dim=1, keepdim=True)

            # Calculate Target y
            # Note: Dones only matter if we are at an environment step (k=0)
            # But step_gamma handles the k>0 case (making it 1.0), so we just need to ensure 
            # done is 0 for internal steps (which it likely is in the buffer anyway)
            y = rewards + step_gamma * (1 - dones) * target_q_mean
        
        # Current Q inputs: (obs, noisy_action, denoised_action, k)
        current_q = self.model.critic(obs, noisy_action, denoised_action, k)
        
        # MSE Loss
        q_loss = F.mse_loss(current_q, y)

        self.critic_optimizer.zero_grad()
        q_loss.backward()

        # Gradient Clipping (Optional but recommended)
        torch.nn.utils.clip_grad_norm_(self.model.critic.parameters(), max_norm=10.0)

        self.critic_optimizer.step()

        # ==========================
        # B. Actor Update
        # ==========================

        # YK: G*mini bu filtreyi israrla tutmami istiyor, bakilacak buna
        # Filter for k > 0. The actor cannot act on k=0 (Environment step).
        valid_mask = (k > 0).squeeze()
        if valid_mask.sum() == 0:
            return {"skipped": True}

        # Apply mask directly
        k = k[valid_mask]
        obs = obs[valid_mask]
        noisy_action = noisy_action[valid_mask]
        
        # Freezing Critic (Standard WPO/RL practice)
        # YK: Bu sanki sende yoktu diye hatirliyorum, ama bilemedim, bakilabilir
        # (update sonu bu parametreler tekrardan acilacak olmasi lazim)
        for p in self.model.critic.parameters():
            p.requires_grad = False

        N_ACTOR_SAMPLES = 8

        cond = {"state": obs} # shape [B, D_obs]
        
        # 1. Distributions
        # YK: I think this time we do not need to use network_override, but anyway
        # YK: Aren`t we using actor_ft network here for finetuning??
        # YK: Bunun inputlari calisiyor olmasi lazim, ama ufak kafam karisti acikcasi
        mu_curr, logvar_curr, _ = self.model.p_mean_var(
            x=noisy_action,
            t=k.flatten().long(),
            cond=cond,
            network_override=self.model.actor 
        )
        # YK: Bu torch_no_grad da sanki sende yoktu, ama mantikli duruyor bir taraftan da
        with torch.no_grad():
            mu_targ, logvar_targ, _ = self.model.p_mean_var(
                x=noisy_action,
                t=k.flatten().long(),
                cond=cond,
                network_override=self.model.target_actor 
            )

        # YK: Buralarda yine expand reshape falan filan var, az koptum
        # Expand Parameters [B, D] -> [B, N, D]
        mu_curr = mu_curr.unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1)
        std_curr = torch.exp(0.5 * logvar_curr).unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1)
        
        mu_targ = mu_targ.unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1)
        std_targ = torch.exp(0.5 * logvar_targ).unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1)

        # Create Distributions
        policy_dist = torch.distributions.Normal(mu_curr, std_curr)
        target_dist = torch.distributions.Normal(mu_targ, std_targ)

        # 2. Sample Actions (YK: r of rsample = Reparameterization Trick)
        # We sample from the CURRENT policy, actions_sampled shape: [B, N, D]
        # YK: Bu bir sekilde N_ACTOR_SAMPLES tane sample veriyormus
        # ben sahsen kendisinin kara buyu oldugunu dusunuyorum fsojifojsfkspksd
        actions_sampled = policy_dist.rsample() 
        # YK: Burada G*mini ben senin require_grad/detach mantigini yapmaya
        # calisinda computationally inefficient falan filan dedi, oyle
        # olunca detach ustune require_grad formatinda degistirdim (asagida bu)
        
        # Expand : [B, D] -> [B, N, D] -> [B*N, D]
        obs_exp = obs.unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1).reshape(-1, obs.shape[1])
        noisy_action_exp = noisy_action.unsqueeze(1).expand(-1, N_ACTOR_SAMPLES, -1).reshape(-1, noisy_action.shape[1])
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
        ) # YK: Senin get_q da kullanilabilir belki, ama orada da herhalukarda 
        # Q nun yapisi degisecek sanki
        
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
            actions_sampled.detach(),
            q_grads.detach() # Gradients are treated as constants in the loss formula
        ) # YK: Biz actions_sampled i WPO lossun icinde kullanmamiza gerek var mi
        # senin kodda ona dummy parameter diyor sanki

        # Optimization Step
        self.actor_optimizer.zero_grad()
        self.dual_optimizer.zero_grad() # If using Lagrangians
        
        total_loss.backward()

        # Clipping
        torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), max_norm=10.0)
        if self.per_dim_constraining:
             torch.nn.utils.clip_grad_norm_([self.model.log_alpha_mean, self.model.log_alpha_std], max_norm=10.0)

        self.actor_optimizer.step()
        self.dual_optimizer.step()

        # Re-enable critic grads
        for p in self.model.critic.parameters():
            p.requires_grad = True 

        return stats

    def wpo_loss(
            self,
            policy_dist,
            target_policy_dist,
            actions_sampled, # YK: Yukaridaki `dummy parameter` derken kastettigim sey bu
            q_grad_wrt_actions
    ):
        # 1. Unpack
        mu = policy_dist.base_dist.loc
        sigma = policy_dist.base_dist.scale
        target_mu = target_policy_dist.base_dist.loc
        target_sigma = target_policy_dist.base_dist.scale

        # 2. Wasserstein Drift
        avg_q_grad = torch.mean(q_grad_wrt_actions, dim=1)
        drift_target_mu = (sigma.pow(2) * avg_q_grad).detach()
        loss_policy_drift = -torch.sum(mu * drift_target_mu, dim=-1).mean()

        # 3. KL Constraints
        dist_fixed_std = Normal(loc=mu, scale=target_sigma.detach())
        dist_fixed_mean = Normal(loc=target_mu.detach(), scale=sigma)
        target_dist_base = Normal(loc=target_mu.detach(), scale=target_sigma.detach())

        kl_mean = kl_divergence(target_dist_base, dist_fixed_std)
        kl_std = kl_divergence(target_dist_base, dist_fixed_mean)

        if not self.per_dim_constraining:
            kl_mean = kl_mean.sum(dim=-1, keepdim=True)
            kl_std = kl_std.sum(dim=-1, keepdim=True)

        mean_kl_mean = kl_mean.mean(dim=0)
        mean_kl_std = kl_std.mean(dim=0)

        # 4. Dual Losses
        alpha_mean = self.model.get_alpha(self.model.log_alpha_mean)
        alpha_std = self.model.get_alpha(self.model.log_alpha_std)

        alpha_mean = torch.clamp(alpha_mean, max=100.0) # Clamp to prevent from dominating drift too much in the loss calculation
        alpha_std = torch.clamp(alpha_std, max=100.0)

        loss_kl_penalty = torch.sum(alpha_mean.detach() * mean_kl_mean) + \
                          torch.sum(alpha_std.detach() * mean_kl_std)

        loss_dual = torch.sum(alpha_mean * (self.epsilon_mean - mean_kl_mean.detach())) + \
                    torch.sum(alpha_std * (self.epsilon_std - mean_kl_std.detach()))

        total_loss = (
                self.policy_loss_scale * loss_policy_drift +
                self.kl_loss_scale * loss_kl_penalty +
                self.dual_loss_scale * loss_dual
        )

        return total_loss, {
            "wpo_loss": total_loss.item(),
            "loss_drift": loss_policy_drift.item(),
            "loss_dual": loss_dual.item(),
            "kl_mean": mean_kl_mean.mean().item(),
            "kl_std": mean_kl_std.mean().item(),
            "alpha_mean": alpha_mean.mean().item()
        }
