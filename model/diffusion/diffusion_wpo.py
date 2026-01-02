"""
Wasserstein policy gradient with diffusion policy. VPG: vanilla policy gradient

K: number of denoising steps
To: observation sequence length
Ta: action chunk size
Do: observation dimension
Da: action dimension

C: image channels
H, W: image height and width

"""

import copy
import torch
import logging
import hydra

log = logging.getLogger(__name__)
import torch.nn.functional as F
import torch.nn as nn

from model.diffusion.diffusion_vpg import VPGDiffusion
from model.diffusion.sampling import make_timesteps, extract
from torch.distributions import Normal, Independent, kl_divergence

class WPODiffusion(VPGDiffusion):
    def __init__(
        self,
        actor,
        critic,
        horizon_steps,
        device,
        action_dim,
        ft_denoising_steps, # Not in Toprak
        init_log_alpha_mean=0.0,
        init_log_alpha_std=0.0,
        per_dim_constraining=True,
        # Other above are same with Toprak

        # Below are not in Toprak, these are diffusion-based parameters taken from diffusion_vpg
        ft_denoising_steps_d=0,
        ft_denoising_steps_t=0,
        network_path=None,
        min_sampling_denoising_std=0.1,
        min_logprob_denoising_std=0.1,
        eta=None,
        learn_eta=False,
        **kwargs,
    ):
        super().__init__(
            network=actor,
            network_path=network_path,
            **kwargs,
        )
        #######################
        # Diffusion-related initializations (these are not in Toprak)
        # These are mostfy diffusion fine-tuning-related, coming from diffusion_vpg.py
        #######################
        assert ft_denoising_steps <= self.denoising_steps
        assert ft_denoising_steps <= self.ddim_steps if self.use_ddim else True
        assert not (learn_eta and not self.use_ddim), "Cannot learn eta with DDPM."

        # Number of denoising steps to use with fine-tuned model. Thus denoising_step - ft_denoising_steps is the number of denoising steps to use with original model.
        self.ft_denoising_steps = ft_denoising_steps
        self.ft_denoising_steps_d = ft_denoising_steps_d  # annealing step size
        self.ft_denoising_steps_t = ft_denoising_steps_t  # annealing interval
        self.ft_denoising_steps_cnt = 0

        # Minimum std used in denoising process when sampling action - helps exploration
        self.min_sampling_denoising_std = min_sampling_denoising_std

        # Minimum std used in calculating denoising logprobs - for stability
        self.min_logprob_denoising_std = min_logprob_denoising_std

        # Learnable eta
        self.learn_eta = learn_eta
        if eta is not None:
            self.eta = eta.to(self.device)
            if not learn_eta:
                for param in self.eta.parameters():
                    param.requires_grad = False
                logging.info("Turned off gradients for eta")

        #######################
        # WPO-related initializations (mostly coming from Toprak)
        #######################

        #self.horizon_steps = horizon_steps
        self.action_dim = action_dim

        # Re-name network to actor
        self.actor = self.network
        
        #self.critic = critic.to(device)
        self.critic = hydra.utils.instantiate(
            critic,
            action_dim=action_dim,
            action_steps=1
        ).to(device)

        # 3. Target Networks
        # TO-DO: !! Check the parameter closing parts !!
        self.target_actor = copy.deepcopy(self.actor).to(device)
        self.target_critic = copy.deepcopy(self.critic).to(device)

        self.target_actor.eval()
        self.target_critic.eval()

        # Dual Parameters (Lagrangian Multipliers)
        # Use full flattened event-dimension when constraining per-dim in noise-space:

        # My "tried to correct" version
        #event_dim = self.horizon_steps * self.action_dim
        #shape = (event_dim,) if per_dim_constraining else (1,)
        #self.log_alpha_mean = nn.Parameter(torch.full(shape, init_log_alpha_mean))
        #self.log_alpha_std  = nn.Parameter(torch.full(shape, init_log_alpha_std))

        # Toprak's version (copy pasted)
        shape = (action_dim,) if per_dim_constraining else (1,)
        self.log_alpha_mean = nn.Parameter(torch.full(shape, init_log_alpha_mean, device=device))
        self.log_alpha_std = nn.Parameter(torch.full(shape, init_log_alpha_std, device=device))

        #######################
        # Some extra stuff (almost all of them are in d-wpo training code)
        #######################
        #self.epsilon_mean = epsilon_mean
        #self.epsilon_std = epsilon_std
        #self.policy_loss_scale = policy_loss_scale
        #self.kl_loss_scale = kl_loss_scale
        #self.dual_loss_scale = dual_loss_scale
        self.per_dim_constraining = per_dim_constraining

        # At end of WPODiffusion.__init__ (temporary debug)
        assert tuple(self.log_alpha_mean.shape) == ((self.horizon_steps * self.action_dim,) if self.per_dim_constraining else (1,))

    #######################
    # step, get_min_sampling_denoising_std, p_mean_var, forward
    # from diffusion_vpg.py will/can be used
    #######################
    
    #######################
    # Codes from Toprak
    #######################
    def get_q(self, obs, action, target=False): 
        """
        Helper to handle input formatting for CriticObsAct
        """
        cond = {'state': obs} # CriticObsAct expects cond={'state': ...}
        net = self.target_critic if target else self.critic
        return net(cond, action) # CriticObsAct returns (q1, q2) if double_q=True, else q1
    
    def get_alpha(self, log_alpha): 
        return F.softplus(log_alpha) + 1e-8
    
    def hard_update_targets(self): 
        """Hard copy actor/critic weights into internal targets."""
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
    
    def soft_update_targets(self, tau=0.005): 
        """
        Polyak averaging: target = tau * current + (1-tau) * target
        Update internal target_actor and target_critic.
        """
        with torch.no_grad():
            # Update Actor Targets
            for param, target_param in zip(self.actor.parameters(), self.target_actor.parameters()):
                target_param.data.mul_(1 - tau)
                torch.add(target_param.data, param.data, alpha=tau, out=target_param.data)

            # Update Critic Targets
            for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
                target_param.data.mul_(1 - tau)
                torch.add(target_param.data, param.data, alpha=tau, out=target_param.data)

    def wpo_loss(
            self,
            policy_dist,
            target_policy_dist,
            actions_sampled,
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
