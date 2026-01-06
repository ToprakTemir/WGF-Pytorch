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
from omegaconf import DictConfig

from model.diffusion.diffusion_vpg import VPGDiffusion
from model.diffusion.sampling import make_timesteps, extract
from torch.distributions import Normal, Independent, kl_divergence

class WPODiffusion(VPGDiffusion):
    def __init__(
        self,
        actor=None,
        critic=None,
        ft_denoising_steps=None,
        horizon_steps=None,
        action_dim=None,
        device=None,
        init_log_alpha_mean=0.0, # wpo hyperparameter
        init_log_alpha_std=0.0,  # wpo hyperparameter
        per_dim_constraining=True, # wpo hyperparameter

        # Rest is diffusion hyperparameters
        #ft_denoising_steps_d=0,
        #ft_denoising_steps_t=0,
        #network_path=None,
        #min_sampling_denoising_std=0.1,
        #min_logprob_denoising_std=0.1,
        #eta=None,
        #learn_eta=False,
        **kwargs,
    ):
        if isinstance(actor, (dict, DictConfig)):
            actor = hydra.utils.instantiate(actor)

        # Instantiate critic
        if isinstance(critic, (dict, DictConfig)):
            critic = hydra.utils.instantiate(critic).to(device)
        
        super().__init__(
            horizon_steps=horizon_steps,
            action_dim=action_dim,
            device=device,
            actor=actor,
            critic=critic,
            ft_denoising_steps=ft_denoising_steps,
            **kwargs,
        )

        #######################
        # WPO-related initializations (mostly coming from Toprak)
        #######################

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
        shape = (self.horizon_steps * self.action_dim,) if per_dim_constraining else (1,)
        self.log_alpha_mean = nn.Parameter(torch.full(shape, init_log_alpha_mean, device=device))
        self.log_alpha_std = nn.Parameter(torch.full(shape, init_log_alpha_std, device=device))

        self.per_dim_constraining = per_dim_constraining

        # At end of WPODiffusion.__init__ (temporary debug)
        assert tuple(self.log_alpha_mean.shape) == ((self.horizon_steps * self.action_dim,) if self.per_dim_constraining else (1,))

    #######################
    # step, get_min_sampling_denoising_std, p_mean_var, forward
    # from diffusion_vpg.py will/can be used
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


    #def estimate_actor_dist(self, cond, is_target=False):
        