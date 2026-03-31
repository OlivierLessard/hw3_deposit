
from omegaconf import DictConfig
import torch
import torch.nn as nn
import numpy as np

from hw3.policy import DensePolicy


class RolloutBuffer:
    """Stores a fixed-length on-policy rollout for PPO updates."""
    def __init__(self, rollout_length: int, obs_dim: int, action_dim: int, device: torch.device):
        self.rollout_length = rollout_length
        self.device = device
        self.obs = torch.zeros(rollout_length, obs_dim, device=device)
        self.actions = torch.zeros(rollout_length, action_dim, device=device)
        self.log_probs = torch.zeros(rollout_length, device=device)
        self.rewards = torch.zeros(rollout_length, device=device)
        self.values = torch.zeros(rollout_length, device=device)
        self.dones = torch.zeros(rollout_length, device=device)
        self.ptr = 0

    def add(self, obs, action, log_prob, reward, value, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.dones[self.ptr] = done
        self.ptr += 1

    def full(self):
        return self.ptr >= self.rollout_length

    def reset(self):
        self.ptr = 0

    def compute_returns_and_advantages(self, last_value: torch.Tensor, gamma: float, gae_lambda: float):
        """
        Compute discounted returns and GAE advantages.
        The buffer is full when this function is called.

        Args:
            last_value: bootstrap value V(s_T) of shape ()
            gamma: discount factor
            gae_lambda: GAE lambda
        Returns:
            returns: (rollout_length,) tensor
            advantages: (rollout_length,) tensor
        """
        # TODO: Compute GAE advantages and discounted returns.
        returns = torch.zeros_like(self.rewards)
        advantages = torch.zeros_like(self.rewards)

        last_value = last_value.squeeze()        
        last_gae = 0.0
        
        # Backward pass
        for t in reversed(range(self.rollout_length)):
            # set next_value and terminal term
            is_last = True if t == self.rollout_length - 1 else False
            if is_last:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = self.values[t + 1]
            
            # compute the temporal difference error of the critic at the current timestamp 
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            
            # compute the generalized advantage estimation for the current timestamp
            # A_t = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
            
        # Compute the returns from the advantage and values
        returns = advantages + self.values
        
        return returns, advantages


class DenseValueFunction(nn.Module):
    """MLP value function V(s) for PPO critic."""
    def __init__(self, obs_dim: int, hidden_dim: int = 256, n_layers: int = 3):
        super().__init__()
        # TODO: Build the value network layers.
        # build a sequential network
        layers = []
        curr_dim = obs_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(curr_dim, hidden_dim))
            layers.append(nn.Tanh())
            curr_dim = hidden_dim
        self.net = nn.Sequential(*layers)
        
        # init heads
        self.value_head = nn.Linear(hidden_dim, 1)  # outputs a scalar
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # init with gain 1 all the layers
            nn.init.orthogonal_(m.weight, gain=1.0)
            nn.init.constant_(m.bias, 0)
        
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns scalar value estimate of shape (B,)."""
        return self.value_head(self.net(obs)).squeeze(-1)


def ppo_update(policy: DensePolicy,
               value_fn: DenseValueFunction,
               optimizer: torch.optim.Optimizer,
               buffer: RolloutBuffer,
               returns: torch.Tensor,
               advantages: torch.Tensor,
               cfg: DictConfig):
    """
    Perform `ppo_epochs` passes of minibatch PPO updates on the stored rollout.

    Returns a dict of mean losses for logging.
    """
    # TODO: Implement PPO minibatch updates over ppo_epochs.
    # init
    ppo_epochs = cfg.training.ppo_epochs
    minibatch_size = cfg.training.minibatch_size
    clip_coef = cfg.training.get("clip_coef", 0.2)
    ent_coef = cfg.training.get("ent_coef", 0.01)
    vf_coef = cfg.training.get("vf_coef", 0.5)
    max_grad_norm = cfg.training.get("max_grad_norm", 0.5)

    # Normalisation 
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    
    # create batches
    b_obs = buffer.obs.view(-1, buffer.obs.shape[-1])
    b_actions = buffer.actions.view(-1, buffer.actions.shape[-1])
    b_log_probs = buffer.log_probs.view(-1)
    b_returns = returns.view(-1)
    b_advantages = advantages.view(-1)
    
    b_inds = torch.arange(buffer.rollout_length, device=buffer.device)
    
    # init logs
    clipfracs = []
    total_policy_loss = 0
    total_value_loss = 0
    total_entropy_loss = 0

    for epoch in range(ppo_epochs):
        b_inds = b_inds[torch.randperm(buffer.rollout_length)]
        
        for start in range(0, buffer.rollout_length, minibatch_size):
            end = start + minibatch_size
            mb_inds = b_inds[start:end]

            # compute new probabilities
            dist = policy(b_obs[mb_inds])
            new_log_prob = dist.log_prob(b_actions[mb_inds]).sum(-1)
            entropy = dist.entropy().sum(-1)
            new_value = value_fn(b_obs[mb_inds])

            # compute Ratio PPO (r_t)
            logratio = new_log_prob - b_log_probs[mb_inds]
            ratio = logratio.exp()

            with torch.no_grad():
                # Calcul de la fraction de ratios qui sont clippés (pour le debug)
                old_approx_kl = (-logratio).mean()
                clipfracs += [((ratio - 1.0).abs() > clip_coef).float().mean().item()]

            mb_advantages = b_advantages[mb_inds]

            # compute losses
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            v_loss = 0.5 * ((new_value - b_returns[mb_inds]) ** 2).mean()
            entropy_loss = entropy.mean()
            loss = pg_loss - ent_coef * entropy_loss + v_loss * vf_coef

            # update with clipping
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value_fn.parameters()), max_grad_norm)
            optimizer.step()

            # update stats
            total_policy_loss += pg_loss.item()
            total_value_loss += v_loss.item()
            total_entropy_loss += entropy_loss.item()

    # Calcul des moyennes pour le logging WandB
    num_updates = ppo_epochs * (buffer.rollout_length // minibatch_size)
    
    return {
        "policy_loss": total_policy_loss / num_updates,
        "value_loss": total_value_loss / num_updates,
        "entropy": total_entropy_loss / num_updates,
        "approx_kl": old_approx_kl.item(),
        "clipfrac": np.mean(clipfracs) if len(clipfracs) > 0 else 0.0
    }