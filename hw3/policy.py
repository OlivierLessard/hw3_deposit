import torch
import torch.nn as nn
from torch.distributions import Normal


class DensePolicy(nn.Module):
    """
    MLP policy that maps privileged state observations to action distributions.
    Outputs a Gaussian distribution (mean + log_std) over the 7-DoF action space.
    """
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256, n_layers: int = 3) -> None:
        super().__init__()
        # TODO: Build the policy network layers and output heads.
        # build a sequential neural network
        layers = []
        current_dim = obs_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.Tanh())
            current_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        
        # output head
        self.action_mean = nn.Linear(hidden_dim, action_dim)
        self.action_log_std = nn.Linear(hidden_dim, action_dim)
        
        # apply the orthogonal initialisation on the layers recusrively 
        self.apply(self._init_weights)
        
    def _init_weights(self, layer):
        if isinstance(layer, nn.Linear):
            # for actions means, set low weights
            gain = 0.01 if layer == self.action_mean else 1.0
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.constant_(layer.bias, 0)

    def forward(self, obs: torch.Tensor):
        """
        Args:
            obs: (B, obs_dim) float tensor
        Returns:
            dist: torch.distributions.Normal over actions
        """
        # TODO: Return a Normal distribution over actions given obs.
        features = self.backbone(obs)
        mu = torch.tanh(self.action_mean(features))
        log_std = self.action_log_std(features)
        log_std = torch.clamp(log_std, min=-20, max=2)
        std = log_std.exp()
        return Normal(mu, std)
        

    def get_action(self, obs: torch.Tensor, deterministic: bool = False):
        """Sample an action and return (action, log_prob, entropy)."""
        dist = self.forward(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.rsample()
        action = action.clamp(-1.0, 1.0)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy


