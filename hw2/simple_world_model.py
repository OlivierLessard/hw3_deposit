import torch
import torch.nn as nn
import numpy as np
from hw2.dreamerV3 import GRPBase


class SimpleWorldModel(GRPBase):
    """
    Simple world model that predicts the next pose and reward given current pose and action.
    
    Architecture:
    - Takes current pose (7-d) + normalized action
    - Simple MLP to predict next pose (7-d) and reward (scalar)
    """
    
    def __init__(self, 
                 action_dim=7,
                 pose_dim=7,
                 hidden_dim=256,
                 cfg=None):
        # TODO: Part 1.1 - Initialize SimpleWorldModel architecture
        ## Define the feature network and output heads (pose and reward)
        super().__init__(cfg)
        input_dim = action_dim + pose_dim
        self.feature_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.pose_head = nn.Linear(hidden_dim, pose_dim)
        self.reward_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, normalized_pose, normalized_action):
        """
        Forward pass to predict next pose and reward.
        
        Args:
            normalized_pose: Pose tensor of shape (B, pose_dim) or (B, T, pose_dim), normalized
            normalized_action: Action tensor of shape (B, action_dim) or (B, T, action_dim), normalized
        
        Returns:
            next_normalized_pose_pred: Predicted normalized pose (B, pose_dim) or (B, T, pose_dim)
            reward_pred: Predicted reward (B, 1) or (B, T, 1)
        """
        # TODO: Part 1.1 - Implement forward pass
        ## Concatenate pose and action, pass through feature network and output heads
        # assert pose.min().item() > -5.0 and pose.max().item() < 5.0, \
        #     f"Pose looks unnormalized! min={pose.min().item():.3f} max={pose.max().item():.3f}"
        normalized_pose = normalized_pose.to(torch.float32)
        normalized_action = normalized_action.to(torch.float32)
        pose_and_action = torch.cat([normalized_pose, normalized_action], dim=-1)
        features = self.feature_network(pose_and_action)
        next_normalized_pose_pred = normalized_pose + self.pose_head(features)   # predict the delta and do delta+pose instead of direct pose
        reward_pred = self.reward_head(features)

        return next_normalized_pose_pred, reward_pred
    
    def predict_next_pose(self, raw_pose, raw_action):
        """
        Convenience method to predict next pose and reward, decoding pose to original space.
        
        Args:
            raw_pose: Normalized pose (7-d vector or batch)
            raw_action: Action in original space (will be encoded)
        
        Returns:
            next_pose_original space: Pose in original space
            reward: Predicted reward
        """
        # TODO: Part 1.1 - Implement prediction method
        ## Encode action, call forward, and decode pose to original space
        
        # normalize the input actions for inference
        normalized_actions = self.encode_action(raw_action)
        normalized_pose = self.encode_pose(raw_pose)
        
        # inference
        next_normalized_pose, reward = self.forward(normalized_pose, normalized_actions)
        
        # denormalize to real-world scale
        next_raw_pose = self.decode_pose(next_normalized_pose)

        return next_raw_pose, reward
    
    def compute_loss(self, pred_pose, pred_reward, target_pose, target_reward=None):
        """
        Compute MSE loss between predicted and target pose and reward.
        
        Args:
            pred_pose: pred pose tensor (B, pose_dim) or (B, T, pose_dim), normalized
            reward_pred: Predicted reward (B, 1) or (B, T, 1)
            target_pose: Target pose tensor (B, pose_dim) or (B, T, pose_dim), normalized
            target_reward: Target reward tensor (B, 1) or (B, T, 1), optional
        
        Returns:
            loss: Total MSE loss (pose + reward if target_reward is provided)
        """
        # TODO: Part 1.2 - Implement SimpleWorldModel loss computation
        ## Compute MSE loss for pose and reward predictions
        target_pose = target_pose.to(torch.float32)
        pose_loss = torch.nn.functional.mse_loss(pred_pose, target_pose)
        total_loss = pose_loss

        if target_reward is not None:
            reward_coeff = 1.0  # was 1.0
            target_reward = target_reward.to(torch.float32)
            reward_loss = torch.nn.functional.mse_loss(pred_reward, target_reward)
            total_loss += reward_coeff * reward_loss

        return {"total_loss": total_loss, "pose_loss": pose_loss, "reward_loss": reward_loss}

