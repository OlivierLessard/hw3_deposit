

import numpy as np
from dreamerV3 import GRPBase
import torch
import torch.nn.functional as F

class OraclePlanner:
    """
    Replays ground-truth actions from the dataset.
    Acts as an upper-bound sanity check for the eval loop.
    """
    def __init__(self, gt_actions, cfg, action_dim=7):
        """
        gt_actions: list or array of shape (T, action_dim) — ground truth for one episode
        """
        self.gt_actions = gt_actions
        self.cfg = cfg
        self.action_dim = action_dim
        self._t = 0

    def reset(self, gt_actions=None):
        """Call this at the start of each episode with the episode's ground-truth actions."""
        self._t = 0
        if gt_actions is not None:
            self.gt_actions = gt_actions

    def forward(self, observations=None, pose=None, **kwargs):
        """Matches the forward() signature expected by the eval loop."""
        if self._t >= len(self.gt_actions):
            # fallback: repeat last action if episode runs longer than GT
            action = torch.tensor(self.gt_actions[-1], dtype=torch.float32).unsqueeze(0)
        else:
            action = torch.tensor(self.gt_actions[self._t], dtype=torch.float32).unsqueeze(0)
        self._t += 1
        return {
            'actions': action,
            'predicted_reward': 0.0,
            'final_state': None
        }

    def decode_action(self, action):
        """Passthrough — GT actions are already in raw space."""
        return action

    def preprocess_state(self, image):
        return image

    def preprocess_goal_image(self, image):
        return image

    def encode_text_goal(self, *args, **kwargs):
        return np.zeros((1, 1))  # dummy, won't be used
    
    
class Planner(GRPBase):
    """
    Base class for planners. Defines the interface for planning algorithms.
    """
    def __init__(self, cfg=None):
        super(Planner, self).__init__(cfg)

    def update(self, states, actions):
        """
        Update the planner's internal model or policy based on collected states and actions.
        This method can be overridden by planners that learn from data (e.g., PolicyPlanner).
        
        Args:
            states: Tensor of shape (B, state_dim) containing collected states
            actions: Tensor of shape (B, action_dim) containing collected actions
        """
        pass  # Default implementation does nothing
    
    def plan(self, initial_state, return_best_sequence=True):
        """
        Plan action sequences given an initial state.
        
        Args:
            initial_state: Dictionary containing initial state information
            return_best_sequence: If True, returns the best action sequence; else returns action mean
            
        Returns:
            actions: Tensor of shape (horizon, action_dim) with the planned action sequence
            predicted_reward: Float value of the expected cumulative reward for the planned sequence
        """
        raise NotImplementedError("Plan method must be implemented by subclasses")


class CEMPlanner(Planner):
    """
    Cross-Entropy Method (CEM) planner for model-based planning.
    Samples action sequences and uses a world model to find high-reward plans.
    """
    def __init__(self, 
                 world_model,
                 action_dim,
                 cfg):
        """
        Initialize CEM planner.
        
        Args:
            world_model: World model (DreamerV3 or SimpleWorldModel) used for imagining future trajectories
            action_dim: Dimensionality of the action space
            cfg: Configuration object
        """
        # TODO: Part 1.3 - Initialize CEM planner
        ## Set up world model reference and determine if using DreamerV3 or SimpleWorldModel
        super().__init__(cfg)
        self.world_model = world_model
        self.action_dim = action_dim
        self.horizon = cfg.planner.horizon
        self.num_samples = cfg.planner.num_samples
        self.num_elites = cfg.planner.num_elites
        self.num_iterations = cfg.planner.num_iterations
        self.use_SimpleWorldModel = True if cfg.model_type == 'simple' else False
        
        
    def plan(self, initial_state, return_best_sequence=True):
        """
        Plan action sequences using CEM to maximize predicted rewards.
        
        Args:
            initial_state: Dictionary containing initial state 
                          - For DreamerV3: {'h', 'z', 'z_probs'}
                          - For SimpleWorldModel: {'pose'}
            return_best_sequence: If True, returns best action sequence; else returns action mean
            
        Returns:
            best_actions: Tensor of shape (horizon, action_dim) with the best action sequence
            best_reward: Float value of the sum of predicted rewards for the best sequence
        """
        # TODO: Part 1.3 - Implement CEM planning algorithm
        ## Sample action sequences, evaluate with world model, select elites, update distribution
        
        # init
        device = next(self.world_model.parameters()).device
        mean = torch.zeros((self.horizon, self.action_dim), device=device)
        std = torch.ones((self.horizon, self.action_dim), device=device)
        
        # run iterative search loop
        for i in range(self.num_iterations):
            # Sample action sequences from a normal distribution
            noise = torch.randn((self.num_samples, self.horizon, self.action_dim), device=device)
            action_sequences = mean + std * noise
            action_sequences = torch.clamp(action_sequences, -1.0, 1.0)
            
            # evaluate the sequences
            rewards = self._evaluate_sequences(initial_state, action_sequences)
            
            # get top actions
            sorted_indices = torch.argsort(rewards, descending=True)
            elite_indices = sorted_indices[:self.num_elites]
            elites = action_sequences[elite_indices]
            
            # update mean and std using the best samples to improve the sampling at each iterations
            mean = elites.mean(dim=0)
            std = elites.std(dim=0)    
            
            # Early stopping if the distribution collapses
            if std.max().item() < 1e-3:
                break
        
        # if ... return the exact best sequence of actions from the last iteration 
        if return_best_sequence:
            best_idx = sorted_indices[0]
            return action_sequences[best_idx], rewards[best_idx]

        # otherwise
        best_action = mean
        best_rewards = rewards[sorted_indices[0]] 
        return best_action, best_rewards
    
    def _evaluate_sequences(self, initial_state, action_sequences):
        """
        Evaluate a batch of action sequences by rolling them out in the world model.
        
        Args:
            initial_state: Dictionary with initial state (RSSM state for DreamerV3 or pose for SimpleWorldModel)
            action_sequences: Tensor of shape (num_samples, horizon, action_dim)
            
        Returns:
            rewards: Tensor of shape (num_samples,) with sum of predicted rewards
        """
        # TODO: Part 1.3 - Route to appropriate evaluation method
        ## Determine if using DreamerV3 or SimpleWorldModel and call appropriate method
        if 'pose' in initial_state:
            return self._evaluate_sequences_simple(initial_state, action_sequences)
        else:
            return self._evaluate_sequences_dreamer(initial_state, action_sequences)
        
            
    def _evaluate_sequences_dreamer(self, initial_state, action_sequences):
        """
        Evaluate sequences using DreamerV3 RSSM-based rollout.
        """
        # TODO: Part 3.3 - Implement CEM planning with DreamerV3
        ## Roll out action sequences in the DreamerV3 world model and compute total rewards
        num_samples, horizon, _ = action_sequences.shape
        device = action_sequences.device
        
        # 1. Expand the initial state to match the number of CEM samples
        # initial_state contains: 'h', 'z', and 'z_probs'. 
        # Typically shape is (1, dim), we expand it to (num_samples, dim)
        current_state = {
            'h': initial_state['h'].repeat(num_samples, 1),
            'z': initial_state['z'].repeat(num_samples, 1),
            'z_probs': initial_state['z_probs'].repeat(num_samples, 1, 1)
        }
        
        total_rewards = torch.zeros(num_samples, device=device)
        
        with torch.no_grad():
            for t in range(horizon):
                actions_t = action_sequences[:, t, :] # Shape: (num_samples, action_dim)
                
                # 2. Step the RSSM
                # We pass embed=None because we are imagining the future without new observations
                next_state, _, _ = self.world_model.rssm_step(current_state, actions_t, embed=None)
                
                # 3. Predict the reward for this new state
                # Combine h and z to feed into the reward network
                features = torch.cat([next_state['h'], next_state['z']], dim=-1)
                
                # DreamerV3 outputs symlog-encoded rewards, we need to decode them 
                # (though for pure ranking, technically you could sum the symlog values, 
                # but standard practice is to sum the true scale rewards)
                pred_symlog_reward = self.world_model.reward_net(features).squeeze(-1) # (num_samples,)
                
                # Inverse of symlog: y = sign(x) * (exp(|x|) - 1)
                # Note: If symlog decoding causes numerical overflow (NaNs) during early training, 
                # you can optionally sum `pred_symlog_reward` directly for the ranking in CEM.
                decoded_reward = torch.sign(pred_symlog_reward) * (torch.exp(torch.abs(pred_symlog_reward)) - 1.0)
                
                # 4. (Optional but recommended) Multiply by the continue probability
                # If the episode ends, subsequent imagined rewards should be 0.
                pred_continue_logits = self.world_model.continue_net(features).squeeze(-1)
                continue_prob = torch.sigmoid(pred_continue_logits)
                
                # Accumulate reward (discounted by the probability that the episode is still running)
                total_rewards += decoded_reward * continue_prob
                
                # Update state for next timestep
                current_state = next_state
                
        return total_rewards
    
    def _evaluate_sequences_simple(self, initial_state, action_sequences):
        """
        Evaluate sequences using SimpleWorldModel pose-based rollout.
        """
        # TODO: Part 1.3 - Implement CEM planning with SimpleWorldModel
        ## Roll out action sequences using SimpleWorldModel and compute total rewards
        num_samples, horizon, _ = action_sequences.shape
        device = action_sequences.device
        base_pose = initial_state['pose'].view(1, -1)
        current_pose = base_pose.repeat(num_samples, 1)
        total_rewards = torch.zeros(num_samples, device=device)
        
        # compute total_rewards by Stepping through time
        for t in range(horizon):
            actions_t = action_sequences[:, t, :] # Shape: (num_samples, action_dim)
            next_pose, reward = self.world_model.predict_next_pose(current_pose, actions_t)
            total_rewards += reward.squeeze()
            current_pose = next_pose
            
        return total_rewards
    
    def forward(self, observations=None, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None, return_full_sequence=False):
        """
        Unified interface for planning that works with both DreamerV3 and SimpleWorldModel.
        This wrapper obtains the current state and plans actions.
        
        Args:
            observations: Tensor of shape (B, T, C, H, W) - input observations (for DreamerV3)
            prev_actions: Previous actions (optional, for state initialization)
            prev_state: Previous state (optional)
            mask_: Mask parameter (kept for API compatibility)
            pose: Pose information (B, pose_dim) - for SimpleWorldModel
            last_action: Last action taken (kept for API compatibility)
            text_goal: Text goal (kept for API compatibility)
            goal_image: Goal image (kept for API compatibility)
            return_full_sequence: If True, returns full planned sequence; else just first action
            
        Returns:
            Dictionary containing:
                - 'actions': Planned action(s) (B, action_dim) or (B, horizon, action_dim)
                - 'predicted_reward': Expected cumulative reward
                - 'final_state': Final state after processing inputs
        """
        # TODO: Part 1.3 - Route forward pass to appropriate model
        ## Determine if using DreamerV3 or SimpleWorldModel and call appropriate method
        
        # pack the inputs into the initial_states
        if self.use_SimpleWorldModel:
            # plan to find the best actions
            initial_states = {"pose": pose}
            best_actions, predicted_reward = self.plan(initial_state=initial_states, return_best_sequence=True)
            
            # format actions_to_return
            if not return_full_sequence:
                next_best_action = best_actions[0].unsqueeze(0) # Shape: (1, action_dim)
                actions_to_return = next_best_action
            else:
                actions_to_return = best_actions.unsqueeze(0)    # Shape: (1, horizon, action_dim)
            return {
                'actions': actions_to_return,
                'predicted_reward': predicted_reward,
                'final_state': prev_state # Simple model doesn't use internal RSSM states
            }
        
        else:
            # if dreamer, roll through RSSM, and plan with policy from current state
            return self._forward_dreamer(
                observations=observations,
                prev_actions=last_action if prev_state is None else prev_actions,
                prev_state=prev_state,
                return_full_sequence=return_full_sequence
            )        
    
    def _forward_dreamer(self, observations, prev_actions, prev_state, return_full_sequence):
        """Forward pass for DreamerV3 model."""
        # TODO: Part 4.2 - Implement DreamerV3 forward pass for policy
        ## Encode observations, roll through RSSM, and plan with policy from current state
        # [Imagine method remains mostly the same, ensuring valid input shapes for heads]

        device = next(self.world_model.parameters()).device
        while observations.dim() > 5:  # unstack
            observations = observations.squeeze(1)
        B, T, C, H, W = observations.shape

        # 1. Encode observations
        embeds = self.world_model.encoder(observations.view(B * T, C, H, W))
        embeds = embeds.view(B, T, -1)

        # 2. Initialize state and actions
        if prev_state is None:
            prev_state = self.world_model.get_initial_state(B, device)
        if prev_actions is None:
            prev_actions = torch.zeros(B, T, self.world_model.action_dim, device=device)

        # 3. Roll through RSSM to get current latent state
        current_state = prev_state
        with torch.no_grad():
            for t in range(T):
                current_state, _, _ = self.world_model.rssm_step(
                    current_state, prev_actions[:, t], embeds[:, t]
                )

        # 4. Plan from current latent state using CEM
        best_actions, predicted_reward = self.plan(
            initial_state=current_state, 
            return_best_sequence=True
        )

        if not return_full_sequence:
            actions_to_return = best_actions[0].unsqueeze(0)  # (1, action_dim)
        else:
            actions_to_return = best_actions.unsqueeze(0)     # (1, horizon, action_dim)

        return {
            'actions': actions_to_return,
            'predicted_reward': predicted_reward,
            'final_state': current_state
        }

    
    def preprocess_state(self, image):
        """Preprocess observation image"""
        # TODO: Preprocess image for input
        ## Resize, normalize, and convert to channel-first format
        
        # convert to float32 tensor
        image = image.to(torch.float32)
        if image.max() > 1.0:
            image = image / 255.0
            
        h, w, tc = image.shape
        c = 3 # RGB has 3 channels
        t = tc // c
        
        # return tensor of shape (T, C, 64, 64)
        from einops import rearrange
        image = rearrange(image, 'h w (t c) -> t c h w', c=c, t=t)
        image = F.interpolate(image, size=(64, 64), mode='bilinear', align_corners=False)
        return image


class PolicyPlanner(GRPBase):
    """
    Policy-based planner that uses a trained policy model to generate action sequences.
    Rolls out the policy over a horizon by predicting actions and states at each timestep.
    (No iterive search at inference time, it does one forward pass via the learned policy)
    """
    MINI_BATCH = 64          # mini-batch size inside update()
    LOG_STD_MIN = -4.0       # clamp log_std to prevent collapse
    LOG_STD_MAX =  2.0
    HELD_OUT_FRAC = 0.2  
    
    def __init__(self, 
                 world_model,
                 policy_model,
                 action_dim,
                 cfg=None,
                 horizon=None):
        """
        Initialize Policy planner.
        
        Args:
            world_model: World model (DreamerV3 or SimpleWorldModel) used for predicting future states
            policy_model: Trained policy model that predicts actions given states
            action_dim: Dimensionality of the action space
            cfg: Configuration object
            horizon: Planning horizon (number of timesteps to plan ahead)
        """
        # TODO: Part 2.2 - Initialize Policy planner
        ## Set up world model, policy model, optimizer, and scheduler
        super().__init__(cfg)
        self.cfg = cfg
        self.world_model = world_model
        self.policy = policy_model
        self.action_dim = action_dim
        self.horizon = horizon
        self.use_SimpleWorldModel = (cfg.model_type == 'simple')
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=0.001)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, 
            start_factor=1.0,  # Start at full learning rate
            end_factor=0.01,    # End at 0 learning rate
            total_iters=cfg.max_iters     # Decay over num_epochs
        )
        self.state_mean = torch.zeros(1, action_dim)
        self.state_std  = torch.ones(1, action_dim)
        
        # check if use Policy-Guided CEM, otherwise policy alone without CEM
        self.planner_type = getattr(cfg.planner, 'type', 'default') if cfg else 'default'


    def update(self, states: torch.tensor, actions: torch.tensor):
        """
        Docstring for update
        Update the policy model using collected states and actions.
        
        :param self: 
        :param states: poses
        :param actions: expert actions
        """
        # TODO: Part 2.2 - Implement policy training
        # Train the policy using behavior cloning on collected state-action pairs
        device = next(self.policy.parameters()).device
        states  = states.to(device).float()
        actions = actions.to(device).float()
        
        # normalization for inference, same one as in the plan()
        self.state_mean = states.mean(dim=0, keepdim=True)
        self.state_std  = states.std(dim=0, keepdim=True).clamp(min=1e-6)
        normalized_states = (states - self.state_mean) / self.state_std
        
        # forward
        self.optimizer.zero_grad()
        predictions    = self.policy(normalized_states)
        action_mean    = predictions[:, :self.action_dim]
        action_log_std = predictions[:, self.action_dim:].clamp(-4, 2)
        std_pred       = action_log_std.exp()

        # NLL loss to handles uncertainty across action dims
        nll  = 0.5 * ((actions - action_mean) / std_pred).pow(2) + action_log_std
        loss = nll.sum(dim=-1).mean()
        
        # update with Grad clipping 
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.scheduler.step()

        # diagnostic
        print(f"[policy] loss={loss.item():.4f} | "
            f"mean_std={std_pred.mean().item():.4f} | "
            f"held_mse={torch.nn.functional.mse_loss(action_mean, actions).item():.4f}")

        return loss.item() 

    
    def plan(self, initial_state, return_best_sequence=True):
        """
        Plan action sequences by rolling out the policy model over the horizon.
        
        Args:
            initial_state: Dictionary containing initial state 
                          - For DreamerV3: {'h', 'z', 'z_probs'}
                          - For SimpleWorldModel: {'pose'}
            return_best_sequence: If True, returns the planned sequence (unused here for consistency)
            
        Returns:
            actions: Tensor of shape (horizon, action_dim) with the planned action sequence
            total_reward: Float value of the sum of predicted rewards
        """
        # TODO: Part 2.2 - Implement policy rollout planning
        ## Roll out the policy over the horizon, predicting actions and accumulating rewards
        self.policy.eval()
        device = next(self.policy.parameters()).device
        
        # get current pose
        if 'pose' in initial_state:
            current_pose = initial_state['pose'].to(device).view(1, -1)  # (1, 7)
        else:
            raise NotImplementedError("DreamerV3 rollout handled in _forward_dreamer")
        
        # init
        action_list = []
        total_rewards = 0.0
    
        with torch.no_grad(): # Ensure no gradients leak during rollout/CEM
            # ---------------------------------------------------------
            # 1. Base Policy Rollout (Serves as output if policy alone or CEM Warm Start)
            # ---------------------------------------------------------
            action_list = []
            base_total_rewards = 0.0
            pose_t = current_pose
            
            for _ in range(self.horizon):
                normalized_state = (pose_t - self.state_mean.to(device)) / self.state_std.to(device)
                
                out = self.policy(normalized_state)
                mean_actions = out[:, :self.action_dim]
                action = mean_actions.clamp(-1.0, 1.0)
                
                next_pose, reward = self.world_model.predict_next_pose(pose_t, action)
                base_total_rewards += reward.squeeze().item()
                pose_t  = next_pose
                action_list.append(action.squeeze(0))
            
            base_actions = torch.stack(action_list, dim=0) # (horizon, 7)
            
            # ---------------------------------------------------------
            # 2. Policy-Guided CEM Logic
            # ---------------------------------------------------------
            if self.planner_type == "policy_guided_cem":
                num_samples = self.cfg.planner.num_samples
                num_elites = self.cfg.planner.num_elites
                num_iterations = self.cfg.planner.num_iterations
                
                # Warm start the CEM mean with the policy's predicted actions
                mean = base_actions.clone()
                std = torch.ones((self.horizon, self.action_dim), device=device)
                
                for i in range(num_iterations):
                    noise = torch.randn((num_samples, self.horizon, self.action_dim), device=device)
                    action_sequences = mean + std * noise
                    action_sequences = torch.clamp(action_sequences, -1.0, 1.0)
                    
                    # Evaluate sequences in parallel using the World Model
                    total_rewards = torch.zeros(num_samples, device=device)
                    eval_pose = current_pose.repeat(num_samples, 1)
                    
                    for t in range(self.horizon):
                        actions_t = action_sequences[:, t, :]
                        next_p, r = self.world_model.predict_next_pose(eval_pose, actions_t)
                        total_rewards += r.squeeze()
                        eval_pose = next_p
                    
                    # Update elites
                    sorted_indices = torch.argsort(total_rewards, descending=True)
                    elite_indices = sorted_indices[:num_elites]
                    elites = action_sequences[elite_indices]
                    
                    mean = elites.mean(dim=0)
                    std = elites.std(dim=0)
                    
                    if std.max().item() < 1e-3:
                        break
                        
                if return_best_sequence:
                    best_idx = sorted_indices[0]
                    return action_sequences[best_idx], total_rewards[best_idx].item()
                
                best_rewards = total_rewards[sorted_indices[0]].item() 
                return mean, best_rewards

            # ---------------------------------------------------------
            # 3. Standard Logic (Fallback)
            # ---------------------------------------------------------
            return base_actions, base_total_rewards 
    
    def forward(self, observations=None, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None, return_full_sequence=False):
        """
        Unified interface for planning that works with both DreamerV3 and SimpleWorldModel.
        This wrapper obtains the current state and plans actions using the policy.
        
        Args:
            observations: Tensor of shape (B, T, C, H, W) - input observations (for DreamerV3)
            prev_actions: Previous actions (optional, for state initialization)
            prev_state: Previous state (optional)
            mask_: Mask parameter (kept for API compatibility)
            pose: Pose information (B, pose_dim) - for SimpleWorldModel
            last_action: Last action taken (kept for API compatibility)
            text_goal: Text goal (kept for API compatibility)
            goal_image: Goal image (kept for API compatibility)
            return_full_sequence: If True, returns full planned sequence; else just first action
            
        Returns:
            Dictionary containing:
                - 'actions': Planned action(s) (B, action_dim) or (B, horizon, action_dim)
                - 'predicted_reward': Expected cumulative reward
                - 'final_state': Final state after processing inputs
        """
        # TODO: Part 2.2 - Route forward pass to appropriate model
        ## Determine if using DreamerV3 or SimpleWorldModel and call appropriate method
        if self.use_SimpleWorldModel:
            return self._forward_simple(pose, return_full_sequence)
        else:
            return self._forward_dreamer(observations, prev_actions, prev_state, return_full_sequence)
    
    def _forward_dreamer(self, observations, prev_actions, prev_state, return_full_sequence):
        """Forward pass for DreamerV3 model."""
        # TODO: Part 4.2 - Implement DreamerV3 forward pass for policy
        ## Encode observations, roll through RSSM, and plan with policy from current state
        device = next(self.world_model.parameters()).device
        
        # fix channel order if observations are channel-last (B, T, H, W, C)
        if observations.shape[-1] in [1, 3]:  # channel-last
            observations = observations.permute(0, 1, 4, 2, 3)  # -> (B, T, C, H, W)
        B, T, C, H, W = observations.shape

        # 1. Encode observations
        embeds = self.world_model.encoder(observations.view(B * T, C, H, W))
        embeds = embeds.view(B, T, -1)

        # 2. Initialize state and actions
        if prev_state is None:
            prev_state = self.world_model.get_initial_state(B, device)
        if prev_actions is None:
            prev_actions = torch.zeros(B, T, self.world_model.action_dim, device=device)

        # 3. Roll through RSSM to get current latent state
        current_state = prev_state
        with torch.no_grad():
            for t in range(T):
                current_state, _, _ = self.world_model.rssm_step(
                    current_state, prev_actions[:, t], embeds[:, t]
                )

        # 4. Plan from current latent state using policy
        # PolicyPlanner.plan() expects 'pose' for SimpleWorldModel — 
        # for DreamerV3 it raises NotImplementedError, so we do the rollout directly here
        self.policy.eval()
        action_list = []
        total_rewards = 0.0
        state_t = current_state

        with torch.no_grad():
            for _ in range(self.horizon):
                features = torch.cat([state_t['h'], state_t['z']], dim=-1)  # (B, feat_dim)
                out = self.policy(features)
                action = out[:, :self.action_dim].clamp(-1.0, 1.0)

                state_t, _, _ = self.world_model.rssm_step(state_t, action, embed=None)
                features_next = torch.cat([state_t['h'], state_t['z']], dim=-1)
                reward = self.world_model.reward_net(features_next).squeeze(-1)
                total_rewards += reward.mean().item()
                action_list.append(action.squeeze(0))

        best_actions = torch.stack(action_list, dim=0)  # (horizon, action_dim)

        if not return_full_sequence:
            actions_to_return = best_actions[0].unsqueeze(0)  # (1, action_dim)
        else:
            actions_to_return = best_actions.unsqueeze(0)     # (1, horizon, action_dim)

        return {
            'actions': actions_to_return,
            'predicted_reward': total_rewards,
            'final_state': current_state
        }
    
    def _forward_simple(self, pose, return_full_sequence):
        """Forward pass for SimpleWorldModel."""
        # TODO: Part 2.2 - Implement SimpleWorldModel forward pass for policy
        ## Plan from current pose using policy with SimpleWorldModel
        
        # plan with roll 
        initial_state = {"pose": pose}
        best_actions, predicted_reward = self.plan(initial_state)
        
        # return actions
        if return_full_sequence:
            actions_out = best_actions.unsqueeze(0)          # (1, horizon, 7)
        else:
            actions_out = best_actions[0].unsqueeze(0)       # (1, 7)
        return {
            'actions'          : actions_out,
            'predicted_reward' : predicted_reward,
            'final_state'      : None,
        }


class RandomPlanner(GRPBase):
    """
    Random action planner that generates random actions uniformly distributed between -1 and 1.
    Useful as a baseline for comparing planning algorithms.
    """
    def __init__(self, 
                 action_dim,
                 cfg):
        """
        Initialize Random planner.
        
        Args:
            world_model: World model (optional, not used but kept for API compatibility)
            action_dim: Dimensionality of the action space (default: 7)
            cfg: Configuration object (optional)
            horizon: Planning horizon (number of timesteps to plan ahead)
        """
        super(RandomPlanner, self).__init__(cfg)
        
        self.action_dim = action_dim
            
    def forward(self, observations=None, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None, return_full_sequence=False):
        """
        Unified interface for planning that generates random actions.
        
        Args:
            observations: Tensor of shape (B, T, C, H, W) - input observations (optional)
            prev_actions: Previous actions (optional)
            prev_state: Previous state (optional)
            mask_: Mask parameter (kept for API compatibility)
            pose: Pose information (B, pose_dim) - for SimpleWorldModel
            last_action: Last action taken (kept for API compatibility)
            text_goal: Text goal (kept for API compatibility)
            goal_image: Goal image (kept for API compatibility)
            return_full_sequence: If True, returns full planned sequence; else just first action
            
        Returns:
            Dictionary containing:
                - 'actions': Random action(s) (B, action_dim) or (B, horizon, action_dim)
                - 'predicted_reward': 0.0 (no prediction for random actions)
                - 'final_state': None or dummy state
        """
        ## compute random actions
        actions = torch.rand((1, self.action_dim), device=pose.device) * 2 - 1  # (1, action_dim) in range [-1, 1]
        
        return {
            'actions': actions,
            'predicted_reward': 0.0,
            'final_state': prev_state if prev_state is not None else None
        }