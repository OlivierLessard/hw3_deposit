import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical, Independent
import numpy as np

def symlog(x):
    """
    Symmetric log transformation.
    Squashes large values while preserving sign and small values.
    y = sign(x) * ln(|x| + 1)
    """
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)

class GRPBase(nn.Module):
    """Base class for GRP models"""
    def __init__(self, cfg):
        super(GRPBase, self).__init__()
        self._cfg = cfg

    def encode_text_goal(self, goal, tokenizer=None, text_model=None):
        import numpy as _np
        import torch as _torch
        if self._cfg.dataset.encode_with_t5:
            if tokenizer is None or text_model is None:
                raise ValueError("tokenizer and text_model must be provided when using T5 encoding")
            # TODO:    
            ## Provide the logic converting text goal to T5 embedding tensor
            pass
        else:
            pad = " " * self._cfg.max_block_size
            goal_ = goal[:self._cfg.max_block_size] + pad[len(goal):self._cfg.max_block_size]
            try:
                stoi = {c: i for i, c in enumerate(self._cfg.dataset.chars_list)}
                ids = [stoi.get(c, 0) for c in goal_]
            except Exception:
                ids = [0] * self._cfg.max_block_size
            return _torch.tensor(_np.expand_dims(_np.array(ids, dtype=_np.int64), axis=0), dtype=_torch.long, device=self._cfg.device)

    def process_text_embedding_for_buffer(self, goal, tokenizer=None, text_model=None):
        """
        Process text goal embedding for storing in the circular buffer.
        Returns a numpy array of shape (max_block_size, n_embd) without batch dimension.
        """
        import numpy as _np
        if tokenizer is None or text_model is None:
            raise ValueError("tokenizer and text_model must be provided when using T5 encoding")
        
        goal_ = _np.zeros((self._cfg.max_block_size, self._cfg.n_embd), dtype=_np.float32)
        input_ids = tokenizer(goal, return_tensors="pt").input_ids
        goal_t = text_model.encoder(input_ids).last_hidden_state.detach().cpu().numpy()
        goal_[:len(goal_t[0]), :] = goal_t[0][:self._cfg.max_block_size]
        return goal_


    def resize_image(self, image):
        """Resize image to match model input size"""
        import cv2
        import numpy as _np
        img = _np.array(image, dtype=_np.float32)
        img = cv2.resize(img, (self._cfg.image_shape[0], self._cfg.image_shape[1]))
        return img

    def normalize_state(self, image):
        """Normalize image to [-1, 1] range"""
        enc = ((image / 255.0) * 2.0) - 1.0
        return enc
    
    def preprocess_state(self, image):
        """Preprocess observation image"""
        img = self.resize_image(image)
        img = self.normalize_state(img)
        return img

    def preprocess_goal_image(self, image):
        """Preprocess goal image"""
        return self.preprocess_state(image)

    def decode_action(self, action_tensor):
        """Decode normalized actions to original action space"""
        import torch as _torch
        action_mean = _torch.tensor(np.repeat([self._cfg.dataset.action_mean], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                   dtype=action_tensor.dtype, device=action_tensor.device)
        action_std = _torch.tensor(np.repeat([self._cfg.dataset.action_std], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                  dtype=action_tensor.dtype, device=action_tensor.device)
        return (action_tensor * (action_std)) + action_mean

    def encode_action(self, action_float):
        """Encode actions to normalized space [-1, 1]"""
        import torch as _torch
        ## If the action_float has length greater than action_dim then use stacking otherwise just use normal standardiaztion vectors
        if action_float.shape[1] == len(self._cfg.dataset.action_mean):
            action_mean = _torch.tensor(self._cfg.dataset.action_mean, dtype=action_float.dtype, device=action_float.device)
            action_std = _torch.tensor(self._cfg.dataset.action_std, dtype=action_float.dtype, device=action_float.device)
            return (action_float - action_mean) / (action_std)  

        action_mean = _torch.tensor(np.repeat([self._cfg.dataset.action_mean], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                   dtype=action_float.dtype, device=action_float.device)
        action_std = _torch.tensor(np.repeat([self._cfg.dataset.action_std], self._cfg.policy.action_stacking, axis=0).flatten(), 
                                  dtype=action_float.dtype, device=action_float.device)
        return (action_float - action_mean) / (action_std)
    
    def decode_pose(self, pose_tensor):
        """
        Docstring for decode_pose
        
        :param self: Description
        :param pose_tensor: Description
        self._decode_state = lambda sinN: (sinN * state_std) + state_mean  # Undo mapping to [-1, 1]
        """
        import torch as _torch
        pose_mean = _torch.tensor(self._cfg.dataset.pose_mean, dtype=pose_tensor.dtype, device=pose_tensor.device)
        pose_std = _torch.tensor(self._cfg.dataset.pose_std, dtype=pose_tensor.dtype, device=pose_tensor.device)
        return (pose_tensor * (pose_std)) + pose_mean
    
    def encode_pose(self, pose_float):
        """
        Docstring for encode_pose
        
        :param self: Description
        :param pose_float: Description
        self._encode_pose = lambda pf:   (pf - pose_mean)/(pose_std) # encoder: take a float, output an integer
        """
        import torch as _torch
        pose_mean = _torch.tensor(self._cfg.dataset.pose_mean, dtype=pose_float.dtype, device=pose_float.device)
        pose_std = _torch.tensor(self._cfg.dataset.pose_std, dtype=pose_float.dtype, device=pose_float.device)
        return (pose_float - pose_mean) / (pose_std)

class DreamerV3(GRPBase):
    def __init__(self, 
                 obs_shape=(3, 128, 128),  # Updated default to match your error
                 action_dim=6, 
                 stoch_dim=32, 
                 discrete_dim=32, 
                 deter_dim=512, 
                 hidden_dim=512, cfg=None):
        # TODO: Part 3.1 - Initialize DreamerV3 architecture
        ## Define encoder, RSSM components (GRU, prior/posterior nets), and decoder heads
        super().__init__(cfg)
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.stoch_dim = stoch_dim
        self.discrete_dim = discrete_dim
        self.deter_dim = deter_dim
        
        self.encoder = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        self.embed_dim = 256 * 4 * 4
        
        # Recurrent deterministic state (h)
        self.gru = nn.GRUCell(self.stoch_dim * self.discrete_dim + self.action_dim, self.deter_dim)
        
        # Dynamics Model (Prior): h_t -> z_t
        self.prior_net = nn.Sequential(
            nn.Linear(self.deter_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.stoch_dim * self.discrete_dim)
        )

        # Representation Model (Posterior): h_t + embed_t -> z_t
        self.post_net = nn.Sequential(
            nn.Linear(self.deter_dim + self.embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.stoch_dim * self.discrete_dim)
        )
        
        # 3. Image Decoder (CNN)
        # Reconstructs from (h, z)
        self.decoder_input = nn.Linear(self.deter_dim + self.stoch_dim * self.discrete_dim, self.embed_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, obs_shape[0], kernel_size=4, stride=2, padding=1)
            # Not using tanh here, as we typically output mean of a distribution or MSE target
        )
        
        # 4. Prediction Heads
        # Reward predictor: (h, z) -> reward
        self.reward_net = nn.Sequential(
            nn.Linear(self.deter_dim + self.stoch_dim * self.discrete_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Continue predictor: (h, z) -> probability of continuation
        self.continue_net = nn.Sequential(
            nn.Linear(self.deter_dim + self.stoch_dim * self.discrete_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    # ... [Helper methods same as before] ...

    def get_initial_state(self, batch_size, device):
        return {
            'h': torch.zeros(batch_size, self.deter_dim, device=device),
            'z': torch.zeros(batch_size, self.stoch_dim * self.discrete_dim, device=device),
            'z_probs': torch.zeros(batch_size, self.stoch_dim, self.discrete_dim, device=device)
        }

    def sample_stochastic(self, logits, training=True):
        # TODO: Part 3.1 - Implement stochastic sampling
        ## Sample from discrete categorical distribution using logits
        probs = torch.softmax(logits, dim=-1)
        
        if not training:
            # Deterministic/Greedy sampling during inference (or could sample, depending on preference)
            index = torch.argmax(probs, dim=-1)
            sample = F.one_hot(index, num_classes=self.discrete_dim).float()
        else:
            # Differentiable sampling using Straight-Through Estimator
            dist = OneHotCategorical(logits=logits)
            sample = dist.sample()
            # STE magic: Sample passes gradients back to probs
            sample = sample + probs - probs.detach()
            
        return sample
        

    def rssm_step(self, prev_state, action, embed=None):
        # TODO: Part 3.1 - Implement RSSM step
        ## Update deterministic state (h) with GRU, compute prior and posterior distributions
        h_prev = prev_state['h']
        z_prev = prev_state['z'] # Flattened shape: (B, stoch_dim * discrete_dim)
        
        # 1. Compute next deterministic state h_t+1
        gru_input = torch.cat([z_prev, action], dim=-1)
        h_next = self.gru(gru_input, h_prev)
        
        # 2. Compute prior z_t+1 (Dynamics Model)
        prior_logits = self.prior_net(h_next).view(-1, self.stoch_dim, self.discrete_dim)
        
        # 3. Compute posterior z_t+1 (Representation Model) if embed is provided
        post_logits = None
        if embed is not None:
            post_input = torch.cat([h_next, embed], dim=-1)
            post_logits = self.post_net(post_input).view(-1, self.stoch_dim, self.discrete_dim)
            z_next = self.sample_stochastic(post_logits, training=self.training)
            logits_to_save = post_logits
        else:
            # Imagine step: no observation available, use prior
            z_next = self.sample_stochastic(prior_logits, training=self.training)
            logits_to_save = prior_logits
            
        z_next_flat = z_next.view(-1, self.stoch_dim * self.discrete_dim)
        z_probs = torch.softmax(logits_to_save, dim=-1)
        
        next_state = {
            'h': h_next,
            'z': z_next_flat,
            'z_probs': z_probs
        }
        
        return next_state, prior_logits, post_logits

    def forward(self, observations, prev_actions=None, prev_state=None,
                mask_=True, pose=None, last_action=None,
                text_goal=None, goal_image=None):
        # TODO: Part 3.2 - Implement DreamerV3 forward pass
        ## Encode images, unroll RSSM, and compute reconstructions and heads
            
        B, T, C, H, W = observations.shape
        device = observations.device

        # 1. Encode all images in the sequence
        embeds = self.encoder(observations.view(B * T, C, H, W))
        embeds = embeds.view(B, T, -1)

        # 2. Initialize state if not provided
        if prev_state is None:
            prev_state = self.get_initial_state(B, device)

        # FIX 1: prev_actions was referenced as 'actions' (undefined variable)
        # FIX 2: handle None prev_actions — at t=0 there's no previous action
        if prev_actions is None:
            prev_actions = torch.zeros(B, T, self.action_dim, device=device)

        posts_h, posts_z, priors_logits, posts_logits = [], [], [], []

        # 3. Sequential RSSM unroll
        for t in range(T):
            state, prior_log, post_log = self.rssm_step(prev_state, prev_actions[:, t], embeds[:, t])

            posts_h.append(state['h'])
            posts_z.append(state['z'])
            priors_logits.append(prior_log)
            posts_logits.append(post_log)
            prev_state = state

        # Stack into (B, T, dim)
        posts_h = torch.stack(posts_h, dim=1)
        posts_z = torch.stack(posts_z, dim=1)

        # 4. Compute features and decode
        features = torch.cat([posts_h, posts_z], dim=-1)  # (B, T, deter_dim + stoch_dim*discrete_dim)

        # Image reconstruction
        # FIX 3: decoder_input outputs embed_dim=256*4*4, so reshape to (B*T, 256, 4, 4) before decoder
        recon = self.decoder_input(features.view(B * T, -1))               # (B*T, embed_dim)
        recon = self.decoder(recon.view(B * T, 256, 4, 4))                 # (B*T, C, H, W)
        recon = recon.view(B, T, C, H, W)

        # Reward and Continue predictions
        reward_pred = self.reward_net(features.view(B * T, -1)).view(B, T, 1)
        continue_pred = self.continue_net(features.view(B * T, -1)).view(B, T, 1)

        return {
            'reconstructions': recon,
            'rewards': reward_pred,
            'continues': continue_pred,
            'priors_logits': torch.stack(priors_logits, dim=1),   
            'posts_logits': torch.stack(posts_logits, dim=1),  
            'posts_h': posts_h,
            'posts_z': posts_z,
            'final_state': prev_state
        }       

    # [Imagine method remains mostly the same, ensuring valid input shapes for heads]
    def preprocess_state(self, image):
        """Preprocess observation image"""
        img = self.resize_image(image)
        img = self.normalize_state(img)
        ## Change numpy array from channel-last to channel-first
        img = np.transpose(img, (2, 0, 1))  # (H, W, C) -> (C, H, W)
        # img = img.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
        return img
    
    def compute_loss(self, output, images, rewards, dones, device):
        """
        Compute the total loss for DreamerV3 model training.
        
        Args:
            output: Dictionary containing model outputs (reconstructions, rewards, continues, priors_logits, posts_logits)
            images: Ground truth images tensor
            rewards: Ground truth rewards tensor
            dones: Ground truth done flags tensor
            device: Device to perform computations on
            pred_coeff: Coefficient for prediction losses (reconstruction + reward + continue)
            dyn_coeff: Coefficient for dynamics loss
            rep_coeff: Coefficient for representation loss
        
        Returns:
            Dictionary containing:
                - total_loss: Combined weighted loss
                - recon_loss: Reconstruction loss
                - reward_loss: Reward prediction loss
                - continue_loss: Continue prediction loss
                - dyn_loss: Dynamics loss (KL divergence)
                - rep_loss: Representation loss (KL divergence)
        """
        # TODO: Part 3.2 - Implement DreamerV3 loss computation
        ## Compute reconstruction, reward, KL divergence losses and combine them
        recons = output['reconstructions']
        pred_rewards = output['rewards']
        pred_continues = output['continues']
        priors = output['priors_logits']   
        posts = output['posts_logits'] 
        
        # 1. Reconstruction Loss
        recon_loss = F.mse_loss(recons, images)
        
        # 2. Reward Loss (using symlog for stability on varying reward scales)
        if rewards.dim() == 2:
            rewards = rewards.unsqueeze(-1)
        symlog_rewards = symlog(rewards)
        reward_loss = F.mse_loss(pred_rewards, symlog_rewards)
        
        # 3. Continue Loss (Binary Cross Entropy)
        # We predict the probability of the episode continuing (1 - done)
        if dones.dim() == 2:
            dones = dones.unsqueeze(-1)
        targets_continue = 1.0 - dones
        # BCEWithLogits is numerically stable compared to BCE on sigmoids
        continue_loss = F.binary_cross_entropy_with_logits(pred_continues, targets_continue)
        
        # 4. KL Balancing (Dynamics and Representation Loss)
        # Calculate distributions from logits
        prior_dist = OneHotCategorical(logits=priors)
        post_dist = OneHotCategorical(logits=posts)
        
        # Detached distributions for stop-gradients
        prior_dist_sg = OneHotCategorical(logits=priors.detach())
        post_dist_sg = OneHotCategorical(logits=posts.detach())
        
        # Dynamics Loss: Train prior toward posterior (posterior is detached)
        dyn_loss = torch.distributions.kl.kl_divergence(post_dist_sg, prior_dist).sum(-1).mean()
        
        # Representation Loss: Train posterior toward prior (prior is detached)
        rep_loss = torch.distributions.kl.kl_divergence(post_dist, prior_dist_sg).sum(-1).mean()
        
        # 5. Weighted Combination
        # Typical Dreamer weights: prioritize training the prior (dynamics) over shifting the posterior (rep)
        pred_coeff = 1.0
        dyn_coeff = 0.5
        rep_coeff = 0.1
        recon_coeff = 0.1  # low weight for reconstruction loss as mentionned in the class  
        
        total_loss = (pred_coeff * (recon_coeff * recon_loss + reward_loss + continue_loss) + 
                     (dyn_coeff * dyn_loss) + 
                     (rep_coeff * rep_loss))
        
        return {
            "total_loss": total_loss,
            "recon_loss": recon_loss,
            "reward_loss": reward_loss,
            "continue_loss": continue_loss,
            "dyn_loss": dyn_loss,
            "rep_loss": rep_loss
        }

