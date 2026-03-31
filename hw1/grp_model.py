import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def get_patches_fast(images, cfg):
    from einops import rearrange
    batch_size, height, width, channels = images.shape
    patch_size = cfg.patch_size ## n_patches = 8

    patches = rearrange(images[:,:,:,:3], 'b (h p1) (w p2) c -> b (h w) (p1 p2 c)', p1 = patch_size, p2 = patch_size)
    if channels > 3:
        ## History stacking in the channel dimension for observations only, not goal images.
        patches = rearrange(images, 'b (h p1) (w p2) (c hs) -> b (h w hs) (p1 p2 c)', p1 = patch_size, p2 = patch_size, hs=cfg.policy.obs_stacking) ## Stack the history in the channel dimension
    return patches


def calc_positional_embeddings(seq_len, d_model):
    import math
    import torch
    
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    return pe


class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size, n_embd, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B,T,C = x.shape
        # TODO: 
        ## Provide the block masking logic for the attention head
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2,-1) * C**-0.5
        if mask is not None:
            wei = wei.masked_fill(mask == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, dropout):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, n_embd=n_embd, dropout=dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        with torch.profiler.record_function("Self-Attention"):
            out = torch.cat([h(x, mask) for h in self.heads], dim=-1)
            out = self.dropout(self.proj(out))
        return out


class FeedFoward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size, n_embd=n_embd, dropout=dropout)
        self.ffwd = FeedFoward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x, mask=None):
        x = x + self.sa(self.ln1(x), mask)
        x = x + self.ffwd(self.ln2(x))
        return x


class GRP(nn.Module):
    def __init__(self, cfg, mlp_ratio=4):
        super(GRP, self).__init__()
        self._cfg = cfg
        chars = cfg.dataset.chars_list
        cfg.vocab_size = len(chars)
        # TODO:
        ## Provide the logic for the GRP network
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)

        # Patch embedding
        self.patch_dim = cfg.patch_size * cfg.patch_size * 3  
        self.patch_embedding = nn.Linear(self.patch_dim, cfg.n_embd)

        # Special tokens
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.n_embd))
        self.goal_img_token = nn.Parameter(torch.randn(1, 1, cfg.n_embd))

        # 4) Transformer encoder blocks
        self.blocks = nn.Sequential(*[
            Block(cfg.n_embd, cfg.n_head, cfg.dropout) 
            for _ in range(cfg.n_blocks)
        ])

        # Layer norm and classification head
        self.ln_f = nn.LayerNorm(cfg.n_embd)

        # 5) Classification MLPk
        if cfg.policy.discrete_action:
            # discrete
            output_dim = cfg.action_dim * cfg.policy.num_bins * cfg.policy.action_stacking
        else:
            # continuous
            output_dim = cfg.action_dim * cfg.policy.action_stacking

        self.head = nn.Linear(cfg.n_embd, output_dim)
    
        # Apply weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, obs_images, goals_txt, goal_images, target_actions=None, pose=None, mask_=False):
        n, c, h, w = obs_images.shape
        obs_patches = get_patches_fast(obs_images, self._cfg) # (B, num_patches, patch_dim)
        patches_g = get_patches_fast(goal_images, self._cfg) # # (B, num_patches_g, patch_dim)
        if self._cfg.dataset.encode_with_t5:
            goals_e = goals_txt
            B, T, E = goals_txt.shape
        else:
            goals_e = self.token_embedding_table(goals_txt) # (B, max_block_size, n_embd)
            B, E = goals_txt.shape
            T = self._cfg.max_block_size

        # TODO: 
        ## Provide the logic to produce the output and loss for the GRP
        # Map the vector corresponding to each patch to the hidden size dimension
        obs_tokens = self.patch_embedding(obs_patches)      # outputs (B, num_patches, n_embd)
        goal_img_tokens = self.patch_embedding(patches_g)   # outputs (B, num_patches_g, n_embd)

        # Add classification and goal_img tokens to the tokens
        cls_tokens = self.cls_token.expand(B, -1, -1)       # outputs (B, 1, n_embd)
        goal_sep = self.goal_img_token.expand(B, -1, -1)    # outputs (B, 1, n_embd)
        tokens = torch.cat([cls_tokens, obs_tokens, goals_e, goal_sep, goal_img_tokens], dim=1)

        # Add positional embedding
        seq_len = tokens.shape[1]
        pos_emb = calc_positional_embeddings(seq_len, self._cfg.n_embd).to(tokens.device)
        tokens = tokens + pos_emb.unsqueeze(0)  # outputs (B, seq_len, n_embd)

        # masking
        mask = None
        if mask_ and self.training:
            mask = self.make_random_mask(B, T, obs_tokens, goal_img_tokens, tokens, seq_len)

        # Transformer Blocks
        for block in self.blocks:
            tokens = block(tokens, mask)
        tokens = self.ln_f(tokens)

        # Compute output and loss
        cls_output = tokens[:, 0, :]
        logits = self.head(cls_output)  # (B, output_dim)
        loss = None
        if target_actions is not None:
            if self._cfg.policy.discrete_action:
                # discrete
                # Reshape for cross-entropy: (B, action_dim * action_stacking, num_bins)
                logits_reshaped = logits.view(B, self._cfg.action_dim * self._cfg.policy.action_stacking, self._cfg.policy.num_bins)
                targets_reshaped = target_actions.view(B, self._cfg.action_dim * self._cfg.policy.action_stacking)
                loss = F.cross_entropy(logits_reshaped.transpose(1, 2), targets_reshaped.long())
            else:
                # MSE loss for continuous actions
                loss = F.mse_loss(logits, target_actions)
        
        out = logits
        return (out, loss)

    def make_random_mask(self, B, T, obs_tokens, goal_img_tokens, tokens, seq_len):
        # Create block mask: randomly mask either text goal or image goal
        # All tokens can attend to obs and cls, but goal modalities are masked
        num_obs = obs_tokens.shape[1]
        num_goal_img = goal_img_tokens.shape[1]
            
        mask = torch.ones(B, seq_len, seq_len, device=tokens.device)
            
        # Randomly choose which goal modality to mask for each sample
        mask_text = torch.rand(B, device=tokens.device) > 0.5
            
        for b in range(B):
            if mask_text[b]:
                # Mask text goal: prevent attending to text tokens
                text_start = 1 + num_obs
                text_end = text_start + T
                mask[b, :, text_start:text_end] = 0
            else:
                # Mask image goal: prevent attending to goal image tokens
                goal_img_start = 1 + num_obs + T + 1
                mask[b, :, goal_img_start:] = 0
        return mask
    
    def resize_image(self, image):
        """
        Docstring for resize_image
        
        :param self: Description
        :param image: Description
        self._resize_state = lambda sf:   cv2.resize(np.array(sf, dtype=np.float32), (cfg.image_shape[0], cfg.image_shape[1]))  # resize state
        """
        import cv2
        import numpy as _np
        img = _np.array(image, dtype=_np.float32)
        img = cv2.resize(img, (self._cfg.image_shape[0], self._cfg.image_shape[1]))
        return img

    def normalize_state(self, image):
        """
        Docstring for preprocess_state
        
        :param self: Description
        :param image: Description
        self._encode_state = lambda af:   ((af/(255.0)*2.0)-1.0) # encoder: take a float, output an integer
        self._resize_state = lambda sf:   cv2.resize(np.array(sf, dtype=np.float32), (cfg.image_shape[0], cfg.image_shape[1]))  # resize state
        """
        # img = _np.array(image, dtype=_np.float32)
        # img = cv2.resize(img, (self._cfg.image_shape[0], self._cfg.image_shape[1]))
        enc = ((image / 255.0) * 2.0) - 1.0
        # t = _torch.tensor(enc, dtype=_torch.float32, device=self._cfg.device)
        return enc
    
    def preprocess_state(self, image):
        img = self.resize_image(image)
        img = self.normalize_state(img)
        return img

    def preprocess_goal_image(self, image):
        return self.preprocess_state(image)

    def encode_text_goal(self, goal, tokenizer=None, text_model=None):
        import numpy as _np
        import torch as _torch
        if self._cfg.dataset.encode_with_t5:
            if tokenizer is None or text_model is None:
                raise ValueError("tokenizer and text_model must be provided when using T5 encoding")
            # TODO:    
            ## Provide the logic converting text goal to T5 embedding tensor
            # Tokenize and encode with T5
            input_ids = tokenizer(goal, return_tensors="pt", padding='max_length', 
                                max_length=self._cfg.max_block_size, truncation=True).input_ids.to(self._cfg.device)
            
            # Get T5 embeddings
            with _torch.no_grad():
                embeddings = text_model.encoder(input_ids).last_hidden_state  # (1, seq_len, n_embd)
            
            return embeddings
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

    def decode_action(self, action_tensor):
        
        """
        Docstring for decode_action
        
        :param self: Description
        :param action_tensor: Description
        self._decode_action = lambda binN: (binN * action_std) + action_mean  # Undo mapping to [-1, 1]
        """
        import torch as _torch
        ## The action tensor is of shape (batch_size, action_dim * action_stacking) so we need to repeat the mean and std per action stacking
        action_mean = _torch.tensor(np.repeat(self._cfg.dataset.action_mean, self._cfg.policy.action_stacking), dtype=action_tensor.dtype, device=action_tensor.device)
        action_std = _torch.tensor(np.repeat(self._cfg.dataset.action_std, self._cfg.policy.action_stacking), dtype=action_tensor.dtype, device=action_tensor.device)
        # MODIFIED
        if self._cfg.policy.discrete_action:
            # action_tensor here contains LOGITS (flat shape) from the model forward pass
            # Reshape to (total_action_dims, num_bins)
            logits = action_tensor.view(-1, self._cfg.policy.num_bins)
            
            # Argmax to get the most likely bin index
            indices = _torch.argmax(logits, dim=-1).float()
            
            # Map indices [0, N-1] back to continuous range [-1, 1]
            num_bins = self._cfg.policy.num_bins
            action_norm = (indices / (num_bins - 1)) * 2 - 1
            
            action_tensor = action_norm

        return (action_tensor * action_std) + action_mean
    
    def encode_action(self, action_float):
        """
        Docstring for encode_action
        
        :param self: Description
        :param action_float: Description
        self._encode_action = lambda af:   (af - action_mean)/(action_std) # encoder: take a float, output an integer
        """
        import torch as _torch
        action_mean = _torch.tensor(self._cfg.dataset.action_mean, dtype=action_float.dtype, device=action_float.device)
        action_std = _torch.tensor(self._cfg.dataset.action_std, dtype=action_float.dtype, device=action_float.device)
        
        # MODIFIED
        normalized_action = (action_float - action_mean) / action_std

        if self._cfg.policy.discrete_action:
             # 2. Discretize to [0, num_bins-1]
             # Clip to [-1, 1] to ensure valid bins
             normalized_action = normalized_action.clamp(-1, 1)
             
             # Map [-1, 1] -> [0, num_bins-1]
             num_bins = self._cfg.policy.num_bins
             bins = ((normalized_action + 1) / 2 * (num_bins - 1)).round().long()
             return bins
        else:
             return normalized_action


@torch.no_grad()
def estimate_loss(model, dataset):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(model._cfg.eval_iters)
        for k in range(model._cfg.eval_iters):
            images, x_pose, text_goal, x_goal_img, target_actions = dataset.get_batch_grp(split, model._cfg, model._cfg.batch_size)
            logits, loss = model(images, text_goal, x_goal_img, target_actions, pose=x_pose)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
