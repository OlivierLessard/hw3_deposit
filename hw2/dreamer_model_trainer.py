import sys

import dill
from omegaconf import DictConfig, OmegaConf
import hydra
import torch
from torchvision import transforms
import os
import h5py
import numpy as np
from dreamerV3 import DreamerV3
from simple_world_model import SimpleWorldModel
from planning import CEMPlanner, PolicyPlanner, RandomPlanner
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv, DenseRewardEnv
import random
from sim_eval import eval_libero
from collections import deque


# Factory function to instantiate the correct model
def create_model(model_type, img_shape, action_dim, device, cfg):
    """
    Factory function to create a world model based on the specified type.
    
    Args:
        model_type: 'dreamer' or 'simple' 
        img_shape: Image shape [C, H, W]
        action_dim: Dimensionality of actions
        device: torch device
        cfg: Configuration object
        
    Returns:
        model: Instantiated model
    """
    if model_type.lower() == 'dreamer':
        model = DreamerV3(obs_shape=img_shape, action_dim=action_dim, cfg=cfg).to(device)
    elif model_type.lower() == 'simple':
        model = SimpleWorldModel(action_dim=action_dim, pose_dim=7, hidden_dim=256, cfg=cfg).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Choose 'dreamer' or 'simple'.")
    
    return model


class ModelTrainingWrapper:
    """
    Wrapper to provide unified interface for training different world models.
    Handles differences in forward passes and loss computation between models.
    """
    def __init__(self, model, model_type, device):
        self.model = model
        self.model_type = model_type.lower()
        self.device = device
        
    def forward_pass(self, images, poses, actions):
        """
        Unified forward pass that works with both model types.
        
        Args:
            images: Image tensor (B, T, H, W, C) or None for simple model
            poses: Pose tensor (B, T, 7)
            actions: Action tensor (B, T, 7)
            
        Returns:
            output: Model output (format depends on model type)
        """
        if self.model_type == 'dreamer':
            return self.model(images, actions)
        elif self.model_type == 'simple':
            # SimpleWorldModel expects normalized inputs
            # Slice inputs here so the model predicts T-1 steps
            pose_inputs = poses[:, :-1, :]
            action_inputs = actions[:, :-1, :]
            norm_poses = self.model.encode_pose(pose_inputs)
            norm_actions = self.model.encode_action(action_inputs)
            return self.model(norm_poses, norm_actions)  # next_pose_pred, reward_pred
    
    def compute_loss(self, output, images, rewards, dones, poses, actions ):
        """
        Compute loss in a way that works for both model types.
        
        Args:
            output: Output from forward_pass
            images: Image tensor
            rewards: Reward tensor
            dones: Done tensor
            poses: Pose tensor (used for SimpleWorldModel)
            actions: Action tensor (used for SimpleWorldModel)
            pred_coeff, dyn_coeff, rep_coeff: Loss coefficients (used for DreamerV3)
            
        Returns:
            losses: Dictionary with loss information
        """
        if self.model_type == 'dreamer':
            # Use DreamerV3 loss computation
            return self.model.compute_loss(
                output, images, rewards, dones, self.device
            )
                
        elif self.model_type == 'simple':
            # TODO: Part 1.2 - Implement SimpleWorldModel training loss
            ## Compute MSE loss between predicted and target poses/rewards
            next_normalized_pose_pred, pred_reward = output 
            target_poses = poses[:, 1:, :]
            target_reward = rewards[:, 1:].unsqueeze(-1)
            
            target_pose_norm = self.model.encode_pose(target_poses)
            
            return self.model.compute_loss(
                pred_pose=next_normalized_pose_pred, 
                pred_reward=pred_reward, 
                target_pose=target_pose_norm, 
                target_reward=target_reward
            )


class LIBERODataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform

        # crawl the data_dir and build the index map for h5py files
        self.index_map = []
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.endswith('.hdf5') or file.endswith('.h5'):
                    file_path = os.path.join(root, file)
                    with h5py.File(file_path, 'r') as f:
                        for demo_key in f['data'].keys():
                            self.index_map.append((file_path, demo_key))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        # Load your data here
        # data_path = os.path.join(self.data_dir, self.data_files[idx])
        file_path, demo_key = self.index_map[idx]
        # data_list = []
        with h5py.File(file_path, 'r') as f:
            # for demo in f['data'].keys():
            demo = f['data'][demo_key]
            image = torch.from_numpy(f['data'][demo_key]['obs']['agentview_rgb'][()])
            action = torch.from_numpy(f['data'][demo_key]['actions'][()])
            dones = torch.from_numpy(f['data'][demo_key]['dones'][()])
            rewards = torch.from_numpy(f['data'][demo_key]['rewards'][()])
            # poses = torch.from_numpy(f['data'][demo_key]['robot_states'][()])
            poses = torch.from_numpy(np.concatenate( (f['data'][demo_key]['obs']["ee_pos"], 
                                        f['data'][demo_key]['obs']["ee_ori"][:,:3],
                                        (f['data'][demo_key]['obs']["gripper_states"][:,:1])), axis=-1))
            # Note: Images are returned in channel-last format (T, H, W, C)
            # Conversion to channel-first (T, C, H, W) happens in the training loop
        return image, action, rewards, dones, poses  # Return the image and label if needed


class CircularBufferDataset(torch.utils.data.Dataset):
    """Circular buffer dataset that holds up to max_trajectories.
    When full, oldest trajectories are overwritten.
    """
    def __init__(self, cfg=None, data_dir=None):
        self.trajectories = []
        self.write_idx = 0
        self._cfg=cfg

        if data_dir is None:
            data_dir = getattr(cfg, 'data_dir', None)
            if data_dir is None and cfg is not None:
                data_dir = getattr(getattr(cfg, 'dataset', None), 'data_dir', None)
            if data_dir is None:
                data_dir = '/network/projects/real-g-grp/libero/targets_clean/'

        if cfg.dataset.load_dataset:
            dataset = LIBERODatasetLeRobot(
                repo_id=cfg.dataset.to_name,
                transform=transforms.ToTensor(),
                cfg=cfg
            )
        else:
            data_dir = getattr(cfg.dataset, 'data_dir', '/network/projects/real-g-grp/libero/targets_clean/')
            dataset = LIBERODataset(data_dir, transform=transforms.ToTensor())
        num_to_load = min(len(dataset), self._cfg.dataset.buffer_size)
        if num_to_load == 0:
            return

        indices = np.random.choice(len(dataset), size=num_to_load, replace=False)
        for idx in range(num_to_load):
            images, actions, rewards, dones, poses = dataset[idx]

            # dones = np.zeros_like(rewards)
            # dones[-1] = 1

            self.add_trajectory(
                np.array(images),
                np.array(actions),
                np.array(rewards),
                np.array(dones),
                np.array(poses)
            )
        
    def add_trajectory(self, images, actions, rewards, dones, poses):
        """Add a trajectory to the buffer. Overwrites oldest if full."""
        trajectory = {
            'images': torch.from_numpy(images),
            'actions': torch.from_numpy(actions),
            'rewards': torch.from_numpy(rewards),
            'dones': torch.from_numpy(dones),
            'poses': torch.from_numpy(poses)
        }
        
        if len(self.trajectories) < self._cfg.dataset.buffer_size:
            self.trajectories.append(trajectory)
        else:
            # Overwrite oldest trajectory
            self.trajectories[self.write_idx] = trajectory
            self.write_idx = (self.write_idx + 1) % self._cfg.dataset.buffer_size
    
    def __len__(self):
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        return traj['images'], traj['actions'], traj['rewards'], traj['dones'], traj['poses']

from datasets import load_dataset
import datasets
class LIBERODatasetLeRobot(torch.utils.data.Dataset):


    """A dataset class for loading LIBERO data from the LeRobot repository."""

    def __init__(self, repo_id, transform=None, cfg=None):
        # super().__init__(repo_id, transform)
        self.repo_id = repo_id
        self.transform = transform
        self._dataset = datasets.load_dataset(repo_id, split='train[:{}]'.format(cfg.dataset.buffer_size), keep_in_memory=True)


    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        # Load trajectory data from LeRobot dataset
        sample = self._dataset[idx]
        
        # Extract trajectory components
        images = torch.from_numpy(np.array(sample['img'])).float()
        actions = torch.from_numpy(np.array(sample['action'])).float()
        rewards = torch.from_numpy(np.array(sample['rewards'])).float() if 'rewards' in sample else torch.zeros(len(actions))
        dones = torch.from_numpy(np.array(sample['terminated'])).float() if 'terminated' in sample else torch.zeros(len(actions))
        poses = torch.from_numpy(np.array(sample['poses'])).float() if 'poses' in sample else torch.zeros(len(actions), 7)
        
        # Note: Images are returned in channel-last format (T, H, W, C)
        # Conversion to channel-first (T, C, H, W) happens in the training loop
        
        return images, actions, rewards, dones, poses


def visualize_reconstructions(model, dataset, device, cfg, num_samples=4, log_dir="./") -> None:
    import matplotlib.pyplot as plt
    import imageio, os

    model.eval()
    batch_images, batch_actions, batch_rewards, batch_dones, batch_poses = [], [], [], [], []
    extract_fixed_length_sequences(dataset, list(range(num_samples)),
                                   batch_images, batch_actions, batch_rewards,
                                   batch_dones, batch_poses, seq_len=8)

    images  = torch.stack(batch_images).to(device).float()
    actions = torch.stack(batch_actions).to(device).float()

    with torch.no_grad():
        output = model(images, prev_actions=actions)

    recons = output['reconstructions']
    orig   = (images * 0.5 + 0.5).clamp(0, 1)
    recon  = (recons * 0.5 + 0.5).clamp(0, 1)

    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    for i in range(num_samples):
        axes[0, i].imshow(orig [i, 0].cpu().permute(1, 2, 0).numpy())
        axes[0, i].set_title(f"Original {i}")
        axes[0, i].axis('off')
        axes[1, i].imshow(recon[i, 0].cpu().permute(1, 2, 0).numpy())
        axes[1, i].set_title(f"Reconstructed {i}")
        axes[1, i].axis('off')

    plt.suptitle("DreamerV3: Original vs Reconstruction")
    plt.tight_layout()
    path = os.path.join(log_dir, "reconstructions.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved to {path}")

    # side-by-side video over time for sample 0
    frames = []
    for t in range(images.shape[1]):
        orig_f  = (orig [0, t].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        recon_f = (recon[0, t].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        frames.append(np.concatenate([orig_f, recon_f], axis=1))
    video_path = os.path.join(log_dir, "reconstruction_rollout.mp4")
    imageio.mimsave(video_path, frames, fps=4)
    print(f"Saved video to {video_path}")


@hydra.main(config_path="./conf", config_name="64pix-pose")
def my_main(cfg: DictConfig):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wandb = None
    if not cfg.testing:
        import wandb
        # start a new wandb run to track this script
        wandb.init(
            project=cfg.experiment.project,
            config= OmegaConf.to_container(cfg),
            name=cfg.experiment.name,
        )
        wandb.run.log_code(".")

    # Get model type from config or default to 'dreamer'
    model_type = getattr(cfg, 'model_type', 'dreamer')
    print(f"[info] Using {model_type} as world model")

    # Initialize the model using factory
    img_shape = [3, 64, 64]
    model = create_model(model_type, img_shape, action_dim=7, device=device, cfg=cfg)
    
    # Wrap model for unified training interface
    model_wrapper = ModelTrainingWrapper(model, model_type, device)
    
    # Initialize planner (works with both model types through the model interface)
    planner, policy_loaded = init_planer(cfg, device, model)

    # Initialize circular buffer dataset
    dataset = init_dataset(cfg)
    log_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    
    # check if need to visualize 
    if getattr(cfg, 'visualize_recons', False):
        load_path = getattr(cfg, 'load_world_model', None)
        if load_path and os.path.exists(load_path):
            model.load_state_dict(torch.load(load_path, map_location=device))
            print(f"[info] Loaded world model from {load_path}")
        visualize_reconstructions(model, dataset, device, cfg, log_dir=log_dir)
        return

    # Define optimizer and loss function
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Add linear learning rate scheduler that decays to 0 over training
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, 
        start_factor=1.0,  # Start at full learning rate
        end_factor=0.01,    # End at 0 learning rate
        total_iters=cfg.max_iters     # Decay over num_epochs
    )

    # Training loop
    batch_size = 32
    cfg.policy.sequence_length = 16
    best_avg_reward = -float('inf')
    for epoch in range(cfg.max_iters):
        print(f"[info] Starting epoch {epoch}..")
        
        # init epoch
        num_idx = np.arange(len(dataset))
        np.random.shuffle(num_idx)
        loss = 0.0
        batch_counter = 0
        pose_loss_sum = 0.0    
        reward_loss_sum = 0.0
        recon_loss_sum = 0.0
        policy_loss_sum = 0.0  
        policy_loss = 0.0
        continue_loss_sum = 0.0
        
        # Process data in batches
        for batch_start in range(0, len(num_idx), batch_size):
            batch_end = min(batch_start + batch_size, len(num_idx))
            batch_indices = num_idx[batch_start:batch_end]
            
            # Collect sequences for the batch
            # [TODO]
            
            # ====== train world model ======
            # init 
            batch_images, batch_actions, batch_rewards = [], [], []
            batch_dones, batch_poses = [], []
            seq_len = cfg.policy.sequence_length
            
            # data loading, extract fixed length sequences for each trajectories
            extract_fixed_length_sequences(dataset, batch_indices, batch_images, batch_actions, batch_rewards, batch_dones, batch_poses, seq_len)
            images = torch.stack(batch_images).to(device).float()
            raw_actions = torch.stack(batch_actions).to(device).float()
            rewards = torch.stack(batch_rewards).to(device).float()
            dones = torch.stack(batch_dones).to(device).float()
            raw_poses = torch.stack(batch_poses).to(device).float()
            
            # compute loss and update world model
            optimizer.zero_grad()
            output = model_wrapper.forward_pass(images, raw_poses, raw_actions)
            loss_dict = model_wrapper.compute_loss(
                output, images, rewards, dones, raw_poses, raw_actions
            )
            batch_loss = loss_dict["total_loss"]
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model_wrapper.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # ====== train policy ======
            # update policy if PolicyGuided Planner
            if cfg.use_policy and not policy_loaded:
                # get flat_states
                if cfg.model_type == 'dreamer':
                    # compute RSSM features from the batch instead of raw poses
                    with torch.no_grad():
                        B, T, C, H, W = images.shape
                        embeds = model.encoder(images.view(B * T, C, H, W)).view(B, T, -1)
                        state = model.get_initial_state(B, device)
                        features_list = []
                        for t in range(T - 1):  # T-1 to match actions[:, :-1]
                            state, _, _ = model.rssm_step(state, raw_actions[:, t], embeds[:, t])
                            feat = torch.cat([state['h'], state['z']], dim=-1)  # (B, 1536)
                            features_list.append(feat)
                        # (B, T-1, 1536) -> (B*(T-1), 1536)
                        flat_states = torch.stack(features_list, dim=1).reshape(-1, model.deter_dim + model.stoch_dim * model.discrete_dim)
                else:
                    # SimpleWorldModel: use raw poses as before
                    flat_states = raw_poses[:, :-1].reshape(-1, raw_poses.shape[-1]).float()                
                
                # update
                flat_actions = raw_actions[:, :-1].reshape(-1, raw_actions.shape[-1]).float()
                policy_loss  = planner.update(flat_states, flat_actions)
                policy_loss_sum += policy_loss
            
            # accumulate the losses
            loss += batch_loss.item()
            if "pose_loss" in loss_dict:
                pose_loss_sum += loss_dict["pose_loss"].item()
            if "reward_loss" in loss_dict:
                reward_loss_sum += loss_dict["reward_loss"].item()
            if "recon_loss" in loss_dict:
                recon_loss_sum += loss_dict["recon_loss"].item()
            if "continue_loss" in loss_dict:
                continue_loss_sum += loss_dict["continue_loss"].item()
            
            # finish the process_batch loop
            batch_counter += 1
            if cfg.use_policy and not policy_loaded:
                print(f'Epoch [{epoch+1}/{cfg.max_iters }], Batch [{batch_counter}/{(len(dataset) + batch_size - 1) // batch_size}], Loss: {batch_loss.item():.4f}, policy_loss: {policy_loss:.4f}')
            else: 
                print(f'Epoch [{epoch+1}/{cfg.max_iters }], Batch [{batch_counter}/{(len(dataset) + batch_size - 1) // batch_size}], Loss: {batch_loss.item():.4f}')


        # wandb logs
        if wandb is not None:
            log_metrics = {
                "epoch": epoch + 1,
                "train/total_loss": loss / batch_counter,
                "train/learning_rate": scheduler.get_last_lr()[0]
            }
            
            # if policy was actually trained
            if hasattr(planner, 'update'):  
                log_metrics["train/policy_loss"] = policy_loss_sum / batch_counter
            
            # If using SimpleWorldModel, add the decomposed losses
            if "pose_loss" in loss_dict:
                log_metrics["train/pose_loss"] = pose_loss_sum / batch_counter
            if "reward_loss" in loss_dict:
                log_metrics["train/reward_loss"] = reward_loss_sum / batch_counter   
            if "recon_loss" in loss_dict:
                log_metrics["train/recon_loss"] = recon_loss_sum / batch_counter                
            if "continue_loss" in loss_dict:
                log_metrics["train/continue_loss"] = continue_loss_sum / batch_counter
            wandb.log(log_metrics)
            
        # ==== Eval ======
        if epoch % cfg.eval_vid_iters == 0:
            # save model
            torch.save(model.state_dict(), f'model_epoch_{epoch+1}_batch_{batch_counter}.pth', pickle_module=dill)
            
            # eval libero 
            print(" ===== Starting evaluation on LIBERO tasks... ====")
            data = eval_libero(planner, device, cfg, iter_=epoch, log_dir="./", 
                               wandb=wandb)
            
            # save best policy
            current_avg_reward = data.get('rewards', 0.0)
            if current_avg_reward > best_avg_reward and cfg.use_policy:
                
                # save to wandb
                print(f"New Best Avg Reward: {current_avg_reward:.4f}! Saving best policy weights...")
                best_avg_reward = current_avg_reward
                if wandb is not None:
                    wandb.run.summary["best_avg_reward"] = best_avg_reward

                # Save the Policy specifically
                if not policy_loaded:
                    torch.save(planner.policy.state_dict(), 'policy_best.pth', pickle_module=dill)
                torch.save(model.state_dict(), 'world_model_best.pth', pickle_module=dill)
            
            # Add new random trajectories to the buffer
            if cfg.use_random_data:
                for traj in data['traj']:
                    dones = np.zeros_like(traj['rewards'])
                    dones[-1] = 1
                    ## observations need to be changed to channel first
                    observations = np.array(traj['observations'])  # (T, 1, H, W, C) -> (T, H, W, C)
                    observations = np.transpose(observations, (0, 3, 1, 2))  # (T, H, W, C) -> (T, C, H, W)
                    dataset.add_trajectory(observations, np.array(traj['actions']),
                                           np.array(traj['rewards']), np.array(dones), np.array(traj['poses']))
                print(f"[info] Added new random trajectories to buffer. Current buffer size: {len(dataset)}")
        
        if cfg.use_policy and not policy_loaded:
            torch.save(planner.policy.state_dict(), 'policy_final.pth', pickle_module=dill)
            print("[info] Policy saved to policy_final.pth")
        
        # Step the learning rate scheduler after each epoch
        scheduler.step()
        print(f'Learning rate after epoch {epoch+1}: {scheduler.get_last_lr()[0]:.6f}')

def extract_fixed_length_sequences(dataset, batch_indices, batch_images, batch_actions, batch_rewards, batch_dones, batch_poses, seq_len):
    for idx in batch_indices:
        imgs, acts, rwds, dns, ps = dataset[idx]
        traj_len = len(acts)
        actual_seq_len = min(seq_len, traj_len)
        if traj_len > actual_seq_len:
            start_idx = np.random.randint(0, traj_len - actual_seq_len + 1)
        else:
            start_idx = 0
        end_idx = start_idx + actual_seq_len
        sliced_imgs = imgs[start_idx:end_idx]
                
                # Convert images to channel-first (T, C, H, W) and normalize if they are uint8
        if sliced_imgs.ndim == 4 and sliced_imgs.shape[-1] in [1, 3]:
            sliced_imgs = sliced_imgs.permute(0, 3, 1, 2).float()
            if sliced_imgs.max() > 1.0:
                sliced_imgs /= 255.0
                
        batch_images.append(sliced_imgs)
        batch_actions.append(acts[start_idx:end_idx])
        batch_rewards.append(rwds[start_idx:end_idx])
        batch_dones.append(dns[start_idx:end_idx])
        batch_poses.append(ps[start_idx:end_idx])

def init_dataset(cfg):
    if cfg.use_random_data:
        print("[info] Using CircularBufferDataset with random data collection")
        dataset = CircularBufferDataset(cfg=cfg)
        print(f"[info] Initialized buffer with {len(dataset)} trajectories")
    else:
        # Use Hugging Face dataset by default for portability; fall back to local HDF5 if requested.
        if cfg.dataset.load_dataset:
            dataset = LIBERODatasetLeRobot(
                repo_id=cfg.dataset.to_name,
                transform=transforms.ToTensor(),
                cfg=cfg
            )
        else:
            data_dir = getattr(cfg.dataset, 'data_dir', '/network/projects/real-g-grp/libero/targets_clean/')
            dataset = LIBERODataset(data_dir, transform=transforms.ToTensor())

    print(f"[info] Finished init dataset..")
    return dataset

def init_planer(cfg, device, model):
    policy_loaded = False
    if cfg.use_policy:   # train policy
        print("[info] Using policy-based CEM planner")
        import torch.nn as nn
        # input dim depends on model type
        if cfg.model_type == 'dreamer':
            # h (deter_dim=512) + z (stoch_dim*discrete_dim=32*32=1024)
            policy_input_dim = 512 + 32 * 32   # = 1536
        else:
            policy_input_dim = 7  # pose dim for SimpleWorldModel
            
        # Stochastic policy that outputs both mean and log_std for Gaussian distribution
        policy = nn.Sequential(
            nn.Linear(policy_input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 14)  # Output 14: 7 for mean, 7 for log_std
        )
        policy.to(device)
        
        # load from path 
        load_path = getattr(cfg, 'load_policy', None)
        if load_path and os.path.exists(load_path):
            print(f"[info] Loading policy weights from: {load_path}")
            policy.load_state_dict(torch.load(load_path, map_location=device, pickle_module=dill))
            policy_loaded = True
        elif load_path:
            print(f"[warning] Policy path {load_path} not found. Initializing new policy with random weights..")
        
        planner = PolicyPlanner(
            model, 
            policy_model=policy,
            action_dim=7,
            cfg=cfg,
            horizon=cfg.planner.horizon
        )
    else:
        print("[info] Using Random CEM planner")
        planner = CEMPlanner(
            model, 
            action_dim=7,
            cfg=cfg
        )
    print(f"[info] Finished init Planner..")
    return planner, policy_loaded


if __name__ == '__main__':
    my_main()