"""
HW3 Part 2: Fine-tune a transformer policy from HW1 with PPO or GRPO.

Usage (PPO):
    python hw3/train_transformer_rl.py \
        experiment.name=hw3_transformer_ppo_seed0 \
        r_seed=0 \
        init_checkpoint=/path/to/hw1/miniGRP.pth \
        rl.algorithm=ppo \
        sim.task_set=libero_spatial \
        sim.eval_tasks=[9]

Usage (GRPO with ground-truth resets):
    python hw3/train_transformer_rl.py \
        experiment.name=hw3_transformer_grpo_seed0 \
        r_seed=0 \
        init_checkpoint=/path/to/hw1/miniGRP.pth \
        rl.algorithm=grpo \
        sim.task_set=libero_spatial \
        sim.eval_tasks=[9]
"""

import sys
import os

from hw3.ppo import RolloutBuffer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../mini-grp'))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
import torch
import dill

from hw3.environment.libero_env_fast import FastLIBEROEnv
from hw3.ppo import ppo_update
from hw1.grp_model import GRP
import grp_model 


# ---------------------------------------------------------------------------
# Separate value network (used with transformer policy)
# ---------------------------------------------------------------------------

class ValueFunction(nn.Module):
    """
    Separate MLP value network V(s).
    Keep this separate from the transformer policy as required by hw3.md.
    """
    def __init__(self, obs_dim: int, hidden_dim: int = 256, n_layers: int = 2):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(n_layers - 1):
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
            in_dim = hidden_dim
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(obs)).squeeze(-1)


# ---------------------------------------------------------------------------
# Transformer policy wrapper
# ---------------------------------------------------------------------------

class TransformerPolicyWrapper:
    """
    Wraps the HW1 GRP transformer model to provide a gym-style action interface.

    The transformer policy expects a history of observations and actions;
    this wrapper maintains the required context window internally.
    """

    def __init__(self, checkpoint_path: str, device: torch.device, cfg: DictConfig):
        # TODO: Load the HW1 transformer checkpoint and reconstruct the model.
        self.cfg = cfg
        self.model = GRP(cfg)
        self.model = torch.load(checkpoint_path, pickle_module=dill)
        self.device = device
        self.goal_instruction = ""
        model_cfg = self.model._cfg
        self._action_dim = int(model_cfg.action_dim)
        self._img_h = int(model_cfg.image_shape[0])
        self._img_w = int(model_cfg.image_shape[1])
        self._channels = 3 * int(model_cfg.policy.obs_stacking)
        self._obs_stacking = int(model_cfg.policy.obs_stacking)
        self._fixed_std = 0.2
        
        # from transformers import T5Tokenizer, T5ForConditionalGeneration
        # self.tokenizer = T5Tokenizer.from_pretrained(cfg.dataset.t5_version)
        # self.text_model = T5ForConditionalGeneration.from_pretrained(cfg.dataset.t5_version)
        # self.text_model.to(device=device)
        
        if bool(getattr(self.model._cfg.dataset, "encode_with_t5", False)):
            from transformers import T5Tokenizer, T5ForConditionalGeneration
            self.tokenizer = T5Tokenizer.from_pretrained(self.model._cfg.dataset.t5_version)
            self.text_model = T5ForConditionalGeneration.from_pretrained(self.model._cfg.dataset.t5_version).to(device)
            self.text_model.eval()
        with torch.no_grad():
            self._cached_txt_goal = self.model.encode_text_goal(
                "",
                tokenizer=self.tokenizer,
                text_model=self.text_model,
            ).to(device)
        self.reset_context()

    def reset_context(self):
        self._context = []

    def set_language_instruction(self, set_language_instruction: str):
        self.goal_instruction = set_language_instruction
        
    def _init_obs_img_and_goal_img(self, obs: torch.Tensor):
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        obs = obs.to(self.device, dtype=torch.float32)

        batch_size, obs_dim = obs.shape
        flat_dim = self._img_h * self._img_w * self._channels
        packed = torch.zeros((batch_size, flat_dim), dtype=torch.float32, device=self.device)
        copy_n = min(obs_dim, flat_dim)
        packed[:, :copy_n] = torch.tanh(obs[:, :copy_n])

        obs_img = packed.view(batch_size, self._img_h, self._img_w, self._channels)
        goal_img = obs_img[:, :, :, :3]
        return obs_img, goal_img
    
    def _get_txt_goal(self, batch_size: int) -> torch.Tensor:
        txt_goal = self._cached_txt_goal
        if txt_goal.shape[0] == batch_size:
            return txt_goal
        if txt_goal.shape[0] == 1:
            return txt_goal.expand(batch_size, *txt_goal.shape[1:])
        return txt_goal[:1].expand(batch_size, *txt_goal.shape[1:])
    
    def forward(self, obs: torch.tensor):
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)

        obs_img, goal_img = self._init_obs_img_and_goal_img(obs)
        txt_goal = self._get_txt_goal(obs.shape[0])
        logits, _ = self.model.forward(obs_img, txt_goal, goal_img)

        mean = logits.view(obs.shape[0], -1)[:, :self._action_dim]
        std = torch.full_like(mean, self._fixed_std)
        return Normal(mean, std)    
    
    def __call__(self, obs: torch.tensor):
        """Allows the object to be called like a function: policy(obs)"""
        return self.forward(obs)
    
    def get_action(self, obs: np.ndarray, deterministic: bool = False):
        """
        Query the transformer for an action given the current observation.

        Args:
            obs: (obs_dim,) numpy array
            deterministic: if True return mean, else sample
        Returns:
            action: (action_dim,) numpy array
            log_prob: scalar tensor
            entropy: scalar tensor
        """
        # TODO: Run a forward pass through the transformer and return (action, log_prob, entropy).
        obs_vec = np.asarray(obs, dtype=np.float32).reshape(-1)
        obs_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        # preprocess inputs and forward
        dist = self.forward(obs_t)
        
        # post-process
        action_t = dist.mean if deterministic else dist.rsample()
        action_np = action_t.squeeze(0).clamp(-1.0, 1.0).detach().cpu().numpy()
        log_prob = dist.log_prob(action_t).sum(-1).squeeze(0)
        entropy = dist.entropy().sum(-1).squeeze(0)

        self._context.append((obs_vec.copy(), action_np.copy()))
        if len(self._context) > self._obs_stacking:
            self._context = self._context[-self._obs_stacking:]

        return action_np, log_prob, entropy

    def parameters(self):
        return self.model.parameters()

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()


# ---------------------------------------------------------------------------
# GRPO helpers
# ---------------------------------------------------------------------------

def collect_grpo_group(env: FastLIBEROEnv,
                       policy: TransformerPolicyWrapper,
                       init_state,
                       group_size: int,
                       max_steps: int,
                       device: torch.device):
    """
    Reset to the same initial state and collect `group_size` trajectories.

    Returns a list of trajectory dicts, each containing:
        obs, actions, log_probs, rewards, dones, total_return
    """
    # TODO: Collect group_size trajectories all starting from init_state.
    trajectories = []
    
    for _ in range(group_size):
        # reset to init state
        obs = env.set_sim_state(init_state)
        policy.reset_context()
        traj = {"obs": [], "actions": [], "log_probs": [], "rewards": []}
        episode_return = 0.0
        
        for _ in range(max_steps):
            policy.set_language_instruction(env.env.language_instruction)
            
            # Get action and old log prob
            action_np, log_prob, _ = policy.get_action(obs)
            if not use_world_model:
                next_obs, reward, done, truncated, info = env.step(action_np)
            else:
                from hw2.simple_world_model import SimpleWorldModel
                model = SimpleWorldModel(action_dim=action_dim, pose_dim=7, hidden_dim=256, cfg=cfg).to(device)
            
            traj["obs"].append(obs)
            traj["actions"].append(action_np)
            traj["log_probs"].append(log_prob.item() if torch.is_tensor(log_prob) else log_prob)
            traj["rewards"].append(reward)
            
            episode_return += reward
            obs = next_obs
            
            if done or truncated:
                break
                
        traj["total_return"] = episode_return
        trajectories.append(traj)
        
    return trajectories


def grpo_update(policy: TransformerPolicyWrapper,
                value_fn: ValueFunction,
                policy_optimizer: torch.optim.Optimizer,
                trajectories_per_group: list,
                cfg: DictConfig,
                device: torch.device):
    """
    GRPO update: compute group-relative advantages and update policy.

    Args:
        trajectories_per_group: list of lists; each inner list is a group of
            trajectory dicts collected from the same initial state.
    Returns:
        dict with "policy_loss", "mean_return"
    """
    # TODO: Compute group-relative advantages and apply a clipped surrogate loss.
    policy.train()
    total_loss = 0.0
    epsilon = cfg.training.get("clip_eps", 0.2)
    
    for group in trajectories_per_group:
        returns = torch.tensor([traj["total_return"] for traj in group], dtype=torch.float32, device=device)
        mean_return = returns.mean()
        std_return = returns.std() + 1e-8
        
        advantage = (returns - mean_return) / std_return
        
        for i, traj in enumerate(group):
            adv = advantage[i]
            obs_tensor = torch.tensor(np.array(traj["obs"]), dtype=torch.float32, device=device)
            actions_tensor = torch.tensor(np.array(traj["actions"]), dtype=torch.float32, device=device)
            old_log_probs = torch.tensor(traj["log_probs"], dtype=torch.float32, device=device)
            
            dist = policy.forward(obs_tensor)
            new_log_probs = dist.log_prob(actions_tensor).sum(-1)
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # Clipped surrogate objective
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * adv
            loss = -torch.min(surr1, surr2).mean()
            
            # Optimize
            policy_optimizer.zero_grad()
            loss.backward()
            policy_optimizer.step()
            total_loss += loss.item()
              
    mean_loss = total_loss / sum(len(g) for g in trajectories_per_group) if trajectories_per_group else 0.0
    mean_return_all = np.mean([t["total_return"] for g in trajectories_per_group for t in g]) if trajectories_per_group else 0.0    
        
    return {"policy_loss": mean_loss, "mean_return": mean_return_all}


# ---------------------------------------------------------------------------
# GRPO with world model (Part 2d)
# ---------------------------------------------------------------------------

def run_grpo_world_model_loop(cfg, device, policy, policy_optimizer, env, world_model):
    """
    This function runs the loop to make policy updates based on GRPO. This specific function
    uses the GRPO with a world model to collect trajectories.  
    """
    total_steps = 0
    update_count = 0
    group_size = cfg.grpo.group_size
    num_groups = cfg.grpo.num_groups
    horizon = cfg.grpo.imagination_horizon
    
    # run training loop to make policy updates
    while total_steps < cfg.training.total_env_steps:
        # collet trajectories
        print("Running step: ", total_steps)
        trajectories_per_group = []
        for _ in range(num_groups):
            # starting point
            obs, _ = env.reset()
            
            # Generate IMAGINED trajectories from that state
            group_trajs = grpo_worldmodel_update(policy, world_model, obs, group_size, horizon, cfg, device)
            trajectories_per_group.append(group_trajs)
            total_steps += (group_size * horizon)
            
        # apply the gradients
        update_info = grpo_update(policy, None, policy_optimizer, trajectories_per_group, cfg, device)
        update_count += 1
        wandb.log({
            "train/total_steps": total_steps,
            "train/imagined_return": update_info["mean_return"],
            "train/policy_loss": update_info["policy_loss"]
        })
        print("     imagined_return: ", update_info["mean_return"])
        print("     policy_loss: ", update_info["policy_loss"])


def grpo_worldmodel_update(policy: TransformerPolicyWrapper,
                            world_model,
                            current_obs: np.ndarray,
                            group_size: int,
                            horizon: int,
                            cfg: DictConfig,
                            device: torch.device):
    """
    GRPO using the HW2 world model to generate imagined trajectories.
    
    Steps: 
    1) Roll out imagined trajectories
    2) compute group-relative advantages and return the data for policy update

    Args:
        world_model: trained HW2 world model (SimpleWorldModel or DreamerV3)
        current_obs: (obs_dim,) current real observation used as rollout start
        group_size: number of imagined trajectories per state
        horizon: number of imagination steps
    Returns:
        dict with "policy_loss", "mean_imagined_return"
    """
    # TODO: Roll out imagined trajectories using the world model and apply GRPO.
    
    trajectories = []
    world_model.eval()
    
    for _ in range(group_size):
        # reset to init state
        obs = current_obs.copy()
        policy.reset_context()
        traj = {"obs": [], "actions": [], "log_probs": [], "rewards": []}
        episode_return = 0.0
        
        for _ in range(horizon):          
            # Get action and old log prob
            action_np, log_prob, _ = policy.get_action(obs)
            
            # Predict the next pose and reward using the World Model             
            raw_pose_t = torch.tensor(obs[:7], dtype=torch.float32, device=device).unsqueeze(0)
            action_t = torch.tensor(action_np, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                next_raw_pose_t, reward_t = world_model.predict_next_pose(raw_pose_t, action_t)
            next_raw_pose = next_raw_pose_t.squeeze(0).cpu().numpy()
            reward = reward_t.item()
            
            # Reconstruct the full 13D observation for the next step
            delta_pos = next_raw_pose[:3] - obs[:3]
            next_obs = np.zeros_like(obs)
            next_obs[:7] = next_raw_pose
            if len(obs) >= 13:
                next_obs[7:10] = obs[7:10] - delta_pos
                next_obs[10:13] = obs[10:13] - delta_pos
            
            # Store the imagined transition
            traj["obs"].append(obs)
            traj["actions"].append(action_np)
            traj["log_probs"].append(log_prob.item() if torch.is_tensor(log_prob) else log_prob)
            traj["rewards"].append(reward)
            
            episode_return += reward
            obs = next_obs

        traj["total_return"] = episode_return
        trajectories.append(traj)
        
    return trajectories


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

@hydra.main(config_path="conf", config_name="transformer_rl", version_base=None)
def main(cfg: DictConfig):
    # init seed and wandb
    device = init_seed_and_wandb(cfg)

    # init env
    task_id = int(cfg.sim.eval_tasks[0])
    env = FastLIBEROEnv(task_id=task_id, max_episode_steps=cfg.sim.episode_length, cfg=cfg, output_image_obs=False)
    obs_dim = env.obs_dim
    action_dim = env._action_dim

    # Load transformer policy from HW1 checkpoint
    policy = TransformerPolicyWrapper(cfg.init_checkpoint, device, cfg)

    # Separate value function (required by hw3.md)
    value_fn = ValueFunction(obs_dim, cfg.value.hidden_dim, cfg.value.n_layers).to(device)

    # define optimizers
    policy_optimizer, value_optimizer = get_optimizers(cfg, policy, value_fn)

    # run ppo or grpo
    algorithm = cfg.rl.algorithm.lower()
    if algorithm == "ppo":
        # ------------------------------------------------------------------
        # PPO loop (reuses the buffer + update from Part 1)
        # ------------------------------------------------------------------
        run_ppo_loop(cfg, device, env, obs_dim, action_dim, policy, value_fn)

    elif algorithm == "grpo":
        if not cfg.use_world_model:
            # ------------------------------------------------------------------
            # GRPO loop with ground-truth resets (Part 2c)
            # ------------------------------------------------------------------
            run_grpo_loop(cfg, device, policy, value_fn, policy_optimizer, env)
        else:
            # ------------------------------------------------------------------
            # GRPO loop with world model(Part 2d)
            # ------------------------------------------------------------------
            from hw2.simple_world_model import SimpleWorldModel
            world_model = SimpleWorldModel(action_dim=action_dim, pose_dim=7, hidden_dim=256, cfg=cfg).to(device)
            checkpoint = torch.load(cfg.world_model_path, map_location=device, pickle_module=dill)
            world_model.load_state_dict(checkpoint)
            world_model.eval()
            run_grpo_world_model_loop(cfg, device, policy, policy_optimizer, env, world_model)

    else:
        raise ValueError(f"Unknown rl.algorithm: {algorithm}. Choose 'ppo' or 'grpo'.")

    # Save final checkpoint
    torch.save({
        "policy": {k: v for k, v in policy.model.state_dict().items()},
        "value_fn": value_fn.state_dict(),
        "cfg": OmegaConf.to_container(cfg),
    }, "transformer_rl_final.pth")

    env.close()
    wandb.finish()

def get_optimizers(cfg, policy, value_fn):
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.training.learning_rate)
    value_optimizer = torch.optim.Adam(value_fn.parameters(), lr=cfg.value.learning_rate)
    return policy_optimizer, value_optimizer

def run_grpo_loop(cfg, device, policy, value_fn, policy_optimizer, env):
    total_steps = 0
    update_count = 0
    all_returns = []

    num_groups = cfg.training.get("num_groups", 1)
    group_size = cfg.training.get("group_size", 4)
    max_steps = cfg.sim.episode_length
    
    while total_steps < cfg.training.total_env_steps:
        # Collect groups: reset to different initial states
        # TODO: Reset env, capture init_state, call collect_grpo_group() num_groups times.
        trajectories_per_group = []

        # collect many groups trajectories
        for _ in range(num_groups):
            obs, info = env.reset()
            init_state = env.get_sim_state()

            group_trajs = collect_grpo_group(env, policy, init_state, group_size, max_steps, device)
            trajectories_per_group.append(group_trajs)
            total_steps += sum([len(t["rewards"]) for t in group_trajs])
            
        # update policy
        update_info = grpo_update(policy, value_fn, policy_optimizer,
                                      trajectories_per_group, cfg, device)
        update_count += 1
        all_returns.extend([t["total_return"] for g in trajectories_per_group for t in g])

        log = {
                "train/total_steps": total_steps,
                "train/update": update_count,
                **{f"train/{k}": v for k, v in update_info.items()},
                "train/episode_return": np.mean(all_returns[-50:]) if all_returns else 0.0,
            }
        wandb.log(log, step=total_steps)
        print(f"[GRPO {total_steps}] return={log['train/episode_return']:.3f} "
                  f"policy_loss={update_info['policy_loss']:.4f}")

def run_ppo_loop(cfg, device, env, obs_dim, action_dim, policy, value_fn):
    # init buffer and optimizer
    buffer = RolloutBuffer(cfg.training.rollout_length, obs_dim, action_dim, device)
    optimizer = torch.optim.Adam(
            list(policy.parameters()) + list(value_fn.parameters()),
            lr=cfg.training.learning_rate,
        )

    # init env variables
    obs, info_obs = env.reset()
    policy.reset_context()
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    total_steps = 0
    episode_returns, episode_successes = [], []
    ep_ret = 0.0

    # run ppo update steps
    while total_steps < cfg.training.total_env_steps:
        buffer.reset()
        
        # run a roll out
        with torch.no_grad():
            for _ in range(cfg.training.rollout_length):
                language_instruction = env.env.language_instruction
                policy.set_language_instruction(language_instruction)
                action_np, log_prob, _ = policy.get_action(obs)
                value = value_fn(obs_t.unsqueeze(0))
                next_obs, reward, done, truncated, info = env.step(action_np)
                ep_ret += reward
                total_steps += 1
                buffer.add(
                        obs_t,
                        torch.tensor(action_np, device=device),
                        log_prob if isinstance(log_prob, torch.Tensor) else torch.tensor(log_prob, device=device),
                        torch.tensor(reward, device=device),
                        value.squeeze(0),
                        torch.tensor(float(done or truncated), device=device),
                    )
                if done or truncated:
                    episode_returns.append(ep_ret)
                    episode_successes.append(float(info.get("success_placed", 0.0)))
                    ep_ret = 0.0
                    obs, _ = env.reset()
                    policy.reset_context()
                else:
                    obs = next_obs
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
                if buffer.full():
                    break
            last_value = value_fn(obs_t.unsqueeze(0)).squeeze(0)

        # compute advantages and update
        returns, advantages = buffer.compute_returns_and_advantages(
                last_value, cfg.training.gamma, cfg.training.gae_lambda
            )
        update_info = ppo_update(policy, value_fn, optimizer, buffer, returns, advantages, cfg)

        # save
        if total_steps % cfg.log_interval < cfg.training.rollout_length:
            log = {"train/total_steps": total_steps, **{f"train/{k}": v for k, v in update_info.items()}}
            if episode_returns:
                log["train/episode_return"] = np.mean(episode_returns[-10:])
                log["train/success_rate"] = np.mean(episode_successes[-10:])
            wandb.log(log, step=total_steps)
            print(f"[PPO {total_steps}] return={log.get('train/episode_return', float('nan')):.3f}")

def init_seed_and_wandb(cfg):
    """this function runs at the beginning of the main. 

    Args:
        cfg (_type_): hydrta config

    Returns:
        _type_: string
    """
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.r_seed)
    np.random.seed(cfg.r_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wandb.init(
        project=cfg.experiment.project,
        name=cfg.experiment.name,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    
    return device


if __name__ == "__main__":
    main()
