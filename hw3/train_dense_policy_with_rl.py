"""
HW3 Part 1: Train a dense MLP policy with PPO on privileged state.

Usage:
    python hw3/train_dense_rl.py \
        experiment.name=hw3_dense_ppo_seed0 \
        r_seed=0 \
        sim.task_set=libero_spatial \
        sim.eval_tasks=[9] \
        training.total_env_steps=200000 \
        training.rollout_length=128 \
        training.ppo_epochs=10 \
        training.minibatch_size=256
"""

import sys
import os


from hw3.policy import DensePolicy
from hw3.ppo import DenseValueFunction, RolloutBuffer, ppo_update
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal
import hydra
from omegaconf import DictConfig, OmegaConf
import wandb

from hw3.environment.libero_env_fast import FastLIBEROEnv


@hydra.main(config_path="conf", config_name="dense_ppo", version_base=None)
def main(cfg: DictConfig):
    """
    Training function
    """
    # --- init ---
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.r_seed)
    np.random.seed(cfg.r_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Logging ---
    wandb.init(
        project=cfg.experiment.project,
        name=cfg.experiment.name,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    # --- Environment ---
    task_id = int(cfg.sim.eval_tasks[0])
    env = FastLIBEROEnv(
        task_id=task_id,
        max_episode_steps=cfg.sim.episode_length,
        cfg=cfg,
        render_mode='rgb_array',
    )

    # --- Models ---
    obs_dim = cfg.policy.obs_dim
    action_dim = cfg.policy.action_dim
    policy = DensePolicy(obs_dim, action_dim, cfg.policy.hidden_dim, cfg.policy.n_layers).to(device)
    value_fn = DenseValueFunction(obs_dim, cfg.policy.hidden_dim, cfg.policy.n_layers).to(device)

    # --- optimization ---
    optimizer = torch.optim.Adam(
        list(policy.parameters()) + list(value_fn.parameters()),
        lr=cfg.training.learning_rate,
    )

    # --- Rollout state ---
    obs, _ = env.reset()
    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
    episode_return = 0.0
    episode_steps = 0
    total_steps = 0
    episode_returns = []
    episode_successes = []
    buffer = RolloutBuffer(cfg.training.rollout_length, obs_dim, action_dim, device)

    # --- Main loop ---
    while total_steps < cfg.training.total_env_steps:
        buffer.reset()

        # Collect one rollout
        with torch.no_grad():
            for _ in range(cfg.training.rollout_length):
                # get action
                action, log_prob, _ = policy.get_action(obs_tensor.unsqueeze(0))
                value = value_fn(obs_tensor.unsqueeze(0))
                action_np = action.squeeze().cpu().numpy()

                # execute action
                next_obs, reward, done, truncated, info = env.step(action_np)
                episode_return += reward
                episode_steps += 1
                total_steps += 1

                # add to buffer
                buffer.add(
                    obs_tensor,
                    action.squeeze(0),
                    log_prob.squeeze(0),
                    torch.tensor(reward, device=device),
                    value.squeeze(0),
                    torch.tensor(float(done or truncated), device=device),
                )

                # check if episode is done
                if done or truncated:
                    episode_returns.append(episode_return)
                    episode_successes.append(float(info.get("success_placed", 0.0)))
                    episode_return = 0.0
                    episode_steps = 0
                    obs, _ = env.reset()
                else:
                    obs = next_obs
                
                # finish
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
                if buffer.full():
                    break

            # Bootstrap last value
            last_value = value_fn(obs_tensor.unsqueeze(0)).squeeze(0)

        returns, advantages = buffer.compute_returns_and_advantages(
            last_value, cfg.training.gamma, cfg.training.gae_lambda
        )

        # PPO update
        update_info = ppo_update(policy, value_fn, optimizer, buffer, returns, advantages, cfg)

        # Logging
        log_afer_env_step(cfg, total_steps, episode_returns, episode_successes, update_info)
        
        # eval and save to wandb
        eval_policy(cfg, device, policy, total_steps)
            

        # Checkpoint
        save_checkpoint(cfg, policy, value_fn, optimizer, total_steps)

    # Final save
    torch.save({"policy": policy.state_dict(), "cfg": OmegaConf.to_container(cfg)},
               "dense_ppo_final.pth")
    env.close()
    wandb.finish()

def eval_policy(cfg, device, policy, total_steps) -> None:
    """ this function compute metrics and render video for evalutation

    """
    if total_steps % cfg.eval_interval < cfg.training.rollout_length:
        print(f"--- Starting Evaluation at step {total_steps} ---")
        policy.eval()
        eval_returns = []
        eval_successes = []
            
        # define env
        eval_env = FastLIBEROEnv(
                benchmark_name=cfg.sim.task_set,
                task_id=cfg.sim.eval_tasks[0], 
                max_episode_steps=cfg.sim.episode_length,
                render_mode='rgb_array'
            )
            
        for ep_idx in range(cfg.sim.eval_episodes):
            obs, _ = eval_env.reset()
            done = False
            truncated = False
            ep_return = 0.0
            frames = []
            
            # rollout
            while not (done or truncated):
                with torch.no_grad():
                    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action, _, _ = policy.get_action(obs_tensor, deterministic=True)
                        
                action_np = action.squeeze(0).cpu().numpy()
                obs, reward, done, truncated, info = eval_env.step(action_np)
                ep_return += reward
                    
                # add first epidose only
                if ep_idx == 0:
                    frame = eval_env.render(width=256, height=256)
                    if frame is not None:
                        frame_transposed = np.transpose(frame, (2, 0, 1))
                        frames.append(frame_transposed)
            
            # append metrics
            eval_returns.append(ep_return)
            eval_successes.append(info.get("is_success", 0.0))
                
            # save video
            if ep_idx == 0 and len(frames) > 0:
                video_array = np.array(frames) # Dimension finale : (Temps, Canaux, Hauteur, Largeur)
                wandb.log({
                        "eval/video": wandb.Video(video_array, fps=20, format="mp4")
                    }, step=total_steps)
            
        # close and save
        eval_env.close()
        mean_eval_return = np.mean(eval_returns)
        mean_eval_success = np.mean(eval_successes)
        wandb.log({
                "eval/episode_return": mean_eval_return,
                "eval/success_rate": mean_eval_success,
            }, step=total_steps)
        print(f"[{total_steps}] Eval Return: {mean_eval_return:.2f} | Eval Success: {mean_eval_success:.2f}")
        policy.train()

def save_checkpoint(cfg, policy, value_fn, optimizer, total_steps) -> None:
    # check if we just reach the save_interval
    if total_steps % cfg.save_interval < cfg.training.rollout_length:
        ckpt = {
                "policy": policy.state_dict(),
                "value_fn": value_fn.state_dict(),
                "optimizer": optimizer.state_dict(),
                "total_steps": total_steps,
                "cfg": OmegaConf.to_container(cfg),
            }
        torch.save(ckpt, f"dense_ppo_{total_steps}.pth")
    return None

def log_afer_env_step(cfg, total_steps, episode_returns, episode_successes, update_info) -> None:
    if total_steps % cfg.log_interval < cfg.training.rollout_length:
        log_dict = {
                "train/total_steps": total_steps,
                **{f"train/{k}": v for k, v in update_info.items()},
            }
        if episode_returns:
            log_dict["train/episode_return"] = np.mean(episode_returns[-10:])
            log_dict["train/success_rate"] = np.mean(episode_successes[-10:])
        wandb.log(log_dict, step=total_steps)
        print(f"[{total_steps}/{cfg.training.total_env_steps}] "
                  f"return={log_dict.get('train/episode_return', float('nan')):.3f} "
                  f"policy_loss={update_info['policy_loss']:.4f}")
    return None


if __name__ == "__main__":
    main()
