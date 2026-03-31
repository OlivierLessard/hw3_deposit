use these configs to run the code 

{
    "version": "0.2.0",
    "configurations": [
        
        {
            "name": "Python: Train Mini GRP",
            "type": "python",
            "request": "launch",
            "program": "/playground/hw1/mini_grp.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "experiment.name=q1_discrete",
                "policy.discrete_action=true",
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0" 
            }
        },
        {
            "name": "Part 1: Train SimpleWorldModel",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=simple",
                "planner.type=cem",  
                "use_policy=false",  // to use random CEM planner
                "planner.horizon=5",  // [5, 10, 15]
                "planner.num_samples=200", // [50, 100, 200]
                "planner.num_elites=10",
                "planner.num_iterations=3",
                "max_iters=50",  ///"training.num_epochs=50"
                "experiment.name=q1_simple_cem_num_samples_200"  // q1_simple_cem
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2"
            }
        },
        {
            "name": "Part 2: train SimpleWorldModel and policy",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=simple",
                "use_policy=true",  // to use policy guided CEM planner
                "planner.type=policy",  // to use policy-guided planner
                "planner.horizon=5", 
                "planner.num_samples=50",  
                // "use_random_data=false", // ?
                // no trained policy specificied -> this will train a policy from scratch
                "max_iters=50",  // num_epochs
                "experiment.name=q2_policy_training"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2"
            }
        },
        {
            "name": "Part 2: Load policy, train SimpleWorld Model, Eval with Policy-Guided Planning",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=simple",
                "planner.type=policy_guided_cem",
                "use_policy=true",      // to use policy-guided planner
                "planner.horizon=5",  
                "planner.num_samples=50", 
                "planner.num_elites=10",
                "max_iters=50",  // num_epochs
                "load_policy=../../../outputs/2026-02-27/q2_policy_training/policy_best.pth", // with this trained policy
                "experiment.name=q2_policy_cem_load_policy"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2",
                "CUDA_VISIBLE_DEVICES": "0"
            }
        },
        {
            "name": "Part 2: Load policy, No CEM, train SimpleWorld Model, Eval with Policy-Guided Planning",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=simple",
                "planner.type=default",
                "use_policy=true",      // to use policy-guided planner
                "planner.horizon=5",  
                "planner.num_samples=50", 
                "planner.num_elites=10",
                "max_iters=50",  // num_epochs
                "load_policy=../../../outputs/2026-02-27/q2_policy_training/policy_best.pth", // with this trained policy
                "experiment.name=q2_policy_cem_load_policy"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2",
                "CUDA_VISIBLE_DEVICES": "0"
            }
        },
        {
            "name": "Part 3: Train Dreamerv3 with random CEM",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=dreamer",
                "planner.type=cem",  // use random CEM Planner, in latent space 
                "use_policy=false", 
                "planner.horizon=10",  
                "planner.num_samples=50", 
                "planner.num_elites=10",
                // "training.num_epochs=50",
                "max_iters=50",  ///"training.num_epochs=50"
                "experiment.name=q3_dreamer_random_cem"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2"
            }
        },
        {
            "name": "Part 4: Train policy + Dreamerv3 with policy-guided Planner",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=dreamer",
                "planner.type=policy",
                "use_policy=true",  // train policy
                "planner.horizon=10",  
                "planner.num_samples=50", 
                "planner.num_elites=10",
                "max_iters=100",  
                "experiment.name=q4_dreamer_policy"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2"
            }
        },
                {
            "name": "Part 4: Load policy, plan with policy-guided Planner with Dreamerv3",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=dreamer",
                "planner.type=policy_guided_cem", // Policy-guided CEM in latent space
                "use_policy=true",
                "planner.horizon=10",  
                "planner.num_samples=50", 
                "planner.num_elites=10",
                "max_iters=100",  
                "load_policy=../../../outputs/2026-02-28/q4_dreamer_policy/policy_best.pth",         // load policy
                "+load_world_model=../../../outputs/2026-02-28/q4_dreamer_policy/world_model_best.pth",  // load world model
                "experiment.name=q4_dreamer_policy_guided_cem"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2"
            }
        },
        {
            "name": "Visualize Training Demo",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/sim_eval.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "+visualize_demo=true",
                "+visualize_demo_task_id=0",
                "+visualize_demo_demo_id=0"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2"
            }
        },
        {
            "name": "Visualize DreamerV3 Reconstructions",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw2/dreamer_model_trainer.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "--config-name=64pix-pose",
                "model_type=dreamer",
                "planner.type=cem",
                "+visualize_recons=true",
                "+load_world_model=../../../outputs/2026-02-28/q3_dreamer_cem/model_epoch_26_batch_15.pth",  // path
                "max_iters=0"
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground/hw2"
            }
        },
        {
            "name": "HW3 Part 1: Train dense policy with PPO",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw3/train_dense_policy_with_rl.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "experiment.name=hw3_part_1_dense_ppo_seed0",
                "r_seed=1",
                "sim.task_set=libero_spatial",
                "sim.eval_tasks=[9]",
                "training.total_env_steps=400000",  // 200000, 2000000
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground"
            }
        },
        {
            "name": "HW3 Part 1: Eval dense policy with PPO",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw3/sim_eval.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "experiment.name=hw3_part_1_eval_dense_ppo_seed0",
                "+checkpoint=/dense_ppo_final.pth", // TODO
                "sim.task_set=libero_spatial",
                "sim.eval_tasks=[9]",
                "+testing=true",  
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground"
            }
        },
        {
            "name": "HW3 Part 2a: Finetune transformer policy with RL (PPO)",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw3/finetune_transformer_policy_wih_rl.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "experiment.name=hw3_transformer_ppo_seed0",
                "r_seed=0",
                "rl.algorithm=ppo",
                "sim.task_set=libero_spatial",
                "sim.eval_tasks=[9]",
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground"
            }
        },
        {
            "name": "HW3 Part 2b: Finetune transformer policy with RL (grpo)",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw3/finetune_transformer_policy_wih_rl.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "experiment.name=hw3_transformer_grpo_seed0",
                "r_seed=0",
                "rl.algorithm=grpo",
                "sim.task_set=libero_spatial",
                "sim.eval_tasks=[9]",
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground"
            }
        },
        {
            "name": "HW3 Part 2d: GRPO + WM",
            "type": "python",
            "request": "launch",
            "python": "/opt/conda/envs/roble/bin/python",
            "program": "/playground/hw3/finetune_transformer_policy_wih_rl.py",
            "console": "integratedTerminal",
            "justMyCode": true,
            "args": [
                "experiment.name=hw3_transformer_grpo_wm_seed0",
                "r_seed=0",
                "rl.algorithm=grpo",
                "use_world_model=true",
                "sim.task_set=libero_spatial",
                "sim.eval_tasks=[9]",
            ],
            "env": {
                "WANDB_API_KEY": "wandb_v1_GQ0hzvGK2swLW4653RogXiGfZq7",
                "DISPLAY": ":0",
                "PYTHONPATH": "/playground"
            }
        }
    ]
}
