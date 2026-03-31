
  
import dill
import hydra
from omegaconf import DictConfig, OmegaConf
import threading
from queue import Queue
import torch
from pympler import asizeof
import torch.optim.lr_scheduler as lr_scheduler
from torch.optim.lr_scheduler import LinearLR
import cProfile, pstats
        
from mini_shuffel_buffer import CircularBuffer
from grp_model import GRP
from grp_model import estimate_loss
from sim_eval import eval_model_in_sim
from sim_eval import eval_libero

def get_inverse_sqrt_lambda(optimizer, warmup_steps):
    """
    Creates a lambda function for an inverse square root learning rate schedule 
    with a linear warmup phase.
    """
    def lr_lambda(current_step):
        # Ensure the step is at least 1 to avoid division by zero or log issues
        current_step += 1 
        # Linear warmup phase
        if current_step < warmup_steps:
            return float(current_step) / float(warmup_steps)
        # Inverse square root decay phase
        else:
            return float(warmup_steps) / float(current_step)**0.5
    return lr_lambda

def get_linear_lambda(optimizer, warmup_steps, total_steps):
    """
    Creates a lambda function for a linear learning rate schedule 
    with a linear warmup phase and linear decay to zero.
    """
    def lr_lambda(current_step):
        # Linear warmup phase
        if current_step < warmup_steps:
            return float(current_step) / float(warmup_steps)
        # Linear decay phase
        else:
            return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))
    return lr_lambda

@hydra.main(config_path="./conf", config_name="64pix-pose")
def my_main(cfg: DictConfig):
    # init 
    log_dir, wandb = initialize(cfg)
    tokenizer, text_model = init_tokenizer_and_text_model(cfg)

    # Load model based on configuration
    model = init_GRP(cfg)
    
    # init buffer
    cBuffer = CircularBuffer(cfg.dataset.buffer_size, cfg, model)
    cBuffer.print_mem_footprint()

    # create a PyTorch optimizer
    optimizer = init_optimizers(cfg, model)

    # init env
    env, env_unwrapped = None, None
    if "simple_env" in cfg.simEval:
        import simpler_env
        task_name = "widowx_carrot_on_plate"  
        if 'env' in locals():
            print("Closing existing env")
            env.close()
            del env
        env = simpler_env.make(task_name)
        env_unwrapped = env.env.env.env

    shared_queue = Queue(maxsize=1)
    data_thread = threading.Thread(target=cBuffer.shuffle, args=(shared_queue,))
    data_thread.start()

    # Initialize cProfile if enabled
    profiler = None
    if cfg.profiler.enable:
        profiler = cProfile.Profile()
        profiler.enable()

    for iter in range(cfg.max_iters):
        losses = pre_update_checks(cfg, log_dir, wandb, tokenizer, text_model, model, cBuffer, env, env_unwrapped, shared_queue, profiler, iter)

        # get bacth of data
        obs_images, pose, x_goal_text, x_goal_image, actions = cBuffer.get_batch_grp('train', cfg, cfg.batch_size)

        # compute loss
        logits, loss = model(obs_images, x_goal_text, x_goal_image, actions, pose=pose)
        loss.backward()

        # update weights
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if (iter + 1) % cfg.gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    if not cfg.testing:
        wandb.finish()
    shared_queue.put(None)
    data_thread.join()
    
    # Disable and print profiling results if enabled
    if profiler is not None:
        profiler.disable()
        import pstats
        stats = pstats.Stats(profiler)
        stats.sort_stats('cumulative')
        print("\n=== cProfile Results ===")
        stats.print_stats(30)  # Print top 30 functions
        stats.dump_stats("profile.prof")
        print("Profile saved to profile.prof")
    
    return losses['val']

def pre_update_checks(cfg, log_dir, wandb, tokenizer, text_model, model, cBuffer, env, env_unwrapped, shared_queue, profiler, iter):
    # check to eval loss
    losses = None
    if iter % cfg.eval_interval == 0 or iter == cfg.max_iters - 1:
        losses = estimate_loss(model, cBuffer)
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, memory {torch.cuda.memory_allocated(cfg.device) / 1e6:.2f} MB")
        if not cfg.testing:
            wandb.log({"train loss": losses['train'], "val loss": losses['val'],
                        "memory": torch.cuda.memory_allocated(cfg.device) / 1e6,
                        "buffer_size": asizeof.asizeof(cBuffer) / 1e6}, step=iter)
        if cfg.profiler.enable:
            stats = pstats.Stats(profiler)
            stats.sort_stats(pstats.SortKey.TIME).print_stats(20)

    # check if save model
    if iter % cfg.data_shuffel_interval == 0 or iter == cfg.max_iters - 1:
        path_ = "./miniGRP.pth"
        torch.save(model, path_, pickle_module=dill)
        print("Model saved to " + path_)
        
    # check if eval in simulation env
    if cfg.simEval and (iter % cfg.eval_vid_iters == 0) and (iter !=0): ## Do this eval infrequently because it takes a fiar bit of compute
        if "simple_env" in cfg.simEval:
            eval_model_in_sim(cfg, model, cfg.device, log_dir, env, env_unwrapped, 
                                  wandb=wandb, iter_=iter, tokenizer=tokenizer, text_model=text_model)
        if "libero" in cfg.simEval:
            eval_libero(model, device=cfg.device, cfg=cfg, iter_=iter, log_dir=log_dir, 
                            tokenizer=tokenizer, text_model=text_model, wandb=wandb)

    # check if shuffle
    if iter % cfg.data_shuffel_interval == 0 and iter > 0:
        shared_queue.put('shuffle')
        
    return losses

def init_GRP(cfg):
    if cfg.model.type == "convnet":
        from grp_convnet import GRPConvNet
        from grp_convnet import estimate_loss
        model = GRPConvNet(cfg)
        print(f"Using ConvNet model")
    else:  # 13dim vector as observation
        model = GRP(cfg)
        print(f"Using Transformer model")
    model.to(cfg.device)
    print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')
    print("Memory used by the model:", torch.cuda.memory_allocated(cfg.device) / 1e6, "MB")
    return model

def init_optimizers(cfg, model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.1)
    schedule_type = getattr(cfg, 'lr_schedule', 'inverse_sqrt')  # default to inverse_sqrt
    if schedule_type == 'linear':
        scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=cfg.max_iters)
    else: 
        lr_lambda = get_inverse_sqrt_lambda(optimizer, warmup_steps=2000)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer

def init_tokenizer_and_text_model(cfg):
    tokenizer = None
    text_model = None
    if cfg.dataset.encode_with_t5: ## Load T5 model
        # TODO:    
        ## Load the T5 model and tokenizer
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        tokenizer = T5Tokenizer.from_pretrained(cfg.dataset.t5_version)
        text_model = T5ForConditionalGeneration.from_pretrained(cfg.dataset.t5_version)
        text_model.to(cfg.device)
    return tokenizer,text_model

def initialize(cfg):
    torch.manual_seed(cfg.r_seed)
    log_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    print ("cfg:", OmegaConf.to_yaml(cfg))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device: ", device, f"({torch.cuda.get_device_name(device)})" if torch.cuda.is_available() else "")
    cfg.device = device
    wandb = None
    if not cfg.testing:
        import wandb
        # my_mainstart a new wandb run to track this script
        wandb.init(
            project=cfg.experiment.project,
            # track hyperparameters and run metadata
            config= OmegaConf.to_container(cfg),
            name=cfg.experiment.name,
        )
        wandb.run.log_code(".")
    return log_dir,wandb
 
if __name__ == "__main__":
    results = my_main()
    print("results:", results)