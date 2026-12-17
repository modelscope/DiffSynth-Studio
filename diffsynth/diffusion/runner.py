import os, json, torch, importlib
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from diffsynth.core import OffloadTrainingManager


def get_optimizer_class(customized_optimizer=None):
    if customized_optimizer is None:
        return torch.optim.AdamW
    else:
        module_name, class_name = customized_optimizer.rsplit(".", 1)
        module = importlib.import_module(module_name)
        print(f"Customized opimizer `{customized_optimizer}` imported.")
        return getattr(module, class_name)


def save_training_args(args):
    output_path = getattr(args, "output_path", None) if args is not None else None
    if output_path is None:
        return
    try:
        os.makedirs(args.output_path, exist_ok=True)
        save_path = os.path.join(args.output_path, "training_args.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=4, ensure_ascii=False, default=str)
        print(f"Training arguments saved to `{save_path}`.")
    except Exception as e:
        print(f"Warning: failed to save training arguments: {e}")


def exclude_quantized_params_from_ddp_sync(accelerator: Accelerator, model: DiffusionTrainingModule):
    """DDP broadcasts every parameter when it is constructed, but a quantized weight backed by a
    tensor subclass cannot be flattened into a broadcast bucket. Such weights are frozen and every
    rank loads them from the same checkpoint, so let DDP skip them."""
    try:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass
        quant_configs = [module.quantize_config for module in model.modules() if getattr(module, "quantize_config", None) is not None]
        ignored = [
            f"{name}.weight" for name, module in model.named_modules()
            if any(quantize.is_quantized_linear(module) for quantize in quant_configs)
            # Offloaded models can have their parameters cleared, leaving `weight = None`.
            and getattr(module, "weight", None) is not None
            and not module.weight.requires_grad and is_traceable_wrapper_subclass(module.weight)
        ]
        if len(ignored) > 0:
            model._ddp_params_and_buffers_to_ignore = ignored
            if accelerator.is_main_process:
                print(f"{len(ignored)} quantized weights are excluded from DDP state synchronization.")
    except Exception as e:
        print(f"Warning: failed to exclude quantized weights from DDP state synchronization: {e}")


def compute_grad_norm(accelerator: Accelerator, model: torch.nn.Module):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        if not accelerator.is_main_process:
            return None
        try:
            grad_norm = accelerator.deepspeed_engine_wrapped.engine.get_global_grad_norm()
            return float(grad_norm) if grad_norm is not None else None
        except Exception:
            return None

    is_fsdp = "FSDP" in str(getattr(accelerator, "distributed_type", ""))
    if not is_fsdp and not accelerator.is_main_process:
        return None

    total_norm_sq = 0.0
    has_grad = False
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                has_grad = True
                g = p.grad.detach()
                if hasattr(g, "to_local"):
                    g = g.to_local()
                param_norm = g.float().norm(2)
                total_norm_sq += param_norm.item() ** 2

    if is_fsdp:
        local_has_grad = torch.tensor(1 if has_grad else 0, device=accelerator.device, dtype=torch.int64)
        local_norm_sq = torch.tensor(total_norm_sq, device=accelerator.device, dtype=torch.float64)
        global_has_grad = accelerator.reduce(local_has_grad, reduction="sum")
        global_norm_sq = accelerator.reduce(local_norm_sq, reduction="sum")
        if not accelerator.is_main_process or global_has_grad.item() == 0:
            return None
        norm = global_norm_sq.item() ** 0.5
    else:
        if not has_grad:
            return None
        norm = total_norm_sq ** 0.5

    scaler = getattr(accelerator, "scaler", None)
    if scaler is not None and scaler.is_enabled():
        scale = scaler.get_scale()
        if scale > 0:
            norm /= scale
    return norm


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    enable_model_cpu_offload: bool = False,
    enable_optimizer_cpu_offload: bool = False,
    cpu_offload_split_threshold: int = None,
    customized_optimizer: str = None,
    warm_up_steps: int = 5,
    args = None,
    **kwargs,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        customized_optimizer = args.customized_optimizer
        warm_up_steps = getattr(args, "warm_up_steps", warm_up_steps)

    if accelerator.is_main_process:
        save_training_args(args)

    optimizer_class = get_optimizer_class(customized_optimizer)
    optimizer = optimizer_class(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, warm_up_steps)))
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)

    if enable_model_cpu_offload:
        optimizer, dataloader = accelerator.prepare(optimizer, dataloader)
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
    else:
        model.to(device=accelerator.device)
        exclude_quantized_params_from_ddp_sync(accelerator, model)
        model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    initialize_deepspeed_gradient_checkpointing(accelerator)
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                if getattr(dataset, "load_from_cache", False):
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()
                grad_norm = None
                lr = None
                is_fsdp = "FSDP" in str(getattr(accelerator, "distributed_type", ""))
                if is_fsdp:
                    has_loggers = getattr(model_logger, "has_configured_loggers", getattr(model_logger, "has_loggers", True))
                else:
                    has_loggers = getattr(model_logger, "has_loggers", True)
                should_log = accelerator.sync_gradients and has_loggers
                is_deepspeed = getattr(accelerator.state, "deepspeed_plugin", None) is not None
                if should_log and not is_deepspeed:
                    grad_norm = compute_grad_norm(accelerator, model)
                if should_log and accelerator.is_main_process:
                    lr = optimizer.param_groups[0]["lr"] if optimizer.param_groups else None
                optimizer.step()
                if should_log and is_deepspeed:
                    grad_norm = compute_grad_norm(accelerator, model)
                if accelerator.sync_gradients and not getattr(optimizer, "step_was_skipped", False):
                    scheduler.step()
                optimizer.zero_grad()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss, grad_norm=grad_norm, lr=lr)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
    **kwargs,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    if enable_model_cpu_offload:
        dataloader = accelerator.prepare(dataloader)
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
        model.pipe.device = accelerator.device
    else:
        model.to(device=accelerator.device)
        exclude_quantized_params_from_ddp_sync(accelerator, model)
        model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()

def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        if "activation_checkpointing" in ds_config:
            import deepspeed
            act_config = ds_config["activation_checkpointing"]
            deepspeed.checkpointing.configure(
                mpu_=None, 
                partition_activations=act_config.get("partition_activations", False),
                checkpoint_in_cpu=act_config.get("cpu_checkpointing", False),
                contiguous_checkpointing=act_config.get("contiguous_memory_optimization", False)
            )
        else:
            print("Do not find activation_checkpointing config in deepspeed config, skip initializing deepspeed gradient checkpointing.")
