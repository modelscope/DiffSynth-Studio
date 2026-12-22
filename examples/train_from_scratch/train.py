import torch, accelerate, os, argparse
from tqdm import tqdm
from diffsynth.core import ModelConfig, UnifiedDataset, load_state_dict, load_model
from diffsynth.diffusion import DiffusionTrainingModule, ModelLogger
from AAAMyPipeline import AAAImagePipeline, AAADiT
from einops import repeat


class PthDataset(torch.utils.data.Dataset):
    def __init__(self, base_path=None):
        self.base_path = base_path
        self.cached_data = []
        self.search_for_cached_data_files(base_path)
    
    def search_for_cached_data_files(self, path):
        for file_name in sorted(os.listdir(path)):
            subpath = os.path.join(path, file_name)
            if os.path.isdir(subpath):
                self.search_for_cached_data_files(subpath)
            elif subpath.endswith(".pth"):
                self.cached_data.append(subpath)
    
    def __getitem__(self, data_id):
        data = self.cached_data[data_id]
        data = torch.load(data, weights_only=True, map_location="cpu")
        return data

    def __len__(self):
        return len(self.cached_data)


class BatchedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, batch_size=1, data_per_epoch=1000000):
        self.dataset = dataset
        self.batch_size = batch_size
        self.data_per_epoch = data_per_epoch

    def __getitem__(self, data_id):
        size = 0
        batch = []
        while size < self.batch_size:
            idx = torch.randint(0, len(self.dataset), (1,)).item()
            batch.append(self.dataset[idx])
            size += batch[-1]["input_latents"].shape[0]
        data = {k: torch.concat([d[k] for d in batch]) for k in batch[0]}
        return data
    
    def __len__(self):
        return self.data_per_epoch


def BatchedFlowMatchSFTLoss(pipe, **inputs):
    noise = torch.randn_like(inputs["input_latents"])
    sigma = torch.randn(noise.shape[0], 1, 1, 1)
    sigma = torch.nn.functional.sigmoid(sigma).to(dtype=noise.dtype, device=noise.device)
    inputs["latents"] = (1 - sigma) * inputs["input_latents"] + sigma * noise
    training_target = noise - inputs["input_latents"]

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=sigma.flatten() * 1000)

    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    return loss


class AAATrainingModule(DiffusionTrainingModule):
    def __init__(self, device):
        super().__init__()
        self.pipe = AAAImagePipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=[],
        )
        self.pipe.dit = AAADiT().to(dtype=torch.bfloat16, device=device)
        self.pipe.freeze_except(["dit"])
        self.pipe.scheduler.set_timesteps(1000, training=True)

    def forward(self, data):
        data = self.transfer_data_to_device(data, torch.bfloat16)
        inputs_posi = {"prompt_embeds": data["prompt_embeds"]}
        inputs_shared = {
            "input_latents": data["input_latents"],
            "use_gradient_checkpointing": False,
            "use_gradient_checkpointing_offload": False,
        }
        loss = BatchedFlowMatchSFTLoss(self.pipe, **inputs_shared, **inputs_posi)
        return loss


def launch_training_task(
    accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    last_ckpt: str = None
):
    if last_ckpt is not None:
        model.pipe.dit.load_state_dict(load_state_dict(last_ckpt))
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, 1000 * 8)))
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                loss = model(data)
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)


def get_parser():
    parser = argparse.ArgumentParser(description="Data processing.")
    parser.add_argument("--data_cache_path", type=str, default=None, help="Base path of the dataset.")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size.")
    parser.add_argument("--save_steps", type=int, default=None, help="Saving invervals.")
    parser.add_argument("--output_path", type=str, default=None, help="Path of output.")
    parser.add_argument("--last_ckpt", type=str, default=None, help="Resume training from checkpoint file.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()
    accelerator = accelerate.Accelerator(gradient_accumulation_steps=1)
    dataset = BatchedDataset(PthDataset(args.data_cache_path), batch_size=args.batch_size)
    model = AAATrainingModule(device=accelerator.device)
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt="pipe.dit.",
        enable_csv_log=True,
    )
    launch_training_task(
        accelerator, dataset, model, model_logger,
        learning_rate=args.learning_rate,
        num_workers=1,
        save_steps=args.save_steps,
        num_epochs=999999,
        last_ckpt=args.last_ckpt,
    )
