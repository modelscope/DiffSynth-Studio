import torch, accelerate, os, argparse
from tqdm import tqdm
from diffsynth.core import ModelConfig, UnifiedDataset
from diffsynth.diffusion import DiffusionTrainingModule, ModelLogger
from AAAMyPipeline import AAAImagePipeline, AAADiT


class AAATrainingModule(DiffusionTrainingModule):
    def __init__(self, device):
        super().__init__()
        self.pipe = AAAImagePipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=[
                ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="text_encoder/*.safetensors"),
                ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
            ],
            tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-4B", origin_file_pattern="tokenizer/"),
        )
        self.pipe.dit = AAADiT().to(dtype=torch.bfloat16, device=device)
        self.pipe.freeze_except(["dit"])
        self.pipe.scheduler.set_timesteps(1000, training=True)

    def forward(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": ""}
        inputs_shared = {
            "input_image": data["image"],
            "height": data["image"][0].size[1],
            "width": data["image"][0].size[0],
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "seed": None,
            "use_gradient_checkpointing": False,
            "use_gradient_checkpointing_offload": False,
        }
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
        data = {
            "input_latents": inputs_shared["input_latents"].to(torch.bfloat16),
            "prompt_embeds": inputs_posi["prompt_embeds"].to(torch.bfloat16),
        }
        return data


def launch_data_process_task(
    accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    batch_size: int = 1,
):
    collate_fn = lambda x: {"prompt": [i["prompt"] for i in x], "image": [i["image"] for i in x]}
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=collate_fn, num_workers=num_workers, batch_size=batch_size)
    model, dataloader = accelerator.prepare(model, dataloader)
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)


def get_parser():
    parser = argparse.ArgumentParser(description="Data processing.")
    parser.add_argument("--dataset_base_path", type=str, default=None, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--height", type=int, default=None, help="Height of images.")
    parser.add_argument("--width", type=int, default=None, help="Width of images.")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size.")
    parser.add_argument("--data_cache_path", type=str, default=None, help="Path of data cache.")
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()
    accelerator = accelerate.Accelerator(gradient_accumulation_steps=1)
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        data_file_keys=("image",),
        main_data_operator=UnifiedDataset.default_image_operator(base_path=args.dataset_base_path, height=args.height, width=args.width),
    )
    model = AAATrainingModule(device=accelerator.device)
    model_logger = ModelLogger(args.data_cache_path)
    launch_data_process_task(accelerator, dataset, model, model_logger, num_workers=8, batch_size=args.batch_size)
