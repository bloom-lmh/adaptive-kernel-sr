from __future__ import annotations

import argparse
from pathlib import Path

import torch

from models import build_model
from utils import ensure_dir, forward_x8_self_ensemble, load_checkpoint, load_config, save_image
from utils.image_utils import list_image_files, load_image, numpy_to_tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with tunnel adaptive SR model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--use_checkpoint_config", action="store_true", help="Build the model from the checkpoint's saved config.")
    parser.add_argument("--prefer_ema", action="store_true", help="Prefer EMA weights when the checkpoint contains them.")
    parser.add_argument("--input", type=str, required=True, help="Input image or directory.")
    parser.add_argument("--output_dir", type=str, default="outputs/infer", help="Directory to save SR images.")
    parser.add_argument("--tile", type=int, default=-1, help="Tile size. Use 0 for full-image inference.")
    parser.add_argument("--tile_overlap", type=int, default=-1, help="Overlap for tiled inference.")
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default="",
        choices=["", "bicubic_only", "weight_predictor", "env_adapter", "hybrid_router"],
        help="Optional ablation override.",
    )
    parser.add_argument(
        "--task_mode",
        type=str,
        default="",
        choices=["", "sr_only", "sr_sharpen", "sr_denoise", "sr_sharpen_denoise", "auto"],
        help="Optional task-mode override.",
    )
    parser.add_argument("--sr_strength", type=float, default=-1.0, help="Optional SR strength override.")
    parser.add_argument("--sharpen_strength", type=float, default=-1.0, help="Optional sharpening strength override.")
    parser.add_argument("--denoise_strength", type=float, default=-1.0, help="Optional denoising strength override.")
    parser.add_argument("--env_strength", type=float, default=-1.0, help="Optional environment adaptation strength override.")
    parser.add_argument("--self_ensemble", action="store_true", help="Enable x8 self-ensemble during inference.")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


@torch.no_grad()
def tile_forward(
    model: torch.nn.Module,
    image: torch.Tensor,
    scale: int,
    tile: int,
    overlap: int,
    forward_kwargs: dict | None = None,
) -> torch.Tensor:
    batch, channels, height, width = image.shape
    forward_kwargs = forward_kwargs or {}
    if tile <= 0 or tile >= max(height, width):
        return model(image, **forward_kwargs)
    if overlap >= tile:
        raise ValueError("tile_overlap must be smaller than tile.")

    stride = tile - overlap
    output = image.new_zeros(batch, channels, height * scale, width * scale)
    weight = image.new_zeros(batch, channels, height * scale, width * scale)

    for top in range(0, height, stride):
        for left in range(0, width, stride):
            bottom = min(top + tile, height)
            right = min(left + tile, width)
            top = max(0, bottom - tile)
            left = max(0, right - tile)

            patch = image[:, :, top:bottom, left:right]
            restored = model(patch, **forward_kwargs)

            out_top = top * scale
            out_left = left * scale
            out_bottom = bottom * scale
            out_right = right * scale

            output[:, :, out_top:out_bottom, out_left:out_right] += restored
            weight[:, :, out_top:out_bottom, out_left:out_right] += 1.0
    return output / weight.clamp_min(1e-6)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.use_checkpoint_config:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        checkpoint_config = checkpoint.get("config")
        if not isinstance(checkpoint_config, dict):
            raise ValueError("Checkpoint does not contain a saved config.")
        config = checkpoint_config
    if args.ablation_mode:
        config["model"]["ablation_mode"] = args.ablation_mode
    if args.task_mode:
        config["model"]["default_task_mode"] = args.task_mode
    if args.sr_strength >= 0:
        config["model"]["sr_strength"] = args.sr_strength
    if args.sharpen_strength >= 0:
        config["model"]["sharpen_strength"] = args.sharpen_strength
    if args.denoise_strength >= 0:
        config["model"]["denoise_strength"] = args.denoise_strength
    if args.env_strength >= 0:
        config["model"]["env_strength"] = args.env_strength

    device = resolve_device(config.get("device", "auto"))
    output_dir = ensure_dir(args.output_dir)

    model = build_model(config["model"]).to(device)
    load_checkpoint(model, args.checkpoint, strict=True, prefer_ema=args.prefer_ema)
    model.eval()

    input_path = Path(args.input)
    image_files = list_image_files([input_path]) if input_path.is_dir() else [input_path]
    if not image_files:
        raise FileNotFoundError(f"No images found in {input_path}")

    tile = args.tile if args.tile >= 0 else int(config["infer"].get("tile", 0))
    overlap = args.tile_overlap if args.tile_overlap >= 0 else int(config["infer"].get("tile_overlap", 16))
    scale = int(config["data"]["scale"])
    forward_kwargs = {
        "task_mode": config["model"].get("default_task_mode", None),
        "sr_strength": config["model"].get("sr_strength", None),
        "sharpen_strength": config["model"].get("sharpen_strength", None),
        "denoise_strength": config["model"].get("denoise_strength", None),
        "env_strength": config["model"].get("env_strength", None),
    }

    for image_file in image_files:
        image = load_image(image_file)
        tensor = numpy_to_tensor(image).unsqueeze(0).to(device)
        if tile and tile > 0:
            model_forward = lambda batch: tile_forward(
                model,
                batch,
                scale=scale,
                tile=tile,
                overlap=overlap,
                forward_kwargs=forward_kwargs,
            )
        else:
            model_forward = lambda batch: model(batch, **forward_kwargs)
        restored = (
            forward_x8_self_ensemble(tensor, model_forward)
            if args.self_ensemble
            else model_forward(tensor)
        )
        save_path = output_dir / f"{image_file.stem}_x{scale}.png"
        save_image(restored, save_path)
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
