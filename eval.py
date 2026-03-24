from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import PairedImageDataset
from models import build_model
from utils import (
    CSVLogger,
    LPIPSMetric,
    benchmark_latency,
    count_parameters,
    ensure_dir,
    forward_x8_self_ensemble,
    load_checkpoint,
    load_config,
    profile_flops,
    sanitize_metric_dict,
    save_image,
    summarize_image_quality,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate tunnel adaptive image super-resolution model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--use_checkpoint_config", action="store_true", help="Build the model from the checkpoint's saved config.")
    parser.add_argument("--prefer_ema", action="store_true", help="Prefer EMA weights when the checkpoint contains them.")
    parser.add_argument("--hr_dir", type=str, default="", help="Optional HR directory override.")
    parser.add_argument("--lr_dir", type=str, default="", help="Optional LR directory override.")
    parser.add_argument("--output_dir", type=str, default="outputs/eval", help="Directory to save evaluation results.")
    parser.add_argument("--save_images", action="store_true", help="Save restored images.")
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
    parser.add_argument("--self_ensemble", action="store_true", help="Enable x8 self-ensemble during evaluation.")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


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

    hr_dir = args.hr_dir or config["data"].get("val_hr_dir", "")
    lr_dir = args.lr_dir or config["data"].get("val_lr_dir", "")
    if not hr_dir or not lr_dir:
        raise ValueError("Both HR and LR directories are required for evaluation.")

    dataset = PairedImageDataset(hr_dir, lr_dir, scale=config["data"]["scale"])
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, config["data"].get("num_workers", 2) // 2),
    )

    model = build_model(config["model"]).to(device)
    checkpoint_state = load_checkpoint(model, args.checkpoint, strict=True, prefer_ema=args.prefer_ema)
    model.eval()

    lpips_metric = LPIPSMetric(device)
    shave_border = int(config["eval"].get("shave_border", config["data"]["scale"]))
    metric_space = str(config["eval"].get("metric_space", "rgb")).lower()
    forward_kwargs = {
        "task_mode": config["model"].get("default_task_mode", None),
        "sr_strength": config["model"].get("sr_strength", None),
        "sharpen_strength": config["model"].get("sharpen_strength", None),
        "denoise_strength": config["model"].get("denoise_strength", None),
        "env_strength": config["model"].get("env_strength", None),
    }
    model_forward = lambda image: model(image, **forward_kwargs)

    summary_csv = CSVLogger(
        output_dir / "per_image_metrics.csv",
        ["filename", "psnr", "ssim", "lpips"],
    )

    psnr_values: list[float] = []
    ssim_values: list[float] = []
    lpips_values: list[float] = []

    for batch in tqdm(loader, desc="Evaluate", leave=False):
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        prediction = (
            forward_x8_self_ensemble(lr, model_forward)
            if args.self_ensemble
            else model_forward(lr)
        ).clamp(0.0, 1.0)

        image_metrics = summarize_image_quality(
            prediction,
            hr,
            shave_border=shave_border,
            lpips_metric=lpips_metric if lpips_metric.available else None,
            metric_space=metric_space,
        )
        psnr_values.append(image_metrics["psnr"])
        ssim_values.append(image_metrics["ssim"])
        if image_metrics["lpips"] == image_metrics["lpips"]:
            lpips_values.append(image_metrics["lpips"])

        summary_csv.write(
            sanitize_metric_dict(
                {
                    "filename": batch["filename"][0],
                    "psnr": image_metrics["psnr"],
                    "ssim": image_metrics["ssim"],
                    "lpips": image_metrics["lpips"],
                }
            )
        )

        if args.save_images:
            filename = batch["filename"][0]
            save_image(prediction, output_dir / filename)

    example_input = dataset[0]["lr"].unsqueeze(0).to(device)
    profile_info = profile_flops(model, example_input)
    latency_info = benchmark_latency(
        model,
        example_input,
        device=device,
        warmup=int(config["eval"].get("latency_warmup", 10)),
        runs=int(config["eval"].get("latency_runs", 30)),
        use_amp=bool(config["eval"].get("latency_amp", False)),
        forward_fn=(lambda image: forward_x8_self_ensemble(image, model_forward)) if args.self_ensemble else model_forward,
    )

    metrics = sanitize_metric_dict(
        {
            "num_images": len(psnr_values),
            "psnr": sum(psnr_values) / len(psnr_values),
            "ssim": sum(ssim_values) / len(ssim_values),
            "lpips": (sum(lpips_values) / len(lpips_values)) if lpips_values else float("nan"),
            "params": count_parameters(model),
            "flops": profile_info["flops"],
            "profiled_params": profile_info["profiled_params"],
            "latency_ms": latency_info["latency_ms"],
            "fps": latency_info["fps"],
            "checkpoint": str(args.checkpoint),
            "loaded_from_ema": bool(checkpoint_state.get("loaded_from_ema", False)),
            "prefer_ema": args.prefer_ema,
            "hr_dir": hr_dir,
            "lr_dir": lr_dir,
            "ablation_mode": config["model"].get("ablation_mode", "hybrid_router"),
            "task_mode": config["model"].get("default_task_mode", "auto"),
            "self_ensemble": args.self_ensemble,
            "lpips_available": lpips_metric.available,
            "lpips_unavailable_reason": lpips_metric.reason if not lpips_metric.available else None,
            "metric_space": metric_space,
        }
    )

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
