from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import PairedImageDataset
from models import build_model
from utils import forward_x8_self_ensemble, load_checkpoint, load_config, sanitize_metric_dict, summarize_image_quality


DEFAULT_BENCHMARKS = ["Set14", "BSD100", "Urban100", "Manga109"]
DATASET_ALIASES = {
    "BSD100": "B100",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast multi-benchmark SR evaluation.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--benchmark_root", type=str, default="data/benchmark", help="Benchmark root directory.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_BENCHMARKS, help="Benchmark datasets to evaluate.")
    parser.add_argument("--scale", type=int, default=4, help="SR scale.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to store benchmark summaries.")
    parser.add_argument("--use_checkpoint_config", action="store_true", help="Use model config saved in checkpoint.")
    parser.add_argument("--prefer_ema", action="store_true", help="Prefer EMA weights when available.")
    parser.add_argument("--self_ensemble", action="store_true", help="Enable x8 self-ensemble.")
    parser.add_argument("--device", type=str, default="auto", help="Evaluation device: auto/cpu/cuda.")
    parser.add_argument("--num_workers", type=int, default=2, help="Dataloader workers.")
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

    device = resolve_device(args.device if args.device else config.get("device", "auto"))
    benchmark_root = Path(args.benchmark_root)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    model = build_model(config["model"]).to(device)
    load_checkpoint(model, args.checkpoint, strict=True, prefer_ema=args.prefer_ema)
    model.eval()

    shave_border = int(config["eval"].get("shave_border", args.scale))
    metric_space = str(config["eval"].get("metric_space", "rgb")).lower()
    forward_kwargs = {
        "task_mode": config["model"].get("default_task_mode", None),
        "sr_strength": config["model"].get("sr_strength", None),
        "sharpen_strength": config["model"].get("sharpen_strength", None),
        "denoise_strength": config["model"].get("denoise_strength", None),
        "env_strength": config["model"].get("env_strength", None),
    }
    model_forward = lambda image: model(image, **forward_kwargs)

    rows: list[dict[str, object]] = []
    for dataset_name in args.datasets:
        dataset_dir_name = DATASET_ALIASES.get(dataset_name, dataset_name)
        hr_dir = benchmark_root / dataset_dir_name / "HR"
        lr_dir = benchmark_root / dataset_dir_name / "LR_bicubic" / f"X{args.scale}"
        if not hr_dir.exists():
            raise FileNotFoundError(f"HR directory not found: {hr_dir}")
        if not lr_dir.exists():
            raise FileNotFoundError(f"LR directory not found: {lr_dir}")

        dataset = PairedImageDataset(str(hr_dir), str(lr_dir), scale=args.scale)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
        psnr_values: list[float] = []
        ssim_values: list[float] = []

        for batch in tqdm(loader, desc=f"Evaluate {dataset_name}", leave=False):
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            prediction = (
                forward_x8_self_ensemble(lr, model_forward)
                if args.self_ensemble
                else model_forward(lr)
            ).clamp(0.0, 1.0)
            metrics = summarize_image_quality(
                prediction,
                hr,
                shave_border=shave_border,
                lpips_metric=None,
                metric_space=metric_space,
            )
            psnr_values.append(metrics["psnr"])
            ssim_values.append(metrics["ssim"])

        row = sanitize_metric_dict(
            {
                "dataset": dataset_name,
                "num_images": len(psnr_values),
                "psnr": sum(psnr_values) / len(psnr_values),
                "ssim": sum(ssim_values) / len(ssim_values),
                "self_ensemble": args.self_ensemble,
                "metric_space": metric_space,
            }
        )
        rows.append(row)

    with (output_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)

    with (output_root / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "num_images", "psnr", "ssim", "self_ensemble", "metric_space"])
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
