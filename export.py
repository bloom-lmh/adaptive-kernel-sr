from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models import build_model
from utils import ensure_dir, export_onnx, export_torchscript, load_checkpoint, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export tunnel adaptive SR models to ONNX and TorchScript.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--output_dir", type=str, default="outputs/export", help="Directory to save exported models.")
    parser.add_argument(
        "--format",
        type=str,
        default="both",
        choices=["onnx", "torchscript", "both"],
        help="Export format.",
    )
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
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.ablation_mode:
        config["model"]["ablation_mode"] = args.ablation_mode
    if args.task_mode:
        config["model"]["default_task_mode"] = args.task_mode

    device = resolve_device(config.get("device", "auto"))
    export_dir = ensure_dir(args.output_dir)

    model = build_model(config["model"]).to(device)
    load_checkpoint(model, args.checkpoint, strict=True)
    model.eval()

    export_cfg = config.get("export", {})
    input_shape = export_cfg.get("input_shape", [1, 3, 64, 64])
    example_input = torch.randn(*input_shape, device=device)

    outputs: dict[str, str] = {}
    if args.format in {"torchscript", "both"}:
        ts_path = export_torchscript(model, example_input, export_dir / "model.ts")
        outputs["torchscript"] = str(ts_path)
    if args.format in {"onnx", "both"}:
        onnx_path = export_onnx(
            model,
            example_input,
            export_dir / "model.onnx",
            opset=int(export_cfg.get("opset", 17)),
            dynamic_axes=bool(export_cfg.get("dynamic_axes", True)),
        )
        outputs["onnx"] = str(onnx_path)

    report = {
        "checkpoint": str(args.checkpoint),
        "ablation_mode": config["model"].get("ablation_mode", "hybrid_router"),
        "task_mode": config["model"].get("default_task_mode", "auto"),
        "device": str(device),
        "input_shape": input_shape,
        "exports": outputs,
    }
    with (export_dir / "export_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
