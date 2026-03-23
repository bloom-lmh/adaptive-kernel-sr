from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from models import build_model
from utils import ensure_dir, load_checkpoint, load_config, save_image
from utils.image_utils import list_image_files, load_image, numpy_to_tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize intermediate reconstruction weights and routing maps.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--input", type=str, required=True, help="Input image or directory.")
    parser.add_argument("--output_dir", type=str, default="outputs/visualize", help="Directory to save visualizations.")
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
    parser.add_argument("--max_images", type=int, default=8, help="Maximum number of images to visualize from a directory.")
    parser.add_argument("--overlay_alpha", type=float, default=0.45, help="Heatmap overlay alpha.")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def _normalize_map(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    min_value = float(array.min())
    max_value = float(array.max())
    if max_value - min_value < 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return (array - min_value) / (max_value - min_value)


def _to_heatmap_rgb(array: np.ndarray) -> np.ndarray:
    normalized = (_normalize_map(array) * 255.0).round().astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return heatmap_rgb


def _save_map_bundle(name: str, array: np.ndarray, base_rgb: np.ndarray, output_dir: Path, overlay_alpha: float) -> None:
    heatmap_rgb = _to_heatmap_rgb(array)
    overlay = np.clip((1.0 - overlay_alpha) * base_rgb + overlay_alpha * heatmap_rgb, 0.0, 1.0)
    save_image(_normalize_map(array), output_dir / f"{name}_gray.png")
    save_image(heatmap_rgb, output_dir / f"{name}_heatmap.png")
    save_image(overlay, output_dir / f"{name}_overlay.png")


def _aggregate_weight_strength(weight_tensor: torch.Tensor | None) -> np.ndarray | None:
    if weight_tensor is None:
        return None
    strength = weight_tensor.detach().abs().mean(dim=(1, 2))
    return strength[0].cpu().numpy()


def _aggregate_gate(gate_tensor: torch.Tensor | None) -> np.ndarray | None:
    if gate_tensor is None:
        return None
    gate = gate_tensor.detach().mean(dim=1)
    return gate[0].cpu().numpy()


def _extract_center_kernel(weight_tensor: torch.Tensor | None) -> list[list[float]] | None:
    if weight_tensor is None:
        return None
    tensor = weight_tensor.detach().cpu()
    _, _, subpixels, height, width = tensor.shape
    center_h = height // 2
    center_w = width // 2
    kernel = tensor[0, :, :, center_h, center_w].mean(dim=1).view(4, 4)
    return [[float(value) for value in row] for row in kernel]


def _build_forward_kwargs(config: dict) -> dict:
    return {
        "task_mode": config["model"].get("default_task_mode", None),
        "sr_strength": config["model"].get("sr_strength", None),
        "sharpen_strength": config["model"].get("sharpen_strength", None),
        "denoise_strength": config["model"].get("denoise_strength", None),
        "env_strength": config["model"].get("env_strength", None),
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.ablation_mode:
        config.setdefault("model", {})
        config["model"]["ablation_mode"] = args.ablation_mode
    if args.task_mode:
        config.setdefault("model", {})
        config["model"]["default_task_mode"] = args.task_mode
    if args.sr_strength >= 0:
        config.setdefault("model", {})
        config["model"]["sr_strength"] = args.sr_strength
    if args.sharpen_strength >= 0:
        config.setdefault("model", {})
        config["model"]["sharpen_strength"] = args.sharpen_strength
    if args.denoise_strength >= 0:
        config.setdefault("model", {})
        config["model"]["denoise_strength"] = args.denoise_strength
    if args.env_strength >= 0:
        config.setdefault("model", {})
        config["model"]["env_strength"] = args.env_strength

    device = resolve_device(config.get("device", "auto"))
    output_dir = ensure_dir(args.output_dir)

    model = build_model(config["model"]).to(device)
    load_checkpoint(model, args.checkpoint, strict=True)
    model.eval()

    forward_kwargs = _build_forward_kwargs(config)
    input_path = Path(args.input)
    image_files = list_image_files([input_path]) if input_path.is_dir() else [input_path]
    if not image_files:
        raise FileNotFoundError(f"No images found in {input_path}")

    for image_file in image_files[: max(1, args.max_images)]:
        image = load_image(image_file)
        base_rgb = image.astype(np.float32)
        tensor = numpy_to_tensor(image).unsqueeze(0).to(device)
        restored, details = model(tensor, return_details=True, **forward_kwargs)

        image_output_dir = ensure_dir(output_dir / image_file.stem)
        save_image(base_rgb, image_output_dir / "input_lr.png")
        save_image(restored, image_output_dir / "restored_sr.png")

        maps: dict[str, np.ndarray | None] = {
            "detail_prior": details["detail_prior"][0, 0].detach().cpu().numpy() if details["detail_prior"] is not None else None,
            "denoise_prior": details["denoise_prior"][0, 0].detach().cpu().numpy() if details["denoise_prior"] is not None else None,
            "sr_residual_strength": _aggregate_weight_strength(details["sr_residual_weights"]),
            "sharpen_residual_strength": _aggregate_weight_strength(details["sharpen_residual_weights"]),
            "denoise_residual_strength": _aggregate_weight_strength(details["denoise_residual_weights"]),
            "complexity_prior": _aggregate_gate(details["complexity_prior"]),
            "learned_gate": _aggregate_gate(details["learned_gate"]),
            "blend_map": _aggregate_gate(details["blend_map"]),
        }

        for name, array in maps.items():
            if array is None:
                continue
            _save_map_bundle(name, array, base_rgb, image_output_dir, overlay_alpha=float(args.overlay_alpha))

        report = {
            "input": str(image_file),
            "checkpoint": str(args.checkpoint),
            "ablation_mode": details["ablation_mode"],
            "task_mode": details["task_mode"],
            "environment_stats": details["environment_stats"][0].detach().cpu().tolist() if details["environment_stats"] is not None else None,
            "scene_scores": details["scene_scores"][0].detach().cpu().tolist() if details["scene_scores"] is not None else None,
            "task_coefficients": details["task_coefficients"][0].detach().cpu().tolist() if details["task_coefficients"] is not None else None,
            "environment_gain": details["environment_gain"][0].detach().cpu().tolist() if details["environment_gain"] is not None else None,
            "center_kernels": {
                "fixed": _extract_center_kernel(details["fixed_weights"]),
                "combined": _extract_center_kernel(details["weights"]),
                "sr_residual": _extract_center_kernel(details["sr_residual_weights"]),
                "sharpen_residual": _extract_center_kernel(details["sharpen_residual_weights"]),
                "denoise_residual": _extract_center_kernel(details["denoise_residual_weights"]),
            },
        }
        with (image_output_dir / "visualization_report.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print(f"Saved visualization bundle: {image_output_dir}")


if __name__ == "__main__":
    main()
