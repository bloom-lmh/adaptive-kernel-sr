from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from models import build_model
from utils import ensure_dir, load_checkpoint, load_config, save_image, summarize_image_quality, tensor_to_image
from utils.image_utils import list_image_files, load_image, numpy_to_tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize progressive ASRF stage1/stage2 internals and routing maps.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument("--input", type=str, required=True, help="Input image or directory.")
    parser.add_argument("--target", type=str, default="", help="Optional HR image or directory for per-image stage metrics.")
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
    parser.add_argument("--prefer_ema", action="store_true", help="Prefer EMA weights when available.")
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
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _resize_rgb(image: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    height, width = size_hw
    return cv2.resize(image.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)


def _save_map_bundle(name: str, array: np.ndarray, base_rgb: np.ndarray, output_dir: Path, overlay_alpha: float) -> None:
    resized_base = _resize_rgb(base_rgb, array.shape[:2])
    heatmap_rgb = _to_heatmap_rgb(array)
    overlay = np.clip((1.0 - overlay_alpha) * resized_base + overlay_alpha * heatmap_rgb, 0.0, 1.0)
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
    if gate_tensor.ndim == 5:
        gate = gate_tensor.detach().mean(dim=1)
        return gate[0].cpu().numpy()
    if gate_tensor.ndim == 4:
        gate = gate_tensor.detach().mean(dim=1)
        return gate[0].cpu().numpy()
    return None


def _aggregate_offset_magnitude(offset_tensor: torch.Tensor | None) -> np.ndarray | None:
    if offset_tensor is None:
        return None
    magnitude = torch.sqrt(offset_tensor.detach().pow(2).sum(dim=3).clamp_min(1e-8))
    magnitude = magnitude.mean(dim=(1, 2))
    return magnitude[0].cpu().numpy()


def _aggregate_support_map(support_tensor: torch.Tensor | None) -> np.ndarray | None:
    if support_tensor is None:
        return None
    support = support_tensor.detach().mean(dim=(1, 2))
    return support[0].cpu().numpy()


def _aggregate_expert_focus(expert_gates: torch.Tensor | None, expert_index: int | None = None) -> np.ndarray | None:
    if expert_gates is None:
        return None
    gates = expert_gates.detach()
    if expert_index is None:
        focus = gates.max(dim=2).values.mean(dim=1)
    else:
        if expert_index >= gates.size(2):
            return None
        focus = gates[:, :, expert_index].mean(dim=1)
    return focus[0].cpu().numpy()


def _extract_center_sparse_profile(details: dict[str, Any]) -> dict[str, Any] | None:
    expert_gates = details.get("expert_gates")
    sample_offsets = details.get("sample_offsets")
    if not isinstance(expert_gates, torch.Tensor) or not isinstance(sample_offsets, torch.Tensor):
        return None

    expert_gates = expert_gates.detach().cpu()
    sample_offsets = sample_offsets.detach().cpu()
    _, subpixels, _, height, width = expert_gates.shape
    center_h = height // 2
    center_w = width // 2

    center_experts = expert_gates[0, :, :, center_h, center_w].mean(dim=0)
    center_offsets = sample_offsets[0, :, :, :, center_h, center_w].mean(dim=0)
    offset_magnitudes = torch.sqrt(center_offsets.pow(2).sum(dim=1))

    return {
        "expert_distribution": [float(value) for value in center_experts],
        "mean_offsets": [[float(v) for v in row] for row in center_offsets],
        "offset_magnitudes": [float(v) for v in offset_magnitudes],
        "subpixels": int(subpixels),
    }


def _build_forward_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_mode": config["model"].get("default_task_mode", None),
        "sr_strength": config["model"].get("sr_strength", None),
        "sharpen_strength": config["model"].get("sharpen_strength", None),
        "denoise_strength": config["model"].get("denoise_strength", None),
        "env_strength": config["model"].get("env_strength", None),
    }


def _detail_map_array(details: dict[str, Any], key: str) -> np.ndarray | None:
    tensor = details.get(key)
    if not isinstance(tensor, torch.Tensor):
        return None
    if tensor.ndim >= 4:
        return tensor[0, 0].detach().cpu().numpy()
    return None


def _save_stage_visuals(
    stage_name: str,
    details: dict[str, Any] | None,
    base_rgb: np.ndarray,
    output_dir: Path,
    overlay_alpha: float,
) -> dict[str, Any]:
    if not isinstance(details, dict):
        return {"available": False}

    stage_dir = ensure_dir(output_dir / stage_name)
    maps: dict[str, np.ndarray | None] = {
        "detail_prior": _detail_map_array(details, "detail_prior"),
        "denoise_prior": _detail_map_array(details, "denoise_prior"),
        "blend_map": _aggregate_gate(details.get("blend_map")),
        "complexity_prior": _aggregate_gate(details.get("complexity_prior")),
        "learned_gate": _aggregate_gate(details.get("learned_gate")),
        "sparse_gate_hr": _aggregate_gate(details.get("sparse_gate_hr")),
        "offset_magnitude": _aggregate_offset_magnitude(details.get("sample_offsets")),
        "support_scale": _aggregate_support_map(details.get("support_scale")),
        "anisotropy": _aggregate_support_map(details.get("anisotropy")),
        "expert_focus": _aggregate_expert_focus(details.get("expert_gates")),
    }
    expert_gates = details.get("expert_gates")
    if isinstance(expert_gates, torch.Tensor) and expert_gates.size(2) >= 5:
        maps["structure_expert_focus"] = _aggregate_expert_focus(expert_gates, expert_index=4)

    for name, array in maps.items():
        if array is None:
            continue
        _save_map_bundle(name, array, base_rgb, stage_dir, overlay_alpha)

    sparse_profile = _extract_center_sparse_profile(details)
    stage_context = details.get("stage_context")
    serialized_stage_context = None
    if isinstance(stage_context, dict):
        serialized_stage_context = {}
        for key, value in stage_context.items():
            if isinstance(value, torch.Tensor):
                serialized_stage_context[key] = value[0].detach().cpu().tolist()
    report = {
        "available": True,
        "stage_name": stage_name,
        "environment_stats": details.get("environment_stats")[0].detach().cpu().tolist() if isinstance(details.get("environment_stats"), torch.Tensor) else None,
        "scene_scores": details.get("scene_scores")[0].detach().cpu().tolist() if isinstance(details.get("scene_scores"), torch.Tensor) else None,
        "task_coefficients": details.get("task_coefficients")[0].detach().cpu().tolist() if isinstance(details.get("task_coefficients"), torch.Tensor) else None,
        "environment_gain": details.get("environment_gain")[0].detach().cpu().tolist() if isinstance(details.get("environment_gain"), torch.Tensor) else None,
        "stage_context": serialized_stage_context,
        "center_sparse_profile": sparse_profile,
    }
    with (stage_dir / "stage_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return report


def _flatten_stage_report(stage_name: str, report: dict[str, Any]) -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in report.items():
        flattened[f"{stage_name}_{key}"] = value
    return flattened


def _build_progressive_board(
    input_lr: np.ndarray,
    stage1_prediction: np.ndarray | None,
    output_sr: np.ndarray,
) -> np.ndarray:
    final_h, final_w = output_sr.shape[:2]
    panels = [_resize_rgb(input_lr, (final_h, final_w))]
    if stage1_prediction is not None:
        panels.append(_resize_rgb(stage1_prediction, (final_h, final_w)))
    panels.append(output_sr.astype(np.float32))
    return np.concatenate(panels, axis=1)


def _draw_label(image: np.ndarray, label: str) -> np.ndarray:
    labeled = np.clip(image.astype(np.float32), 0.0, 1.0).copy()
    height, width = labeled.shape[:2]
    bar_height = max(24, height // 12)
    labeled[:bar_height, :, :] *= 0.35
    font_scale = max(0.45, min(width, height) / 320.0)
    thickness = max(1, int(round(font_scale)))
    origin = (10, int(bar_height * 0.72))
    cv2.putText(
        labeled,
        label,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (1.0, 1.0, 1.0),
        thickness,
        cv2.LINE_AA,
    )
    return labeled


def _build_progressive_comparison_board(
    input_lr: np.ndarray,
    stage1_prediction: np.ndarray | None,
    output_sr: np.ndarray,
    hr_target: np.ndarray | None,
) -> np.ndarray:
    final_h, final_w = output_sr.shape[:2]
    lr_panel = _draw_label(_resize_rgb(input_lr, (final_h, final_w)), "LR")
    stage1_panel = _draw_label(
        _resize_rgb(stage1_prediction, (final_h, final_w)) if stage1_prediction is not None else np.zeros_like(lr_panel),
        "Stage1",
    )
    stage2_panel = _draw_label(output_sr.astype(np.float32), "Stage2")
    if hr_target is not None:
        hr_panel = _draw_label(_resize_rgb(hr_target, (final_h, final_w)), "HR")
    else:
        hr_panel = _draw_label(np.zeros_like(lr_panel), "HR N/A")
    return np.concatenate([lr_panel, stage1_panel, stage2_panel, hr_panel], axis=1)


def _build_target_lookup(target_path: Path) -> dict[str, Path]:
    if not target_path.exists():
        raise FileNotFoundError(f"Target path not found: {target_path}")
    if target_path.is_file():
        return {target_path.stem: target_path}
    return {path.stem: path for path in list_image_files([target_path])}


def _compute_stage_metrics(
    restored: torch.Tensor,
    details: dict[str, Any],
    hr_tensor: torch.Tensor,
    shave_border: int,
    metric_space: str,
) -> dict[str, float]:
    metrics = {
        "stage1_psnr": float("nan"),
        "stage1_ssim": float("nan"),
        "stage1_lpips": float("nan"),
        "stage2_psnr": float("nan"),
        "stage2_ssim": float("nan"),
        "stage2_lpips": float("nan"),
    }
    stage2_metrics = summarize_image_quality(
        restored,
        hr_tensor,
        shave_border=shave_border,
        data_range=1.0,
        lpips_metric=None,
        metric_space=metric_space,
    )
    metrics["stage2_psnr"] = stage2_metrics["psnr"]
    metrics["stage2_ssim"] = stage2_metrics["ssim"]
    metrics["stage2_lpips"] = stage2_metrics["lpips"]

    stage1_prediction = details.get("stage1_prediction")
    if isinstance(stage1_prediction, torch.Tensor):
        stage1_target = torch.nn.functional.interpolate(
            hr_tensor,
            size=stage1_prediction.shape[-2:],
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)
        stage1_shave = max(0, shave_border // 2)
        stage1_metrics = summarize_image_quality(
            stage1_prediction,
            stage1_target,
            shave_border=stage1_shave,
            data_range=1.0,
            lpips_metric=None,
            metric_space=metric_space,
        )
        metrics["stage1_psnr"] = stage1_metrics["psnr"]
        metrics["stage1_ssim"] = stage1_metrics["ssim"]
        metrics["stage1_lpips"] = stage1_metrics["lpips"]
    return metrics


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
    load_checkpoint(model, args.checkpoint, strict=True, prefer_ema=args.prefer_ema)
    model.eval()

    forward_kwargs = _build_forward_kwargs(config)
    input_path = Path(args.input)
    image_files = list_image_files([input_path]) if input_path.is_dir() else [input_path]
    if not image_files:
        raise FileNotFoundError(f"No images found in {input_path}")
    target_lookup: dict[str, Path] = {}
    if args.target:
        target_lookup = _build_target_lookup(Path(args.target))
    shave_border = int(config.get("eval", {}).get("shave_border", config.get("data", {}).get("scale", 0)))
    metric_space = str(config.get("eval", {}).get("metric_space", "y")).lower()

    for image_file in image_files[: max(1, args.max_images)]:
        image = load_image(image_file).astype(np.float32)
        tensor = numpy_to_tensor(image).unsqueeze(0).to(device)
        restored, details = model(tensor, return_details=True, **forward_kwargs)

        image_output_dir = ensure_dir(output_dir / image_file.stem)
        restored_rgb = tensor_to_image(restored)
        save_image(image, image_output_dir / "input_lr.png")
        save_image(restored_rgb, image_output_dir / "restored_sr.png")

        stage1_prediction_tensor = details.get("stage1_prediction")
        stage1_rgb = tensor_to_image(stage1_prediction_tensor) if isinstance(stage1_prediction_tensor, torch.Tensor) else None
        if stage1_rgb is not None:
            save_image(stage1_rgb, image_output_dir / "stage1_prediction.png")

        if bool(details.get("progressive", False)):
            board = _build_progressive_board(image, stage1_rgb, restored_rgb)
            save_image(board, image_output_dir / "stage_progression_board.png")
            comparison_board = _build_progressive_comparison_board(
                image,
                stage1_rgb,
                restored_rgb,
                None,
            )
            save_image(comparison_board, image_output_dir / "stage_comparison_board.png")

        top_level_maps: dict[str, np.ndarray | None] = {
            "final_blend_map": _aggregate_gate(details.get("blend_map")),
            "final_complexity_prior": _aggregate_gate(details.get("complexity_prior")),
            "final_learned_gate": _aggregate_gate(details.get("learned_gate")),
        }
        for name, array in top_level_maps.items():
            if array is None:
                continue
            _save_map_bundle(name, array, image, image_output_dir, overlay_alpha=float(args.overlay_alpha))

        stage1_report = _save_stage_visuals(
            "stage1",
            details.get("stage1_details") if bool(details.get("progressive", False)) else details,
            image,
            image_output_dir,
            overlay_alpha=float(args.overlay_alpha),
        )
        stage2_base = stage1_rgb if stage1_rgb is not None else image
        stage2_details = details.get("stage2_details") if bool(details.get("progressive", False)) else details
        stage2_report = _save_stage_visuals(
            "stage2" if bool(details.get("progressive", False)) else "single_stage",
            stage2_details,
            stage2_base,
            image_output_dir,
            overlay_alpha=float(args.overlay_alpha),
        )
        stage_metric_report = {
            "stage1_psnr": float("nan"),
            "stage1_ssim": float("nan"),
            "stage1_lpips": float("nan"),
            "stage2_psnr": float("nan"),
            "stage2_ssim": float("nan"),
            "stage2_lpips": float("nan"),
        }
        if target_lookup:
            target_path = target_lookup.get(image_file.stem)
            if target_path is not None:
                hr_image = load_image(target_path).astype(np.float32)
                hr_tensor = numpy_to_tensor(hr_image).unsqueeze(0).to(device)
                stage_metric_report = _compute_stage_metrics(
                    restored,
                    details,
                    hr_tensor,
                    shave_border=shave_border,
                    metric_space=metric_space,
                )
                comparison_board = _build_progressive_comparison_board(
                    image,
                    stage1_rgb,
                    restored_rgb,
                    hr_image,
                )
                save_image(comparison_board, image_output_dir / "stage_comparison_board.png")

        report = {
            "input": str(image_file),
            "checkpoint": str(args.checkpoint),
            "progressive": bool(details.get("progressive", False)),
            "share_stage_weights": bool(details.get("share_stage_weights", False)),
            "task_mode": details.get("task_mode"),
            "active_mode": details.get("active_mode"),
            "metric_space": metric_space,
            "shave_border": shave_border,
            "stage1_report": stage1_report,
            "stage2_report": stage2_report,
        }
        report.update(_flatten_stage_report("stage1", stage1_report))
        report.update(_flatten_stage_report("stage2", stage2_report))
        report.update(stage_metric_report)
        with (image_output_dir / "visualization_report.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print(f"Saved visualization bundle: {image_output_dir}")


if __name__ == "__main__":
    main()
