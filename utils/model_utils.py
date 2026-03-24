from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, checkpoint_path)


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    strict: bool = True,
    prefer_ema: bool = False,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    use_ema = bool(prefer_ema and isinstance(checkpoint, dict) and checkpoint.get("ema_model") is not None)
    if use_ema:
        model_state = checkpoint["ema_model"]
    else:
        model_state = checkpoint["model"] if "model" in checkpoint else checkpoint
    remap_fn = getattr(model, "remap_checkpoint_state_dict", None)
    if callable(remap_fn):
        model_state = remap_fn(model_state)
    if strict:
        model.load_state_dict(model_state, strict=True)
        checkpoint["loaded_keys"] = list(model_state.keys())
        checkpoint["skipped_keys"] = []
    else:
        current_state = model.state_dict()
        filtered_state: dict[str, Any] = {}
        skipped_keys: list[str] = []
        for key, value in model_state.items():
            if key not in current_state:
                skipped_keys.append(key)
                continue
            if current_state[key].shape != value.shape:
                skipped_keys.append(key)
                continue
            filtered_state[key] = value
        incompatible = model.load_state_dict(filtered_state, strict=False)
        checkpoint["loaded_keys"] = list(filtered_state.keys())
        checkpoint["skipped_keys"] = skipped_keys + list(getattr(incompatible, "missing_keys", []))
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    checkpoint["loaded_from_ema"] = use_ema
    return checkpoint


def export_torchscript(
    model: torch.nn.Module,
    example_input: torch.Tensor,
    output_path: str | Path,
) -> Path:
    export_path = Path(output_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, example_input, strict=False)
        traced.save(str(export_path))
    return export_path


def export_onnx(
    model: torch.nn.Module,
    example_input: torch.Tensor,
    output_path: str | Path,
    opset: int = 17,
    dynamic_axes: bool = True,
) -> Path:
    export_path = Path(output_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dynamic_axis_spec = None
    if dynamic_axes:
        dynamic_axis_spec = {
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height_out", 3: "width_out"},
        }

    with torch.no_grad():
        torch.onnx.export(
            model,
            example_input,
            str(export_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic_axis_spec,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    return export_path


__all__ = [
    "count_parameters",
    "export_onnx",
    "export_torchscript",
    "load_checkpoint",
    "save_checkpoint",
]
