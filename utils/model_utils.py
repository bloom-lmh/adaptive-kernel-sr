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


def select_checkpoint_model_state(
    model: torch.nn.Module,
    checkpoint: dict[str, Any] | dict[str, torch.Tensor],
    prefer_ema: bool = False,
) -> tuple[dict[str, torch.Tensor], bool]:
    use_ema = bool(prefer_ema and isinstance(checkpoint, dict) and checkpoint.get("ema_model") is not None)
    if use_ema:
        model_state = checkpoint["ema_model"]
    else:
        model_state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    remap_fn = getattr(model, "remap_checkpoint_state_dict", None)
    if callable(remap_fn):
        model_state = remap_fn(model_state)
    return model_state, use_ema


def make_compatible_checkpoint_state(
    model: torch.nn.Module,
    checkpoint: dict[str, Any] | dict[str, torch.Tensor],
    prefer_ema: bool = False,
) -> tuple[dict[str, torch.Tensor], list[str], list[str], bool]:
    current_state = model.state_dict()
    selected_state, used_ema = select_checkpoint_model_state(model, checkpoint, prefer_ema=prefer_ema)
    compatible_state = {key: value.detach().clone() for key, value in current_state.items()}
    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    for key, value in selected_state.items():
        if key not in current_state:
            skipped_keys.append(key)
            continue
        if current_state[key].shape != value.shape:
            skipped_keys.append(key)
            continue
        target = current_state[key]
        compatible_state[key] = value.detach().to(device=target.device, dtype=target.dtype).clone()
        loaded_keys.append(key)
    missing_keys = [key for key in current_state.keys() if key not in loaded_keys]
    return compatible_state, loaded_keys, skipped_keys + missing_keys, used_ema


def blend_compatible_states(
    state_dicts: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    if not state_dicts:
        raise ValueError("At least one state dict is required for blending.")
    if weights is None:
        weights = [1.0 / len(state_dicts)] * len(state_dicts)
    if len(weights) != len(state_dicts):
        raise ValueError("Number of weights must match number of state dicts.")
    weight_sum = float(sum(weights))
    if weight_sum <= 0:
        raise ValueError("Checkpoint soup weights must sum to a positive value.")
    normalized_weights = [float(weight) / weight_sum for weight in weights]

    reference_keys = list(state_dicts[0].keys())
    blended_state: dict[str, torch.Tensor] = {}
    for key in reference_keys:
        tensors = [state[key] for state in state_dicts]
        first = tensors[0]
        if torch.is_floating_point(first) or first.is_complex():
            accumulator = torch.zeros_like(first)
            for weight, tensor in zip(normalized_weights, tensors):
                accumulator = accumulator + tensor * weight
            blended_state[key] = accumulator
        else:
            blended_state[key] = first.clone()
    return blended_state


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    strict: bool = True,
    prefer_ema: bool = False,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_state, use_ema = select_checkpoint_model_state(model, checkpoint, prefer_ema=prefer_ema)
    if strict:
        model.load_state_dict(model_state, strict=True)
        checkpoint["loaded_keys"] = list(model_state.keys())
        checkpoint["skipped_keys"] = []
    else:
        compatible_state, loaded_keys, skipped_keys, _ = make_compatible_checkpoint_state(
            model,
            checkpoint,
            prefer_ema=prefer_ema,
        )
        filtered_state = {key: compatible_state[key] for key in loaded_keys}
        incompatible = model.load_state_dict(filtered_state, strict=False)
        checkpoint["loaded_keys"] = list(loaded_keys)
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
    "blend_compatible_states",
    "count_parameters",
    "export_onnx",
    "export_torchscript",
    "load_checkpoint",
    "make_compatible_checkpoint_state",
    "save_checkpoint",
    "select_checkpoint_model_state",
]
