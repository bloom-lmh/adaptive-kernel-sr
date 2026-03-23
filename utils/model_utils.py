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
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(model_state, strict=strict)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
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
