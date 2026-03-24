from __future__ import annotations

from collections.abc import Callable

import torch


def apply_x8_transform(tensor: torch.Tensor, op: int) -> torch.Tensor:
    if op == 0:
        return tensor
    if op == 1:
        return torch.flip(tensor, dims=[3])
    if op == 2:
        return torch.flip(tensor, dims=[2])
    if op == 3:
        return torch.flip(tensor, dims=[2, 3])
    if op == 4:
        return tensor.transpose(2, 3)
    if op == 5:
        return torch.flip(tensor.transpose(2, 3), dims=[3])
    if op == 6:
        return torch.flip(tensor.transpose(2, 3), dims=[2])
    if op == 7:
        return torch.flip(tensor.transpose(2, 3), dims=[2, 3])
    raise ValueError(f"Unsupported x8 transform op: {op}")


def invert_x8_transform(tensor: torch.Tensor, op: int) -> torch.Tensor:
    if op == 0:
        return tensor
    if op == 1:
        return torch.flip(tensor, dims=[3])
    if op == 2:
        return torch.flip(tensor, dims=[2])
    if op == 3:
        return torch.flip(tensor, dims=[2, 3])
    if op == 4:
        return tensor.transpose(2, 3)
    if op == 5:
        return torch.flip(tensor, dims=[3]).transpose(2, 3)
    if op == 6:
        return torch.flip(tensor, dims=[2]).transpose(2, 3)
    if op == 7:
        return torch.flip(tensor, dims=[2, 3]).transpose(2, 3)
    raise ValueError(f"Unsupported x8 transform op: {op}")


@torch.no_grad()
def forward_x8_self_ensemble(
    image: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    predictions: list[torch.Tensor] = []
    for op in range(8):
        augmented = apply_x8_transform(image, op)
        prediction = forward_fn(augmented)
        predictions.append(invert_x8_transform(prediction, op))
    return torch.stack(predictions, dim=0).mean(dim=0)


__all__ = [
    "apply_x8_transform",
    "forward_x8_self_ensemble",
    "invert_x8_transform",
]
