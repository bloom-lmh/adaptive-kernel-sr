from __future__ import annotations

import math

import torch


def _repeat_or_trim(points: torch.Tensor, target_points: int) -> torch.Tensor:
    if points.size(0) == target_points:
        return points
    if points.size(0) > target_points:
        return points[:target_points]

    repeats = math.ceil(target_points / points.size(0))
    expanded = points.repeat(repeats, 1)
    return expanded[:target_points]


def build_sparse_expert_anchor_bank(
    num_support_points: int = 8,
    num_experts: int = 4,
) -> torch.Tensor:
    if num_experts not in {4, 5}:
        raise ValueError(f"ASRF currently supports 4 or 5 experts, got {num_experts}.")
    smooth = torch.tensor(
        [
            [-1.00, -1.00],
            [-1.00, 0.00],
            [0.00, -1.00],
            [0.00, 0.00],
            [1.00, 0.00],
            [0.00, 1.00],
            [1.00, 1.00],
            [1.00, -1.00],
        ],
        dtype=torch.float32,
    )
    horizontal = torch.tensor(
        [
            [-1.50, 0.00],
            [-1.00, 0.10],
            [-0.50, -0.10],
            [0.00, 0.00],
            [0.50, 0.10],
            [1.00, -0.10],
            [1.50, 0.00],
            [0.00, 0.60],
        ],
        dtype=torch.float32,
    )
    vertical = torch.tensor(
        [
            [0.00, -1.50],
            [0.10, -1.00],
            [-0.10, -0.50],
            [0.00, 0.00],
            [0.10, 0.50],
            [-0.10, 1.00],
            [0.00, 1.50],
            [0.60, 0.00],
        ],
        dtype=torch.float32,
    )
    diagonal = torch.tensor(
        [
            [-1.20, -1.20],
            [-0.60, -0.60],
            [0.00, 0.00],
            [0.60, 0.60],
            [1.20, 1.20],
            [-1.00, 1.00],
            [1.00, -1.00],
            [0.50, -0.50],
        ],
        dtype=torch.float32,
    )
    line_art = torch.tensor(
        [
            [-1.60, 0.00],
            [-1.10, 0.05],
            [-0.55, -0.05],
            [0.00, 0.00],
            [0.55, 0.05],
            [1.10, -0.05],
            [1.60, 0.00],
            [0.00, -0.70],
        ],
        dtype=torch.float32,
    )
    banks = [
        _repeat_or_trim(smooth, num_support_points),
        _repeat_or_trim(horizontal, num_support_points),
        _repeat_or_trim(vertical, num_support_points),
        _repeat_or_trim(diagonal, num_support_points),
    ]
    if num_experts >= 5:
        banks.append(_repeat_or_trim(line_art, num_support_points))
    return torch.stack(banks, dim=0)


def build_sparse_expert_weight_bank(
    num_support_points: int = 8,
    num_experts: int = 4,
) -> torch.Tensor:
    if num_experts not in {4, 5}:
        raise ValueError(f"ASRF currently supports 4 or 5 experts, got {num_experts}.")
    smooth = torch.tensor([0.65, 0.85, 0.85, 1.00, 0.85, 0.85, 0.65, 0.60], dtype=torch.float32)
    horizontal = torch.tensor([0.55, 0.80, 0.90, 1.00, 0.90, 0.80, 0.55, 0.45], dtype=torch.float32)
    vertical = torch.tensor([0.55, 0.80, 0.90, 1.00, 0.90, 0.80, 0.55, 0.45], dtype=torch.float32)
    diagonal = torch.tensor([0.60, 0.90, 1.00, 0.90, 0.60, 0.55, 0.55, 0.80], dtype=torch.float32)
    line_art = torch.tensor([0.48, 0.82, 1.05, 1.20, 1.05, 0.82, 0.48, 0.42], dtype=torch.float32)
    banks = [
        _repeat_or_trim(smooth.unsqueeze(1), num_support_points).squeeze(1),
        _repeat_or_trim(horizontal.unsqueeze(1), num_support_points).squeeze(1),
        _repeat_or_trim(vertical.unsqueeze(1), num_support_points).squeeze(1),
        _repeat_or_trim(diagonal.unsqueeze(1), num_support_points).squeeze(1),
    ]
    if num_experts >= 5:
        banks.append(_repeat_or_trim(line_art.unsqueeze(1), num_support_points).squeeze(1))
    weight_bank = torch.stack(banks, dim=0)
    return torch.log(weight_bank.clamp_min(1e-4))


def build_subpixel_base_offsets(scale: int) -> torch.Tensor:
    offsets = (torch.arange(scale, dtype=torch.float32) + 0.5) / scale - 0.5
    subpixel_offsets: list[torch.Tensor] = []
    for offset_y in offsets:
        for offset_x in offsets:
            subpixel_offsets.append(torch.tensor([offset_x.item(), offset_y.item()], dtype=torch.float32))
    return torch.stack(subpixel_offsets, dim=0)


def normalize_direction(direction: torch.Tensor) -> torch.Tensor:
    norm = torch.sqrt((direction * direction).sum(dim=2, keepdim=True).clamp_min(1e-8))
    normalized = direction / norm
    default = torch.zeros_like(normalized)
    default[:, :, 0:1] = 1.0
    mask = (norm > 1e-6).to(direction.dtype)
    return normalized * mask + default * (1.0 - mask)


def apply_support_shape(
    anchor_offsets: torch.Tensor,
    support_scale: torch.Tensor,
    anisotropy: torch.Tensor,
    direction: torch.Tensor,
) -> torch.Tensor:
    major_axis = normalize_direction(direction)
    minor_axis = torch.stack([-major_axis[:, :, 1], major_axis[:, :, 0]], dim=2)
    scale_major = support_scale * (1.0 + anisotropy)
    scale_minor = support_scale / (1.0 + anisotropy).clamp_min(0.5)

    anchor_x = anchor_offsets[:, :, :, 0]
    anchor_y = anchor_offsets[:, :, :, 1]
    transformed_x = (
        anchor_x * scale_major * major_axis[:, :, 0:1]
        + anchor_y * scale_minor * minor_axis[:, :, 0:1]
    )
    transformed_y = (
        anchor_x * scale_major * major_axis[:, :, 1:2]
        + anchor_y * scale_minor * minor_axis[:, :, 1:2]
    )
    return torch.stack([transformed_x, transformed_y], dim=3)


__all__ = [
    "apply_support_shape",
    "build_sparse_expert_anchor_bank",
    "build_sparse_expert_weight_bank",
    "build_subpixel_base_offsets",
    "normalize_direction",
]
