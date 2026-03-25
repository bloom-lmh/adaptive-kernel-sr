from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableSparseReconstructionLayer(nn.Module):
    def __init__(
        self,
        scale: int,
        num_support_points: int = 8,
        padding_mode: str = "border",
        align_corners: bool = True,
    ) -> None:
        super().__init__()
        if scale not in {2, 4}:
            raise ValueError(f"Only x2 and x4 are supported, got x{scale}.")
        if num_support_points <= 0:
            raise ValueError("num_support_points must be positive.")
        self.scale = scale
        self.num_support_points = num_support_points
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def normalize_weights(self, weight_logits: torch.Tensor) -> torch.Tensor:
        if weight_logits.dim() != 5:
            raise ValueError("weight_logits must be [B, scale^2, K, H, W].")
        return torch.softmax(weight_logits, dim=2)

    def build_base_grid(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        y_coords = torch.arange(height, device=device, dtype=dtype)
        x_coords = torch.arange(width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")
        return torch.stack([grid_x, grid_y], dim=0).view(1, 1, 1, 2, height, width)

    def normalize_grid(self, coords: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x_coords = coords[:, :, :, 0]
        y_coords = coords[:, :, :, 1]
        if self.align_corners:
            if width > 1:
                x_coords = 2.0 * x_coords / (width - 1) - 1.0
            else:
                x_coords = torch.zeros_like(x_coords)
            if height > 1:
                y_coords = 2.0 * y_coords / (height - 1) - 1.0
            else:
                y_coords = torch.zeros_like(y_coords)
        else:
            x_coords = 2.0 * (x_coords + 0.5) / width - 1.0
            y_coords = 2.0 * (y_coords + 0.5) / height - 1.0
        return torch.stack([x_coords, y_coords], dim=-1)

    def pack_grid(self, normalized_grid: torch.Tensor) -> torch.Tensor:
        batch_size, subpixels, support_points, height, width, _ = normalized_grid.shape
        return normalized_grid.permute(0, 3, 4, 1, 2, 5).reshape(
            batch_size,
            height,
            width * subpixels * support_points,
            2,
        )

    def sample_supports(
        self,
        lr: torch.Tensor,
        normalized_grid: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, channels, height, width = lr.shape
        packed_grid = self.pack_grid(normalized_grid)
        sampled = F.grid_sample(
            lr,
            packed_grid,
            mode="bilinear",
            padding_mode=self.padding_mode,
            align_corners=self.align_corners,
        )
        sampled = sampled.view(
            batch_size,
            channels,
            height,
            width,
            self.scale * self.scale,
            self.num_support_points,
        )
        return sampled.permute(0, 1, 4, 5, 2, 3).contiguous()

    def subpixels_to_image(self, values: torch.Tensor) -> torch.Tensor:
        if values.dim() != 5:
            raise ValueError("values must be [B, C, scale^2, H, W].")
        batch_size, channels, _, height, width = values.shape
        reshaped = values.view(batch_size, channels, self.scale, self.scale, height, width)
        reshaped = reshaped.permute(0, 1, 4, 2, 5, 3).contiguous()
        return reshaped.view(batch_size, channels, height * self.scale, width * self.scale)

    def forward(
        self,
        lr: torch.Tensor,
        sample_offsets: torch.Tensor,
        weight_logits: torch.Tensor | None = None,
        normalized_weights: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size, _, height, width = lr.shape
        expected_shape = (batch_size, self.scale * self.scale, self.num_support_points, 2, height, width)
        if tuple(sample_offsets.shape) != expected_shape:
            raise ValueError(f"sample_offsets must be {expected_shape}, got {tuple(sample_offsets.shape)}.")

        if normalized_weights is None:
            if weight_logits is None:
                raise ValueError("Either weight_logits or normalized_weights must be provided.")
            weights = self.normalize_weights(weight_logits)
        else:
            weights = normalized_weights

        base_grid = self.build_base_grid(height, width, lr.device, lr.dtype)
        sample_coords = base_grid + sample_offsets
        normalized_grid = self.normalize_grid(sample_coords, height=height, width=width)
        sampled_supports = self.sample_supports(lr, normalized_grid)
        subpixel_values = (sampled_supports * weights.unsqueeze(1)).sum(dim=3)
        output = self.subpixels_to_image(subpixel_values)

        if not return_details:
            return output

        details = {
            "weights": weights.permute(0, 2, 1, 3, 4).contiguous(),
            "sample_offsets": sample_offsets,
            "sample_coords": sample_coords,
            "normalized_grid": normalized_grid,
            "support_values": sampled_supports,
            "subpixel_values": subpixel_values,
        }
        return output, details


__all__ = ["DifferentiableSparseReconstructionLayer"]
