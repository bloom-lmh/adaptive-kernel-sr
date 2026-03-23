from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableBicubicReconstructionLayer(nn.Module):
    def __init__(self, scale: int, cubic_a: float = -0.75, padding_mode: str = "reflect") -> None:
        super().__init__()
        if scale not in {2, 4}:
            raise ValueError(f"Only x2 and x4 are supported, got x{scale}.")
        self.scale = scale
        self.padding_mode = padding_mode
        self.cubic_a = cubic_a
        fixed_bank = self._build_fixed_weight_bank(scale=scale, cubic_a=cubic_a)
        self.register_buffer("fixed_weight_bank", fixed_bank, persistent=False)

    @staticmethod
    def cubic_kernel(x: torch.Tensor, cubic_a: float) -> torch.Tensor:
        abs_x = x.abs()
        abs_x2 = abs_x * abs_x
        abs_x3 = abs_x2 * abs_x
        mask1 = (abs_x <= 1).to(x.dtype)
        mask2 = ((abs_x > 1) & (abs_x < 2)).to(x.dtype)
        part1 = ((cubic_a + 2.0) * abs_x3 - (cubic_a + 3.0) * abs_x2 + 1.0) * mask1
        part2 = (
            cubic_a * abs_x3
            - 5.0 * cubic_a * abs_x2
            + 8.0 * cubic_a * abs_x
            - 4.0 * cubic_a
        ) * mask2
        return part1 + part2

    @classmethod
    def _build_fixed_weight_bank(cls, scale: int, cubic_a: float) -> torch.Tensor:
        offsets = (torch.arange(scale, dtype=torch.float32) + 0.5) / scale - 0.5
        neighbor_offsets = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=torch.float32)
        kernels: list[torch.Tensor] = []
        for offset_y in offsets:
            weight_y = cls.cubic_kernel(offset_y - neighbor_offsets, cubic_a=cubic_a)
            for offset_x in offsets:
                weight_x = cls.cubic_kernel(offset_x - neighbor_offsets, cubic_a=cubic_a)
                kernel_2d = torch.outer(weight_y, weight_x).reshape(-1)
                kernel_2d = kernel_2d / kernel_2d.sum().clamp_min(1e-8)
                kernels.append(kernel_2d)
        bank = torch.stack(kernels, dim=0).transpose(0, 1).contiguous()
        return bank

    def get_fixed_weights(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        bank = self.fixed_weight_bank.to(device=device, dtype=dtype)
        return bank.view(1, 16, self.scale * self.scale, 1, 1).expand(batch_size, -1, -1, height, width)

    def normalize_adaptive_logits(self, adaptive_logits: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = adaptive_logits.shape
        expected_channels = 16 * self.scale * self.scale
        if channels != expected_channels:
            raise ValueError(f"Expected {expected_channels} adaptive channels, got {channels}.")
        adaptive_logits = adaptive_logits.view(batch_size, 16, self.scale * self.scale, height, width)
        return torch.softmax(adaptive_logits, dim=1)

    def renormalize_weights(self, adaptive_weights: torch.Tensor) -> torch.Tensor:
        if adaptive_weights.dim() != 5:
            raise ValueError("Adaptive weights must be shaped as [B, 16, scale^2, H, W].")
        return adaptive_weights / adaptive_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def prepare_blend_map(self, blend_map: torch.Tensor, height: int, width: int) -> torch.Tensor:
        if blend_map.dim() == 4:
            blend_map = blend_map.unsqueeze(1)
        if blend_map.dim() != 5:
            raise ValueError("Blend map must be [B, scale^2, H, W] or [B, 1, scale^2, H, W].")
        if blend_map.size(2) != self.scale * self.scale:
            raise ValueError("Blend map subpixel dimension does not match the current scale.")
        if blend_map.size(-2) != height or blend_map.size(-1) != width:
            raise ValueError("Blend map spatial size must match the LR input size.")
        return blend_map.clamp(0.0, 1.0)

    def extract_patches(self, lr: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = lr.shape
        padded = F.pad(lr, (1, 2, 1, 2), mode=self.padding_mode)
        patches = F.unfold(padded, kernel_size=4, stride=1)
        return patches.view(batch_size, channels, 16, height, width)

    def reconstruct_from_weights(self, lr: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = lr.shape
        patches = self.extract_patches(lr)
        weighted = torch.einsum("bcnhw,bnshw->bcshw", patches, weights)
        weighted = weighted.view(batch_size, channels, self.scale, self.scale, height, width)
        weighted = weighted.permute(0, 1, 4, 2, 5, 3).contiguous()
        return weighted.view(batch_size, channels, height * self.scale, width * self.scale)

    def forward(
        self,
        lr: torch.Tensor,
        adaptive_logits: torch.Tensor | None = None,
        adaptive_weights: torch.Tensor | None = None,
        precomputed_weights: torch.Tensor | None = None,
        mode: str = "learned_weight",
        blend_map: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | str | None]]:
        batch_size, _, height, width = lr.shape
        fixed_weights = self.get_fixed_weights(batch_size, height, width, lr.device, lr.dtype)

        normalized_weights: torch.Tensor | None = None
        learned_weights: torch.Tensor | None = None
        if adaptive_logits is not None:
            normalized_weights = self.normalize_adaptive_logits(adaptive_logits)
        elif adaptive_weights is not None:
            normalized_weights = self.renormalize_weights(adaptive_weights)
        elif precomputed_weights is not None:
            learned_weights = precomputed_weights

        if mode == "fixed_bicubic":
            weights = fixed_weights
        elif mode == "learned_weight":
            if learned_weights is not None:
                weights = learned_weights
            else:
                if normalized_weights is None:
                    raise ValueError("learned_weight mode requires adaptive logits, adaptive weights, or precomputed weights.")
                weights = normalized_weights
        elif mode == "hybrid":
            if learned_weights is None and normalized_weights is None:
                raise ValueError("hybrid mode requires adaptive logits, adaptive weights, or precomputed weights.")
            if blend_map is None:
                raise ValueError("hybrid mode requires a blend map.")
            blend = self.prepare_blend_map(blend_map, height, width)
            adaptive_component = learned_weights if learned_weights is not None else normalized_weights
            assert adaptive_component is not None
            weights = blend * adaptive_component + (1.0 - blend) * fixed_weights
        else:
            raise ValueError(f"Unsupported reconstruction mode: {mode}")

        output = self.reconstruct_from_weights(lr, weights)
        if not return_details:
            return output

        details: dict[str, torch.Tensor | str | None] = {
            "mode": mode,
            "fixed_weights": fixed_weights,
            "adaptive_weights": learned_weights if learned_weights is not None else normalized_weights,
            "weights": weights,
            "blend_map": blend_map if blend_map is not None else None,
        }
        return output, details


__all__ = ["DifferentiableBicubicReconstructionLayer"]
