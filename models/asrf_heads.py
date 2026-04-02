from __future__ import annotations

import torch
import torch.nn as nn


class AdaptiveSparseKernelHead(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        scale: int,
        num_support_points: int = 8,
        num_experts: int = 4,
        cond_dim: int | None = None,
        max_offset: float = 0.75,
        base_support_scale: float = 1.1,
    ) -> None:
        super().__init__()
        if scale not in {2, 4}:
            raise ValueError(f"Only x2 and x4 are supported, got x{scale}.")
        if num_support_points <= 0:
            raise ValueError("num_support_points must be positive.")
        if num_experts <= 0:
            raise ValueError("num_experts must be positive.")

        self.scale = scale
        self.subpixel_channels = scale * scale
        self.num_support_points = num_support_points
        self.num_experts = num_experts
        self.max_offset = max_offset
        self.base_support_scale = base_support_scale

        hidden_channels = max(24, feat_channels // 2)
        self.body = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        self.offset_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_support_points * 2,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.weight_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_support_points,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.expert_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_experts,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.support_scale_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.anisotropy_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.direction_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.sparse_gate_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.env_proj = nn.Linear(cond_dim, hidden_channels * 2) if cond_dim is not None else None

    def forward(
        self,
        features: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.body(features)
        if self.env_proj is not None and env_embedding is not None:
            gamma, beta = self.env_proj(env_embedding).chunk(2, dim=1)
            gamma = 0.15 * torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)
            beta = 0.05 * torch.tanh(beta).unsqueeze(-1).unsqueeze(-1)
            hidden = hidden * (1.0 + gamma) + beta

        batch_size, _, height, width = hidden.shape
        offset_residual = self.max_offset * torch.tanh(self.offset_head(hidden))
        offset_residual = offset_residual.view(
            batch_size,
            self.subpixel_channels,
            self.num_support_points,
            2,
            height,
            width,
        )
        weight_logits = self.weight_head(hidden).view(
            batch_size,
            self.subpixel_channels,
            self.num_support_points,
            height,
            width,
        )
        expert_logits = self.expert_head(hidden).view(
            batch_size,
            self.subpixel_channels,
            self.num_experts,
            height,
            width,
        )
        support_scale = self.base_support_scale + 1.4 * torch.sigmoid(self.support_scale_head(hidden))
        support_scale = support_scale.view(batch_size, self.subpixel_channels, 1, height, width)
        anisotropy = 0.9 * torch.sigmoid(self.anisotropy_head(hidden))
        anisotropy = anisotropy.view(batch_size, self.subpixel_channels, 1, height, width)
        direction = torch.tanh(self.direction_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            2,
            height,
            width,
        )
        sparse_gate = torch.sigmoid(self.sparse_gate_head(hidden))

        return {
            "offset_residual": offset_residual,
            "weight_logits": weight_logits,
            "expert_logits": expert_logits,
            "support_scale": support_scale,
            "anisotropy": anisotropy,
            "direction": direction,
            "sparse_gate": sparse_gate,
        }


class StructureAwareSparseAdapter(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        scale: int,
        num_support_points: int = 8,
        num_experts: int = 4,
        hidden_channels: int = 24,
        cond_dim: int | None = None,
    ) -> None:
        super().__init__()
        if scale not in {2, 4}:
            raise ValueError(f"Only x2 and x4 are supported, got x{scale}.")
        self.subpixel_channels = scale * scale
        self.num_support_points = num_support_points
        self.num_experts = num_experts
        hidden_channels = max(12, int(hidden_channels))

        prior_channels = 7  # detail, denoise, 4 directional priors, structure focus
        self.feature_proj = nn.Conv2d(feat_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.prior_proj = nn.Conv2d(prior_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.body = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        self.expert_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_experts,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.weight_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_support_points,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.sparse_gate_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.env_proj = nn.Linear(cond_dim, hidden_channels * 2) if cond_dim is not None else None

    def forward(
        self,
        features: torch.Tensor,
        detail_prior: torch.Tensor,
        denoise_prior: torch.Tensor,
        directional_priors: torch.Tensor,
        structure_focus: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prior_tensor = torch.cat([detail_prior, denoise_prior, directional_priors, structure_focus], dim=1)
        feature_hidden = self.feature_proj(features)
        prior_hidden = self.prior_proj(prior_tensor)
        hidden = self.body(torch.cat([feature_hidden, prior_hidden], dim=1))

        if self.env_proj is not None and env_embedding is not None:
            gamma, beta = self.env_proj(env_embedding).chunk(2, dim=1)
            gamma = 0.10 * torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)
            beta = 0.04 * torch.tanh(beta).unsqueeze(-1).unsqueeze(-1)
            hidden = hidden * (1.0 + gamma) + beta

        batch_size, _, height, width = hidden.shape
        structure_mask = structure_focus.clamp(0.0, 1.0)
        expert_logit_residual = torch.tanh(self.expert_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            self.num_experts,
            height,
            width,
        )
        weight_logit_residual = torch.tanh(self.weight_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            self.num_support_points,
            height,
            width,
        )
        sparse_gate_residual = torch.tanh(self.sparse_gate_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            height,
            width,
        )
        return {
            "expert_logit_residual": expert_logit_residual * structure_mask.unsqueeze(1),
            "weight_logit_residual": weight_logit_residual * structure_mask.unsqueeze(1),
            "sparse_gate_residual": sparse_gate_residual * structure_mask,
        }


class ResidualSparseRefiner(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        scale: int,
        num_support_points: int = 8,
        num_experts: int = 4,
        hidden_channels: int = 24,
        cond_dim: int | None = None,
        max_offset_delta: float = 0.18,
    ) -> None:
        super().__init__()
        if scale not in {2, 4}:
            raise ValueError(f"Only x2 and x4 are supported, got x{scale}.")
        self.subpixel_channels = scale * scale
        self.num_support_points = num_support_points
        self.num_experts = num_experts
        self.max_offset_delta = float(max_offset_delta)
        hidden_channels = max(12, int(hidden_channels))

        prior_channels = 7  # detail, denoise, 4 directional priors, structure focus
        self.feature_proj = nn.Conv2d(feat_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.prior_proj = nn.Conv2d(prior_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.body = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        self.expert_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_experts,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.weight_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_support_points,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.offset_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_support_points * 2,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.sparse_gate_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.residual_mix_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.env_proj = nn.Linear(cond_dim, hidden_channels * 2) if cond_dim is not None else None

    def forward(
        self,
        features: torch.Tensor,
        detail_prior: torch.Tensor,
        denoise_prior: torch.Tensor,
        directional_priors: torch.Tensor,
        structure_focus: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prior_tensor = torch.cat([detail_prior, denoise_prior, directional_priors, structure_focus], dim=1)
        feature_hidden = self.feature_proj(features)
        prior_hidden = self.prior_proj(prior_tensor)
        hidden = self.body(torch.cat([feature_hidden, prior_hidden], dim=1))

        if self.env_proj is not None and env_embedding is not None:
            gamma, beta = self.env_proj(env_embedding).chunk(2, dim=1)
            gamma = 0.10 * torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)
            beta = 0.04 * torch.tanh(beta).unsqueeze(-1).unsqueeze(-1)
            hidden = hidden * (1.0 + gamma) + beta

        batch_size, _, height, width = hidden.shape
        structure_mask = structure_focus.clamp(0.0, 1.0)
        expert_logit_residual = torch.tanh(self.expert_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            self.num_experts,
            height,
            width,
        )
        weight_logit_residual = torch.tanh(self.weight_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            self.num_support_points,
            height,
            width,
        )
        offset_residual = (self.max_offset_delta * torch.tanh(self.offset_head(hidden))).view(
            batch_size,
            self.subpixel_channels,
            self.num_support_points,
            2,
            height,
            width,
        )
        sparse_gate_residual = torch.tanh(self.sparse_gate_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            height,
            width,
        )
        residual_mix = torch.sigmoid(self.residual_mix_head(hidden)).view(
            batch_size,
            self.subpixel_channels,
            height,
            width,
        )
        return {
            "expert_logit_residual": expert_logit_residual * structure_mask.unsqueeze(1),
            "weight_logit_residual": weight_logit_residual * structure_mask.unsqueeze(1),
            "offset_residual": offset_residual * structure_mask.unsqueeze(1).unsqueeze(2),
            "sparse_gate_residual": sparse_gate_residual * structure_mask,
            "residual_mix": residual_mix * structure_mask,
        }


__all__ = ["AdaptiveSparseKernelHead", "StructureAwareSparseAdapter", "ResidualSparseRefiner"]
