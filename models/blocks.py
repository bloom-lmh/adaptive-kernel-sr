from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    if x.size(1) == 1:
        return x
    weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (x[:, :3] * weights).sum(dim=1, keepdim=True)


def _normalize_map(x: torch.Tensor) -> torch.Tensor:
    min_value = x.amin(dim=(2, 3), keepdim=True)
    max_value = x.amax(dim=(2, 3), keepdim=True)
    return (x - min_value) / (max_value - min_value + 1e-6)


def estimate_environment_stats(x: torch.Tensor) -> torch.Tensor:
    luma = rgb_to_luma(x)
    brightness = luma.mean(dim=(2, 3))
    contrast = luma.std(dim=(2, 3), unbiased=False)
    local_mean = F.avg_pool2d(luma, kernel_size=3, stride=1, padding=1)
    noise = (luma - local_mean).abs().mean(dim=(2, 3))
    return torch.cat([brightness, contrast, noise], dim=1)


def estimate_scene_scores(x: torch.Tensor) -> torch.Tensor:
    stats = estimate_environment_stats(x)
    brightness = stats[:, 0:1]
    contrast = stats[:, 1:2]
    noise = stats[:, 2:3]

    darkness = ((0.45 - brightness) / 0.45).clamp(0.0, 1.0)
    low_contrast = ((0.12 - contrast) / 0.12).clamp(0.0, 1.0)
    noise_score = (noise / 0.08).clamp(0.0, 1.0)
    highlight = ((brightness - 0.75) / 0.25).clamp(0.0, 1.0)
    return torch.cat([darkness, low_contrast, noise_score, highlight], dim=1)


def build_task_priors(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    luma = rgb_to_luma(x)
    sobel_x = x.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]).view(1, 1, 3, 3) / 8.0
    sobel_y = x.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3) / 8.0
    grad_x = F.conv2d(luma, sobel_x, padding=1)
    grad_y = F.conv2d(luma, sobel_y, padding=1)
    detail_prior = _normalize_map(torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6))

    local_mean = F.avg_pool2d(luma, kernel_size=3, stride=1, padding=1)
    local_var = F.avg_pool2d((luma - local_mean).pow(2), kernel_size=5, stride=1, padding=2)
    noise_prior = _normalize_map((luma - local_mean).abs() + local_var.sqrt())
    flat_prior = (1.0 - detail_prior).clamp(0.0, 1.0)
    return detail_prior, flat_prior, noise_prior


def estimate_directional_priors(x: torch.Tensor) -> torch.Tensor:
    luma = rgb_to_luma(x)
    sobel_x = x.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]).view(1, 1, 3, 3) / 8.0
    sobel_y = x.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3) / 8.0
    grad_x = F.conv2d(luma, sobel_x, padding=1)
    grad_y = F.conv2d(luma, sobel_y, padding=1)

    horizontal = grad_y.abs()
    vertical = grad_x.abs()
    diagonal_main = ((grad_x + grad_y) * 0.70710678).abs()
    diagonal_anti = ((grad_x - grad_y) * 0.70710678).abs()

    directional = torch.cat([horizontal, vertical, diagonal_main, diagonal_anti], dim=1)
    magnitude = directional.sum(dim=1, keepdim=True)
    normalized = directional / magnitude.clamp_min(1e-6)
    detail_strength = _normalize_map(magnitude)
    uniform = torch.full_like(normalized, 0.25)
    return detail_strength * normalized + (1.0 - detail_strength) * uniform


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=True,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.fc(self.pool(x))
        return x * weights


class ResidualFeatureBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(channels, channels)
        self.conv2 = DepthwiseSeparableConv(channels, channels)
        self.channel_gate = SqueezeExcite(channels)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.activation(self.conv1(x))
        out = self.conv2(out)
        out = self.channel_gate(out)
        return residual + 0.1 * out


class FeatureDistillationBlock(nn.Module):
    def __init__(self, channels: int, distillation_rate: float = 0.5) -> None:
        super().__init__()
        distilled_channels = max(8, int(channels * distillation_rate))
        remaining_channels = channels - distilled_channels
        if remaining_channels <= 0:
            raise ValueError("distillation_rate is too large for the current channel count.")

        self.distilled_channels = distilled_channels
        self.remaining_channels = remaining_channels
        self.activation = nn.GELU()

        self.stage1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.stage2 = nn.Conv2d(remaining_channels, channels, kernel_size=3, stride=1, padding=1)
        self.stage3 = nn.Conv2d(remaining_channels, channels, kernel_size=3, stride=1, padding=1)
        self.stage4 = nn.Conv2d(remaining_channels, distilled_channels, kernel_size=3, stride=1, padding=1)

        fusion_channels = distilled_channels * 4
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.GELU(),
            SqueezeExcite(channels, reduction=8),
        )

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        distilled, remaining = torch.split(
            x,
            [self.distilled_channels, self.remaining_channels],
            dim=1,
        )
        return distilled, remaining

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        stage1 = self.activation(self.stage1(x))
        distilled1, remaining = self._split(stage1)

        stage2 = self.activation(self.stage2(remaining))
        distilled2, remaining = self._split(stage2)

        stage3 = self.activation(self.stage3(remaining))
        distilled3, remaining = self._split(stage3)

        distilled4 = self.stage4(remaining)
        fused = self.fusion(torch.cat([distilled1, distilled2, distilled3, distilled4], dim=1))
        return residual + 0.2 * fused


class StatisticalEnvironmentEncoder(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dim or max(embedding_dim, 16)
        self.encoder = nn.Sequential(
            nn.Linear(3, hidden),
            nn.GELU(),
            nn.Linear(hidden, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stats = estimate_environment_stats(x)
        embedding = self.encoder(stats)
        return embedding, stats


class TaskResidualWeightHead(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        weight_channels: int,
        residual_scale: float = 0.1,
        cond_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.weight_channels = weight_channels
        self.residual_scale = residual_scale
        self.body = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_channels, weight_channels, kernel_size=1, stride=1, padding=0),
        )
        self.env_proj = nn.Linear(cond_dim, weight_channels * 2) if cond_dim is not None else None

    def forward(
        self,
        features: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
        scale: int = 4,
        guidance: torch.Tensor | None = None,
        directional_priors: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_logits = self.body(features)
        modulated_logits = raw_logits

        if self.env_proj is not None and env_embedding is not None:
            gamma, beta = self.env_proj(env_embedding).chunk(2, dim=1)
            gamma = 0.25 * torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)
            beta = 0.05 * torch.tanh(beta).unsqueeze(-1).unsqueeze(-1)
            modulated_logits = raw_logits * (1.0 + gamma) + beta

        batch_size, _, height, width = modulated_logits.shape
        residual = torch.tanh(modulated_logits) * self.residual_scale
        residual = residual.view(batch_size, 16, scale * scale, height, width)
        residual = residual - residual.mean(dim=1, keepdim=True)
        return raw_logits, residual


class BasisResidualWeightHead(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        weight_channels: int,
        num_bases: int = 10,
        residual_scale: float = 0.1,
        cond_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.weight_channels = weight_channels
        self.num_bases = num_bases
        self.residual_scale = residual_scale

        hidden_channels = max(feat_channels // 2, 24)
        self.body = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        self.coeff_head = nn.Conv2d(hidden_channels, weight_channels // 16 * num_bases, kernel_size=1, stride=1, padding=0)
        self.amplitude_head = nn.Sequential(
            nn.Conv2d(hidden_channels, weight_channels // 16, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )
        self.env_proj = nn.Linear(cond_dim, (weight_channels // 16) * num_bases * 2) if cond_dim is not None else None

        self.basis_bank = nn.Parameter(torch.empty(num_bases, 16))
        nn.init.normal_(self.basis_bank, mean=0.0, std=0.12)

    def _normalized_basis(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        basis = self.basis_bank.to(device=device, dtype=dtype)
        basis = basis - basis.mean(dim=1, keepdim=True)
        basis = basis / basis.abs().sum(dim=1, keepdim=True).clamp_min(1.0)
        return basis

    def forward(
        self,
        features: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
        scale: int = 4,
        guidance: torch.Tensor | None = None,
        directional_priors: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(features)
        coeff_logits = self.coeff_head(hidden)
        amplitude = self.amplitude_head(hidden)

        batch_size, _, height, width = coeff_logits.shape
        coeff_logits = coeff_logits.view(batch_size, self.num_bases, scale * scale, height, width)

        if self.env_proj is not None and env_embedding is not None:
            gamma, beta = self.env_proj(env_embedding).chunk(2, dim=1)
            gamma = 0.2 * torch.tanh(gamma).view(batch_size, self.num_bases, scale * scale, 1, 1)
            beta = 0.05 * torch.tanh(beta).view(batch_size, self.num_bases, scale * scale, 1, 1)
            coeff_logits = coeff_logits * (1.0 + gamma) + beta

        coefficients = torch.tanh(coeff_logits)
        basis = self._normalized_basis(features.device, features.dtype)
        residual = torch.einsum("bqshw,qn->bnshw", coefficients, basis)
        residual = residual / max(self.num_bases**0.5, 1.0)
        residual = residual * amplitude.view(batch_size, 1, scale * scale, height, width)
        residual = residual * self.residual_scale
        residual = residual - residual.mean(dim=1, keepdim=True)
        return coeff_logits.view(batch_size, self.num_bases * scale * scale, height, width), residual


class BasisDirectionalWeightHead(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        weight_channels: int,
        num_bases: int = 8,
        residual_scale: float = 0.1,
        cond_dim: int | None = None,
        directional_prior_strength: float = 0.55,
        directional_fusion_mode: str = "blend",
        directional_residual_strength: float = 0.35,
    ) -> None:
        super().__init__()
        self.weight_channels = weight_channels
        self.num_bases = num_bases
        self.residual_scale = residual_scale
        self.directional_prior_strength = directional_prior_strength
        if directional_fusion_mode not in {"blend", "residual"}:
            raise ValueError(f"Unsupported directional_fusion_mode: {directional_fusion_mode}")
        self.directional_fusion_mode = directional_fusion_mode
        self.directional_residual_strength = directional_residual_strength
        self.subpixel_channels = weight_channels // 16
        self.num_directional_bases = 4

        hidden_channels = max(feat_channels // 2, 24)
        self.body = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        self.basis_coeff_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_bases,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.dir_coeff_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * self.num_directional_bases,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.amplitude_head = nn.Sequential(
            nn.Conv2d(hidden_channels, self.subpixel_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )
        self.direction_mix_head = nn.Sequential(
            nn.Conv2d(hidden_channels, self.subpixel_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )
        self.env_proj = (
            nn.Linear(cond_dim, self.subpixel_channels * (num_bases + self.num_directional_bases) * 2)
            if cond_dim is not None
            else None
        )

        self.basis_bank = nn.Parameter(torch.empty(num_bases, 16))
        self.directional_bank = nn.Parameter(DirectionAwareSeparableWeightHead._build_directional_bank())
        nn.init.normal_(self.basis_bank, mean=0.0, std=0.12)
        self.reset_directional_branch()

    def reset_directional_branch(self) -> None:
        nn.init.zeros_(self.dir_coeff_head.weight)
        if self.dir_coeff_head.bias is not None:
            nn.init.zeros_(self.dir_coeff_head.bias)
        direction_mix_conv = self.direction_mix_head[0]
        nn.init.zeros_(direction_mix_conv.weight)
        if direction_mix_conv.bias is not None:
            direction_mix_conv.bias.data.fill_(-6.0)

    def _normalize_2d_bank(self, bank: torch.Tensor) -> torch.Tensor:
        bank = bank - bank.mean(dim=1, keepdim=True)
        return bank / bank.abs().sum(dim=1, keepdim=True).clamp_min(1.0)

    def _normalized_basis(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._normalize_2d_bank(self.basis_bank.to(device=device, dtype=dtype))

    def forward(
        self,
        features: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
        scale: int = 4,
        guidance: torch.Tensor | None = None,
        directional_priors: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(features)
        basis_logits = self.basis_coeff_head(hidden)
        dir_logits = self.dir_coeff_head(hidden)
        amplitude = self.amplitude_head(hidden)
        direction_mix = self.direction_mix_head(hidden)

        batch_size, _, height, width = basis_logits.shape
        basis_logits = basis_logits.view(batch_size, self.num_bases, scale * scale, height, width)
        dir_logits = dir_logits.view(batch_size, self.num_directional_bases, scale * scale, height, width)

        if self.env_proj is not None and env_embedding is not None:
            gamma, beta = self.env_proj(env_embedding).chunk(2, dim=1)
            gamma = 0.20 * torch.tanh(gamma).view(
                batch_size,
                self.num_bases + self.num_directional_bases,
                scale * scale,
                1,
                1,
            )
            beta = 0.05 * torch.tanh(beta).view(
                batch_size,
                self.num_bases + self.num_directional_bases,
                scale * scale,
                1,
                1,
            )
            all_logits = torch.cat([basis_logits, dir_logits], dim=1)
            all_logits = all_logits * (1.0 + gamma) + beta
            basis_logits = all_logits[:, : self.num_bases]
            dir_logits = all_logits[:, self.num_bases :]

        basis = self._normalized_basis(features.device, features.dtype)
        basis_coefficients = torch.tanh(basis_logits)
        basis_residual = torch.einsum("bqshw,qn->bnshw", basis_coefficients, basis)
        basis_residual = basis_residual / max(self.num_bases**0.5, 1.0)

        if directional_priors is None:
            directional_priors = estimate_directional_priors(guidance if guidance is not None else features[:, :3])
        directional_weights = directional_priors.unsqueeze(2)
        detail_strength = directional_priors.max(dim=1, keepdim=True).values.unsqueeze(2)
        directional_basis = self._normalize_2d_bank(self.directional_bank.to(device=features.device, dtype=features.dtype))
        directional_coefficients = torch.tanh(dir_logits) * (
            1.0 + self.directional_prior_strength * (directional_weights - 0.25)
        )
        directional_residual = torch.einsum("bdshw,dn->bnshw", directional_coefficients * directional_weights, directional_basis)
        directional_residual = directional_residual / max(self.num_directional_bases**0.5, 1.0)

        amplitude = amplitude.view(batch_size, 1, scale * scale, height, width)
        direction_mix = direction_mix.view(batch_size, 1, scale * scale, height, width)
        adaptive_mix = (0.85 * direction_mix + 0.15 * detail_strength).clamp(0.0, 1.0)
        if self.directional_fusion_mode == "blend":
            residual = (1.0 - adaptive_mix) * basis_residual + adaptive_mix * directional_residual
        else:
            residual = basis_residual + self.directional_residual_strength * adaptive_mix * directional_residual
        residual = residual * amplitude
        residual = residual * self.residual_scale
        residual = residual - residual.mean(dim=1, keepdim=True)

        raw_logits = torch.cat(
            [
                basis_logits.view(batch_size, self.num_bases * scale * scale, height, width),
                dir_logits.view(batch_size, self.num_directional_bases * scale * scale, height, width),
            ],
            dim=1,
        )
        return raw_logits, residual


class DirectionAwareSeparableWeightHead(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        weight_channels: int,
        num_bases: int = 10,
        residual_scale: float = 0.1,
        cond_dim: int | None = None,
        directional_prior_strength: float = 0.55,
    ) -> None:
        super().__init__()
        self.weight_channels = weight_channels
        self.num_bases = num_bases
        self.residual_scale = residual_scale
        self.directional_prior_strength = directional_prior_strength
        self.subpixel_channels = weight_channels // 16
        self.num_directional_bases = 4

        hidden_channels = max(feat_channels // 2, 24)
        self.body = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        self.sep_coeff_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * num_bases,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.dir_coeff_head = nn.Conv2d(
            hidden_channels,
            self.subpixel_channels * self.num_directional_bases,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.amplitude_head = nn.Sequential(
            nn.Conv2d(hidden_channels, self.subpixel_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )
        self.direction_mix_head = nn.Sequential(
            nn.Conv2d(hidden_channels, self.subpixel_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )
        self.env_proj = (
            nn.Linear(cond_dim, self.subpixel_channels * (num_bases + self.num_directional_bases) * 2)
            if cond_dim is not None
            else None
        )

        self.horizontal_bank = nn.Parameter(torch.empty(num_bases, 4))
        self.vertical_bank = nn.Parameter(torch.empty(num_bases, 4))
        self.directional_bank = nn.Parameter(self._build_directional_bank())
        nn.init.normal_(self.horizontal_bank, mean=0.0, std=0.18)
        nn.init.normal_(self.vertical_bank, mean=0.0, std=0.18)

    def _normalize_1d_bank(self, bank: torch.Tensor) -> torch.Tensor:
        bank = bank - bank.mean(dim=1, keepdim=True)
        return bank / bank.abs().sum(dim=1, keepdim=True).clamp_min(1.0)

    def _normalize_2d_bank(self, bank: torch.Tensor) -> torch.Tensor:
        bank = bank - bank.mean(dim=1, keepdim=True)
        return bank / bank.abs().sum(dim=1, keepdim=True).clamp_min(1.0)

    def _build_separable_basis(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        horizontal = self._normalize_1d_bank(self.horizontal_bank.to(device=device, dtype=dtype))
        vertical = self._normalize_1d_bank(self.vertical_bank.to(device=device, dtype=dtype))
        basis = torch.einsum("qi,qj->qij", vertical, horizontal).reshape(self.num_bases, 16)
        return self._normalize_2d_bank(basis)

    @staticmethod
    def _build_directional_bank() -> torch.Tensor:
        horizontal = torch.tensor(
            [
                -1.0,
                -1.0,
                -1.0,
                -1.0,
                -0.5,
                -0.5,
                -0.5,
                -0.5,
                0.5,
                0.5,
                0.5,
                0.5,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
            dtype=torch.float32,
        )
        vertical = torch.tensor(
            [
                -1.0,
                -0.5,
                0.5,
                1.0,
                -1.0,
                -0.5,
                0.5,
                1.0,
                -1.0,
                -0.5,
                0.5,
                1.0,
                -1.0,
                -0.5,
                0.5,
                1.0,
            ],
            dtype=torch.float32,
        )
        diagonal_main = torch.tensor(
            [
                -1.0,
                -0.5,
                0.0,
                0.5,
                -0.5,
                0.0,
                0.5,
                1.0,
                0.0,
                0.5,
                1.0,
                0.5,
                0.5,
                1.0,
                0.5,
                0.0,
            ],
            dtype=torch.float32,
        )
        diagonal_anti = torch.tensor(
            [
                0.5,
                0.0,
                -0.5,
                -1.0,
                1.0,
                0.5,
                0.0,
                -0.5,
                0.5,
                1.0,
                0.5,
                0.0,
                0.0,
                0.5,
                1.0,
                0.5,
            ],
            dtype=torch.float32,
        )
        return torch.stack([horizontal, vertical, diagonal_main, diagonal_anti], dim=0)

    def forward(
        self,
        features: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
        scale: int = 4,
        guidance: torch.Tensor | None = None,
        directional_priors: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(features)
        sep_logits = self.sep_coeff_head(hidden)
        dir_logits = self.dir_coeff_head(hidden)
        amplitude = self.amplitude_head(hidden)
        direction_mix = self.direction_mix_head(hidden)

        batch_size, _, height, width = sep_logits.shape
        sep_logits = sep_logits.view(batch_size, self.num_bases, scale * scale, height, width)
        dir_logits = dir_logits.view(batch_size, self.num_directional_bases, scale * scale, height, width)

        if self.env_proj is not None and env_embedding is not None:
            gamma, beta = self.env_proj(env_embedding).chunk(2, dim=1)
            gamma = 0.20 * torch.tanh(gamma).view(
                batch_size,
                self.num_bases + self.num_directional_bases,
                scale * scale,
                1,
                1,
            )
            beta = 0.05 * torch.tanh(beta).view(
                batch_size,
                self.num_bases + self.num_directional_bases,
                scale * scale,
                1,
                1,
            )
            all_logits = torch.cat([sep_logits, dir_logits], dim=1)
            all_logits = all_logits * (1.0 + gamma) + beta
            sep_logits = all_logits[:, : self.num_bases]
            dir_logits = all_logits[:, self.num_bases :]

        separable_basis = self._build_separable_basis(features.device, features.dtype)
        directional_basis = self._normalize_2d_bank(self.directional_bank.to(device=features.device, dtype=features.dtype))

        separable_coefficients = torch.tanh(sep_logits)
        separable_residual = torch.einsum("bqshw,qn->bnshw", separable_coefficients, separable_basis)
        separable_residual = separable_residual / max(self.num_bases**0.5, 1.0)

        if directional_priors is None:
            directional_priors = estimate_directional_priors(guidance if guidance is not None else features[:, :3])
        directional_weights = directional_priors.unsqueeze(2)
        directional_coefficients = torch.tanh(dir_logits) * (
            1.0 + self.directional_prior_strength * (directional_weights - 0.25)
        )
        directional_residual = torch.einsum("bdshw,dn->bnshw", directional_coefficients * directional_weights, directional_basis)
        directional_residual = directional_residual / max(self.num_directional_bases**0.5, 1.0)

        mix = direction_mix.view(batch_size, 1, scale * scale, height, width)
        amplitude = amplitude.view(batch_size, 1, scale * scale, height, width)
        residual = (1.0 - mix) * separable_residual + mix * directional_residual
        residual = residual * amplitude
        residual = residual * self.residual_scale
        residual = residual - residual.mean(dim=1, keepdim=True)

        raw_logits = torch.cat(
            [
                sep_logits.view(batch_size, self.num_bases * scale * scale, height, width),
                dir_logits.view(batch_size, self.num_directional_bases * scale * scale, height, width),
            ],
            dim=1,
        )
        return raw_logits, residual


class ComplexityRouter(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        subpixel_channels: int,
        cond_dim: int,
        prior_mix: float = 0.5,
        complexity_temperature: float = 6.0,
    ) -> None:
        super().__init__()
        self.subpixel_channels = subpixel_channels
        self.prior_mix = prior_mix
        self.complexity_temperature = complexity_temperature

        hidden = max(8, feat_channels // 2)
        self.head = nn.Sequential(
            nn.Conv2d(feat_channels, hidden, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, subpixel_channels, kernel_size=1, stride=1, padding=0),
        )
        self.bias_proj = nn.Linear(cond_dim, subpixel_channels)

    def build_complexity_prior(self, x: torch.Tensor) -> torch.Tensor:
        detail_prior, _, noise_prior = build_task_priors(x)
        complexity = 0.7 * detail_prior + 0.3 * noise_prior
        prior = torch.sigmoid((complexity - 0.5) * self.complexity_temperature)
        return prior.expand(-1, self.subpixel_channels, -1, -1)

    def forward(
        self,
        features: torch.Tensor,
        lr: torch.Tensor,
        env_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        learned_logits = self.head(features)
        if env_embedding is not None:
            learned_logits = learned_logits + self.bias_proj(env_embedding).unsqueeze(-1).unsqueeze(-1)

        learned_gate = torch.sigmoid(learned_logits)
        prior_gate = self.build_complexity_prior(lr)
        blend_map = (1.0 - self.prior_mix) * prior_gate + self.prior_mix * learned_gate
        blend_map = blend_map.clamp(0.0, 1.0)
        return blend_map, prior_gate, learned_gate


__all__ = [
    "BasisResidualWeightHead",
    "ComplexityRouter",
    "DirectionAwareSeparableWeightHead",
    "DepthwiseSeparableConv",
    "FeatureDistillationBlock",
    "ResidualFeatureBlock",
    "SqueezeExcite",
    "StatisticalEnvironmentEncoder",
    "TaskResidualWeightHead",
    "build_task_priors",
    "estimate_directional_priors",
    "estimate_environment_stats",
    "estimate_scene_scores",
    "rgb_to_luma",
]
