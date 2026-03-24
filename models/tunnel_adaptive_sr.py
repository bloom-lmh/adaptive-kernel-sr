from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import (
    BasisResidualWeightHead,
    BasisDirectionalWeightHead,
    ComplexityRouter,
    DirectionAwareSeparableWeightHead,
    FeatureDistillationBlock,
    ResidualFeatureBlock,
    StatisticalEnvironmentEncoder,
    TaskResidualWeightHead,
    build_task_priors,
    estimate_directional_priors,
    estimate_environment_stats,
    estimate_scene_scores,
)
from models.reconstruction import DifferentiableBicubicReconstructionLayer


ABLATION_TO_RECONSTRUCTION = {
    "bicubic_only": "fixed_bicubic",
    "weight_predictor": "learned_weight",
    "env_adapter": "learned_weight",
    "hybrid_router": "hybrid",
}

SUPPORTED_TASK_MODES = {
    "sr_only",
    "sr_sharpen",
    "sr_denoise",
    "sr_sharpen_denoise",
    "auto",
}


class TunnelAdaptiveSRNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        feat_channels: int = 48,
        cond_dim: int = 32,
        num_blocks: int = 8,
        upscale: int = 4,
        ablation_mode: str = "hybrid_router",
        cubic_a: float = -0.75,
        padding_mode: str = "reflect",
        router_prior_mix: float = 0.5,
        complexity_temperature: float = 6.0,
        default_task_mode: str = "auto",
        enable_sharpen_head: bool = True,
        enable_denoise_head: bool = True,
        sr_strength: float = 1.0,
        sharpen_strength: float = 0.35,
        denoise_strength: float = 0.35,
        env_strength: float = 0.25,
        residual_scale: float = 0.1,
        backbone_type: str = "distillation",
        distillation_rate: float = 0.5,
        weight_head_type: str = "basis",
        num_kernel_bases: int = 10,
        detail_modulation_strength: float = 0.0,
        directional_prior_strength: float = 0.55,
        directional_fusion_mode: str = "blend",
        directional_residual_strength: float = 0.35,
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("This non-end-to-end reconstruction model requires in_channels == out_channels.")
        if upscale not in {2, 4}:
            raise ValueError(f"Only x2 and x4 are supported, got x{upscale}.")
        if ablation_mode not in ABLATION_TO_RECONSTRUCTION:
            raise ValueError(f"Unsupported ablation mode: {ablation_mode}")
        if default_task_mode not in SUPPORTED_TASK_MODES:
            raise ValueError(f"Unsupported task mode: {default_task_mode}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale = upscale
        self.ablation_mode = ablation_mode
        self.default_task_mode = default_task_mode
        self.weight_channels = 16 * upscale * upscale
        self.subpixel_channels = upscale * upscale
        self.default_strengths = {
            "sr": sr_strength,
            "sharpen": sharpen_strength,
            "denoise": denoise_strength,
            "env": env_strength,
        }
        self.backbone_type = backbone_type
        self.weight_head_type = weight_head_type
        self.num_kernel_bases = num_kernel_bases
        self.detail_modulation_strength = detail_modulation_strength
        self.directional_prior_strength = directional_prior_strength
        self.directional_fusion_mode = directional_fusion_mode
        self.directional_residual_strength = directional_residual_strength

        self.use_weight_predictor = ablation_mode != "bicubic_only"
        self.use_env_adapter = ablation_mode in {"env_adapter", "hybrid_router"}
        self.use_hybrid_router = ablation_mode == "hybrid_router"
        self.enable_sharpen_head = enable_sharpen_head and self.use_weight_predictor
        self.enable_denoise_head = enable_denoise_head and self.use_weight_predictor

        self.reconstruction = DifferentiableBicubicReconstructionLayer(
            scale=upscale,
            cubic_a=cubic_a,
            padding_mode=padding_mode,
        )

        self.head = None
        self.body = None
        self.body_tail = None
        self.environment_encoder = None
        self.router = None
        self.sr_head = None
        self.sharpen_head = None
        self.denoise_head = None

        if self.use_weight_predictor:
            self.head = nn.Conv2d(in_channels, feat_channels, kernel_size=3, stride=1, padding=1)
            if backbone_type == "distillation":
                self.body = nn.ModuleList(
                    [FeatureDistillationBlock(feat_channels, distillation_rate=distillation_rate) for _ in range(num_blocks)]
                )
            elif backbone_type == "residual":
                self.body = nn.ModuleList([ResidualFeatureBlock(feat_channels) for _ in range(num_blocks)])
            else:
                raise ValueError(f"Unsupported backbone type: {backbone_type}")
            self.body_tail = nn.Conv2d(feat_channels, feat_channels, kernel_size=3, stride=1, padding=1)

            cond_for_heads = cond_dim if self.use_env_adapter else None
            if weight_head_type == "basis":
                head_cls = BasisResidualWeightHead
            elif weight_head_type == "basis_directional":
                head_cls = BasisDirectionalWeightHead
            elif weight_head_type == "directional_separable":
                head_cls = DirectionAwareSeparableWeightHead
            else:
                head_cls = TaskResidualWeightHead
            head_kwargs = {
                "feat_channels": feat_channels,
                "weight_channels": self.weight_channels,
                "residual_scale": residual_scale,
                "cond_dim": cond_for_heads,
            }
            if head_cls is BasisResidualWeightHead:
                head_kwargs["num_bases"] = num_kernel_bases
            if head_cls is BasisDirectionalWeightHead:
                head_kwargs["num_bases"] = num_kernel_bases
                head_kwargs["directional_prior_strength"] = directional_prior_strength
                head_kwargs["directional_fusion_mode"] = directional_fusion_mode
                head_kwargs["directional_residual_strength"] = directional_residual_strength
            if head_cls is DirectionAwareSeparableWeightHead:
                head_kwargs["num_bases"] = num_kernel_bases
                head_kwargs["directional_prior_strength"] = directional_prior_strength
            self.sr_head = head_cls(**head_kwargs)

            if self.enable_sharpen_head:
                self.sharpen_head = head_cls(**head_kwargs)

            if self.enable_denoise_head:
                self.denoise_head = head_cls(**head_kwargs)

        if self.use_env_adapter:
            self.environment_encoder = StatisticalEnvironmentEncoder(
                embedding_dim=cond_dim,
                hidden_dim=max(cond_dim, 16),
            )

        if self.use_hybrid_router:
            self.router = ComplexityRouter(
                feat_channels=feat_channels,
                subpixel_channels=self.subpixel_channels,
                cond_dim=cond_dim,
                prior_mix=router_prior_mix,
                complexity_temperature=complexity_temperature,
            )

        self._initialize_weights()

    def remap_checkpoint_state_dict(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.weight_head_type != "basis_directional":
            return state_dict

        remapped = dict(state_dict)
        for prefix in ("sr_head", "sharpen_head", "denoise_head"):
            legacy_weight = f"{prefix}.coeff_head.weight"
            legacy_bias = f"{prefix}.coeff_head.bias"
            basis_weight = f"{prefix}.basis_coeff_head.weight"
            basis_bias = f"{prefix}.basis_coeff_head.bias"
            if legacy_weight in remapped and basis_weight not in remapped:
                remapped[basis_weight] = remapped[legacy_weight]
            if legacy_bias in remapped and basis_bias not in remapped:
                remapped[basis_bias] = remapped[legacy_bias]
        return remapped

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for head in (self.sr_head, self.sharpen_head, self.denoise_head):
            if isinstance(head, BasisDirectionalWeightHead):
                head.reset_directional_branch()

    def set_ablation_mode(self, ablation_mode: str) -> None:
        if ablation_mode not in ABLATION_TO_RECONSTRUCTION:
            raise ValueError(f"Unsupported ablation mode: {ablation_mode}")
        self.ablation_mode = ablation_mode

    def resolve_reconstruction_mode(self, override_mode: str | None = None) -> str:
        if override_mode is None:
            return ABLATION_TO_RECONSTRUCTION[self.ablation_mode]
        if override_mode in ABLATION_TO_RECONSTRUCTION:
            return ABLATION_TO_RECONSTRUCTION[override_mode]
        if override_mode in {"fixed_bicubic", "learned_weight", "hybrid"}:
            return override_mode
        raise ValueError(f"Unsupported override mode: {override_mode}")

    def resolve_task_mode(self, task_mode: str | None = None) -> str:
        active_task_mode = self.default_task_mode if task_mode is None else task_mode
        if active_task_mode not in SUPPORTED_TASK_MODES:
            raise ValueError(f"Unsupported task mode: {active_task_mode}")
        return active_task_mode

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        assert self.head is not None and self.body is not None and self.body_tail is not None
        features = self.head(x)
        residual = features
        for block in self.body:
            features = block(features)
        return self.body_tail(features) + residual

    def _get_strengths(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        sr_strength: float | None,
        sharpen_strength: float | None,
        denoise_strength: float | None,
        env_strength: float | None,
    ) -> dict[str, torch.Tensor]:
        return {
            "sr": torch.full((batch_size, 1), float(self.default_strengths["sr"] if sr_strength is None else sr_strength), device=device, dtype=dtype),
            "sharpen": torch.full(
                (batch_size, 1),
                float(self.default_strengths["sharpen"] if sharpen_strength is None else sharpen_strength),
                device=device,
                dtype=dtype,
            ),
            "denoise": torch.full(
                (batch_size, 1),
                float(self.default_strengths["denoise"] if denoise_strength is None else denoise_strength),
                device=device,
                dtype=dtype,
            ),
            "env": torch.full((batch_size, 1), float(self.default_strengths["env"] if env_strength is None else env_strength), device=device, dtype=dtype),
        }

    def _resolve_task_coefficients(
        self,
        task_mode: str,
        scene_scores: torch.Tensor,
        strengths: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = scene_scores.size(0)
        sr_coeff = strengths["sr"]
        sharp_coeff = torch.zeros_like(sr_coeff)
        denoise_coeff = torch.zeros_like(sr_coeff)

        darkness = scene_scores[:, 0:1]
        low_contrast = scene_scores[:, 1:2]
        noise_score = scene_scores[:, 2:3]
        highlight = scene_scores[:, 3:4]

        if task_mode == "sr_sharpen":
            sharp_coeff = strengths["sharpen"]
        elif task_mode == "sr_denoise":
            denoise_coeff = strengths["denoise"]
        elif task_mode == "sr_sharpen_denoise":
            sharp_coeff = strengths["sharpen"]
            denoise_coeff = strengths["denoise"]
        elif task_mode == "auto":
            sharp_auto = (1.0 - noise_score).clamp(0.0, 1.0) * (1.0 - low_contrast).clamp(0.0, 1.0)
            sharp_auto = sharp_auto * (1.0 - 0.5 * highlight).clamp(0.0, 1.0)
            denoise_auto = (0.7 * noise_score + 0.2 * darkness + 0.1 * low_contrast).clamp(0.0, 1.0)
            sharp_coeff = strengths["sharpen"] * sharp_auto
            denoise_coeff = strengths["denoise"] * denoise_auto
            sr_coeff = strengths["sr"] * (1.0 - 0.15 * highlight).clamp(0.5, 1.0)

        task_coefficients = torch.cat([sr_coeff, sharp_coeff, denoise_coeff], dim=1)
        env_gain = strengths["env"] * (0.45 * darkness + 0.35 * low_contrast + 0.20 * highlight).clamp(0.0, 1.0)
        return task_coefficients.view(batch_size, 3), env_gain

    def forward(
        self,
        x: torch.Tensor,
        mode: str | None = None,
        task_mode: str | None = None,
        sr_strength: float | None = None,
        sharpen_strength: float | None = None,
        denoise_strength: float | None = None,
        env_strength: float | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | str | bool | None]]:
        active_mode = self.resolve_reconstruction_mode(mode)
        active_task_mode = self.resolve_task_mode(task_mode)
        env_embedding: torch.Tensor | None = None
        env_stats = estimate_environment_stats(x)
        scene_scores = estimate_scene_scores(x)
        raw_weight_logits: torch.Tensor | None = None
        modulated_weight_logits: torch.Tensor | None = None
        blend_map: torch.Tensor | None = None
        prior_gate: torch.Tensor | None = None
        learned_gate: torch.Tensor | None = None
        task_coefficients: torch.Tensor | None = None
        env_gain: torch.Tensor | None = None
        sr_residual: torch.Tensor | None = None
        sharpen_residual: torch.Tensor | None = None
        denoise_residual: torch.Tensor | None = None
        detail_prior: torch.Tensor | None = None
        denoise_prior: torch.Tensor | None = None
        directional_priors: torch.Tensor | None = None

        if active_mode == "fixed_bicubic" or not self.use_weight_predictor:
            output, reconstruction_details = self.reconstruction(x, mode="fixed_bicubic", return_details=True)
        else:
            features = self._extract_features(x)
            batch_size = x.size(0)
            strengths = self._get_strengths(
                batch_size=batch_size,
                device=x.device,
                dtype=x.dtype,
                sr_strength=sr_strength,
                sharpen_strength=sharpen_strength,
                denoise_strength=denoise_strength,
                env_strength=env_strength,
            )

            if self.environment_encoder is not None:
                env_embedding, env_stats = self.environment_encoder(x)

            detail_prior, flat_prior, noise_prior = build_task_priors(x)
            denoise_prior = (flat_prior * noise_prior).clamp(0.0, 1.0)
            directional_priors = estimate_directional_priors(x)

            task_coefficients, env_gain = self._resolve_task_coefficients(active_task_mode, scene_scores, strengths)
            task_coefficients = task_coefficients.to(device=x.device, dtype=x.dtype)
            env_gain = env_gain.to(device=x.device, dtype=x.dtype)
            if self.sharpen_head is None:
                task_coefficients[:, 1] = 0.0
            if self.denoise_head is None:
                task_coefficients[:, 2] = 0.0

            assert self.sr_head is not None
            raw_weight_logits, sr_residual = self.sr_head(
                features,
                env_embedding,
                scale=self.upscale,
                guidance=x,
                directional_priors=directional_priors,
            )
            sr_gain = 1.0 + self.detail_modulation_strength * detail_prior.unsqueeze(2)
            combined_residual = task_coefficients[:, 0:1].view(batch_size, 1, 1, 1, 1) * sr_residual * sr_gain

            if self.sharpen_head is not None:
                _, sharpen_residual = self.sharpen_head(
                    features,
                    env_embedding,
                    scale=self.upscale,
                    guidance=x,
                    directional_priors=directional_priors,
                )
                combined_residual = combined_residual + (
                    task_coefficients[:, 1:2].view(batch_size, 1, 1, 1, 1)
                    * detail_prior.unsqueeze(2)
                    * sharpen_residual
                )

            if self.denoise_head is not None:
                _, denoise_residual = self.denoise_head(
                    features,
                    env_embedding,
                    scale=self.upscale,
                    guidance=x,
                    directional_priors=directional_priors,
                )
                combined_residual = combined_residual + (
                    task_coefficients[:, 2:3].view(batch_size, 1, 1, 1, 1)
                    * denoise_prior.unsqueeze(2)
                    * denoise_residual
                )

            if self.use_env_adapter and env_gain is not None:
                combined_residual = combined_residual * (1.0 + env_gain.view(batch_size, 1, 1, 1, 1))

            fixed_weights = self.reconstruction.get_fixed_weights(
                batch_size=batch_size,
                height=x.size(-2),
                width=x.size(-1),
                device=x.device,
                dtype=x.dtype,
            )
            learned_weights = fixed_weights + combined_residual
            modulated_weight_logits = combined_residual.reshape(batch_size, self.weight_channels, x.size(-2), x.size(-1))

            if active_mode == "hybrid":
                if self.router is None:
                    raise RuntimeError("Hybrid mode requires the router branch to be enabled.")
                blend_map, prior_gate, learned_gate = self.router(features, x, env_embedding)
                output, reconstruction_details = self.reconstruction(
                    x,
                    precomputed_weights=learned_weights,
                    mode="hybrid",
                    blend_map=blend_map,
                    return_details=True,
                )
            else:
                output, reconstruction_details = self.reconstruction(
                    x,
                    precomputed_weights=learned_weights,
                    mode="learned_weight",
                    return_details=True,
                )

        if not self.training:
            output = output.clamp(0.0, 1.0)
        if not return_details:
            return output

        details: dict[str, torch.Tensor | str | bool | None] = {
            "ablation_mode": self.ablation_mode,
            "active_mode": active_mode,
            "task_mode": active_task_mode,
            "use_weight_predictor": self.use_weight_predictor,
            "use_env_adapter": self.use_env_adapter,
            "use_hybrid_router": self.use_hybrid_router,
            "enable_sharpen_head": self.enable_sharpen_head,
            "enable_denoise_head": self.enable_denoise_head,
            "backbone_type": self.backbone_type,
            "weight_head_type": self.weight_head_type,
            "detail_modulation_strength": self.detail_modulation_strength,
            "directional_prior_strength": self.directional_prior_strength,
            "directional_fusion_mode": self.directional_fusion_mode,
            "directional_residual_strength": self.directional_residual_strength,
            "environment_stats": env_stats,
            "scene_scores": scene_scores,
            "environment_embedding": env_embedding,
            "environment_gain": env_gain,
            "task_coefficients": task_coefficients,
            "raw_weight_logits": raw_weight_logits,
            "modulated_weight_logits": modulated_weight_logits,
            "sr_residual_weights": sr_residual,
            "sharpen_residual_weights": sharpen_residual,
            "denoise_residual_weights": denoise_residual,
            "detail_prior": detail_prior,
            "denoise_prior": denoise_prior,
            "directional_priors": directional_priors,
            "fixed_weights": reconstruction_details["fixed_weights"],
            "adaptive_weights": reconstruction_details["adaptive_weights"],
            "weights": reconstruction_details["weights"],
            "blend_map": blend_map,
            "complexity_prior": prior_gate,
            "learned_gate": learned_gate,
        }
        return output, details


__all__ = ["ABLATION_TO_RECONSTRUCTION", "SUPPORTED_TASK_MODES", "TunnelAdaptiveSRNet"]
