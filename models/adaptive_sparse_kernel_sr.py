from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from models.asrf_heads import AdaptiveSparseKernelHead, ResidualSparseRefiner, StructureAwareSparseAdapter
from models.asrf_priors import (
    apply_support_shape,
    build_sparse_expert_anchor_bank,
    build_sparse_expert_weight_bank,
    build_subpixel_base_offsets,
)
from models.blocks import (
    ComplexityRouter,
    FeatureDistillationBlock,
    ResidualFeatureBlock,
    StatisticalEnvironmentEncoder,
    build_task_priors,
    estimate_directional_priors,
    estimate_environment_stats,
    estimate_scene_scores,
)
from models.reconstruction import DifferentiableBicubicReconstructionLayer
from models.sparse_reconstruction import DifferentiableSparseReconstructionLayer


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


class AdaptiveSparseKernelSRNet(nn.Module):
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
        backbone_type: str = "distillation",
        distillation_rate: float = 0.5,
        num_support_points: int = 8,
        num_sparse_experts: int = 4,
        max_sparse_offset: float = 0.75,
        base_support_scale: float = 1.1,
        expert_temperature: float = 1.0,
        texture_expert_boost: float = 0.0,
        line_expert_boost: float = 0.0,
        structure_gate_boost: float = 0.0,
        enable_structure_adapter: bool = False,
        structure_adapter_hidden_dim: int = 24,
        structure_adapter_expert_scale: float = 0.0,
        structure_adapter_gate_scale: float = 0.0,
        structure_adapter_weight_scale: float = 0.0,
        enable_residual_refiner: bool = False,
        residual_refiner_hidden_dim: int = 24,
        residual_refiner_expert_scale: float = 0.0,
        residual_refiner_gate_scale: float = 0.0,
        residual_refiner_weight_scale: float = 0.0,
        residual_refiner_offset_scale: float = 0.0,
        residual_refiner_mix_scale: float = 0.0,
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
        if num_sparse_experts not in {4, 5}:
            raise ValueError("ASRF currently supports 4 or 5 sparse experts.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upscale = upscale
        self.ablation_mode = ablation_mode
        self.default_task_mode = default_task_mode
        self.num_support_points = num_support_points
        self.num_sparse_experts = num_sparse_experts
        self.backbone_type = backbone_type
        self.expert_temperature = max(float(expert_temperature), 0.2)
        self.texture_expert_boost = float(texture_expert_boost)
        self.line_expert_boost = float(line_expert_boost)
        self.structure_gate_boost = float(structure_gate_boost)
        self.enable_structure_adapter = bool(enable_structure_adapter)
        self.structure_adapter_expert_scale = float(structure_adapter_expert_scale)
        self.structure_adapter_gate_scale = float(structure_adapter_gate_scale)
        self.structure_adapter_weight_scale = float(structure_adapter_weight_scale)
        self.enable_residual_refiner = bool(enable_residual_refiner)
        self.residual_refiner_expert_scale = float(residual_refiner_expert_scale)
        self.residual_refiner_gate_scale = float(residual_refiner_gate_scale)
        self.residual_refiner_weight_scale = float(residual_refiner_weight_scale)
        self.residual_refiner_offset_scale = float(residual_refiner_offset_scale)
        self.residual_refiner_mix_scale = float(residual_refiner_mix_scale)
        self.enable_sharpen_head = enable_sharpen_head
        self.enable_denoise_head = enable_denoise_head
        self.subpixel_channels = upscale * upscale
        self.default_strengths = {
            "sr": sr_strength,
            "sharpen": sharpen_strength,
            "denoise": denoise_strength,
            "env": env_strength,
        }

        self.use_weight_predictor = ablation_mode != "bicubic_only"
        self.use_env_adapter = ablation_mode in {"env_adapter", "hybrid_router"}
        self.use_hybrid_router = ablation_mode == "hybrid_router"

        self.bicubic_reconstruction = DifferentiableBicubicReconstructionLayer(
            scale=upscale,
            cubic_a=cubic_a,
            padding_mode=padding_mode,
        )
        self.sparse_reconstruction = DifferentiableSparseReconstructionLayer(
            scale=upscale,
            num_support_points=num_support_points,
            padding_mode="border",
            align_corners=True,
        )

        self.head = None
        self.body = None
        self.body_tail = None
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

        self.environment_encoder = None
        if self.use_env_adapter:
            self.environment_encoder = StatisticalEnvironmentEncoder(
                embedding_dim=cond_dim,
                hidden_dim=max(cond_dim, 16),
            )

        self.asrf_head = AdaptiveSparseKernelHead(
            feat_channels=feat_channels,
            scale=upscale,
            num_support_points=num_support_points,
            num_experts=num_sparse_experts,
            cond_dim=cond_dim if self.use_env_adapter else None,
            max_offset=max_sparse_offset,
            base_support_scale=base_support_scale,
        )
        self.structure_adapter = None
        if self.use_weight_predictor and self.enable_structure_adapter:
            self.structure_adapter = StructureAwareSparseAdapter(
                feat_channels=feat_channels,
                scale=upscale,
                num_support_points=num_support_points,
                num_experts=num_sparse_experts,
                hidden_channels=structure_adapter_hidden_dim,
                cond_dim=cond_dim if self.use_env_adapter else None,
            )
        self.residual_refiner = None
        if self.use_weight_predictor and self.enable_residual_refiner:
            self.residual_refiner = ResidualSparseRefiner(
                feat_channels=feat_channels,
                scale=upscale,
                num_support_points=num_support_points,
                num_experts=num_sparse_experts,
                hidden_channels=residual_refiner_hidden_dim,
                cond_dim=cond_dim if self.use_env_adapter else None,
                max_offset_delta=max_sparse_offset * 0.25,
            )
        self.router = None
        if self.use_hybrid_router:
            self.router = ComplexityRouter(
                feat_channels=feat_channels,
                subpixel_channels=self.subpixel_channels,
                cond_dim=cond_dim,
                prior_mix=router_prior_mix,
                complexity_temperature=complexity_temperature,
            )

        self.register_buffer(
            "anchor_bank",
            build_sparse_expert_anchor_bank(
                num_support_points=num_support_points,
                num_experts=num_sparse_experts,
            ),
            persistent=False,
        )
        self.register_buffer(
            "anchor_weight_bank",
            build_sparse_expert_weight_bank(
                num_support_points=num_support_points,
                num_experts=num_sparse_experts,
            ),
            persistent=False,
        )
        self.register_buffer(
            "subpixel_base_offsets",
            build_subpixel_base_offsets(upscale),
            persistent=False,
        )
        self._initialize_weights()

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

    @staticmethod
    def _sanitize_tensor(
        tensor: torch.Tensor,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        nan_value: float = 0.0,
        posinf_value: float | None = None,
        neginf_value: float | None = None,
    ) -> torch.Tensor:
        if posinf_value is None:
            posinf_value = max_value if max_value is not None else nan_value
        if neginf_value is None:
            neginf_value = min_value if min_value is not None else nan_value
        sanitized = torch.nan_to_num(
            tensor,
            nan=nan_value,
            posinf=posinf_value,
            neginf=neginf_value,
        )
        if min_value is not None or max_value is not None:
            sanitized = sanitized.clamp(
                min=min_value if min_value is not None else -float("inf"),
                max=max_value if max_value is not None else float("inf"),
            )
        return sanitized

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

        if not self.enable_sharpen_head:
            sharp_coeff.zero_()
        if not self.enable_denoise_head:
            denoise_coeff.zero_()
        task_coefficients = torch.cat([sr_coeff, sharp_coeff, denoise_coeff], dim=1)
        env_gain = strengths["env"] * (0.45 * darkness + 0.35 * low_contrast + 0.20 * highlight).clamp(0.0, 1.0)
        return task_coefficients, env_gain

    def _compose_sparse_field(
        self,
        x: torch.Tensor,
        features: torch.Tensor,
        env_embedding: torch.Tensor | None,
        task_coefficients: torch.Tensor,
        env_gain: torch.Tensor,
        detail_prior: torch.Tensor,
        denoise_prior: torch.Tensor,
        directional_priors: torch.Tensor,
        stage_context: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        head_outputs = self.asrf_head(features, env_embedding=env_embedding)
        batch_size, subpixels, _, _, _ = head_outputs["expert_logits"].shape
        stage_context = stage_context or {}
        head_outputs["offset_residual"] = self._sanitize_tensor(
            head_outputs["offset_residual"],
            min_value=-self.asrf_head.max_offset,
            max_value=self.asrf_head.max_offset,
        )
        head_outputs["support_scale"] = self._sanitize_tensor(
            head_outputs["support_scale"],
            min_value=0.55,
            max_value=3.50,
            nan_value=self.asrf_head.base_support_scale,
        )
        head_outputs["anisotropy"] = self._sanitize_tensor(
            head_outputs["anisotropy"],
            min_value=0.05,
            max_value=1.20,
            nan_value=0.50,
        )
        head_outputs["direction"] = self._sanitize_tensor(
            head_outputs["direction"],
            min_value=-1.0,
            max_value=1.0,
        )
        head_outputs["sparse_gate"] = self._sanitize_tensor(
            head_outputs["sparse_gate"],
            min_value=0.0,
            max_value=1.0,
            nan_value=0.5,
        )

        offset_gain = stage_context.get("offset_gain")
        if isinstance(offset_gain, torch.Tensor):
            head_outputs["offset_residual"] = head_outputs["offset_residual"] * offset_gain.view(batch_size, 1, 1, 1, 1, 1)

        support_bias = stage_context.get("support_bias")
        if isinstance(support_bias, torch.Tensor):
            head_outputs["support_scale"] = (head_outputs["support_scale"] + support_bias.view(batch_size, 1, 1, 1, 1)).clamp(0.55, 3.50)

        anisotropy_bias = stage_context.get("anisotropy_bias")
        if isinstance(anisotropy_bias, torch.Tensor):
            head_outputs["anisotropy"] = (head_outputs["anisotropy"] + anisotropy_bias.view(batch_size, 1, 1, 1, 1)).clamp(0.05, 1.20)

        direction_gain = stage_context.get("direction_gain")
        if isinstance(direction_gain, torch.Tensor):
            head_outputs["direction"] = head_outputs["direction"] * direction_gain.view(batch_size, 1, 1, 1, 1)

        head_outputs["offset_residual"] = self._sanitize_tensor(
            head_outputs["offset_residual"],
            min_value=-(self.asrf_head.max_offset * 1.5),
            max_value=self.asrf_head.max_offset * 1.5,
        )
        head_outputs["support_scale"] = self._sanitize_tensor(
            head_outputs["support_scale"],
            min_value=0.55,
            max_value=3.50,
            nan_value=self.asrf_head.base_support_scale,
        )
        head_outputs["anisotropy"] = self._sanitize_tensor(
            head_outputs["anisotropy"],
            min_value=0.05,
            max_value=1.20,
            nan_value=0.50,
        )
        head_outputs["direction"] = self._sanitize_tensor(
            head_outputs["direction"],
            min_value=-1.0,
            max_value=1.0,
        )

        detail_map = detail_prior.unsqueeze(1)
        denoise_map = denoise_prior.unsqueeze(1)
        diagonal_prior = directional_priors[:, 2:4].mean(dim=1, keepdim=True).unsqueeze(1)
        horizontal_prior = directional_priors[:, 0:1].unsqueeze(1)
        vertical_prior = directional_priors[:, 1:2].unsqueeze(1)
        directional_entropy = -(
            directional_priors.clamp_min(1e-6) * directional_priors.clamp_min(1e-6).log()
        ).sum(dim=1, keepdim=True) / math.log(directional_priors.size(1))
        directional_entropy = directional_entropy.unsqueeze(1)
        texture_prior = (
            detail_map
            * directional_entropy
            * (1.0 - 0.25 * denoise_map).clamp(0.0, 1.0)
        ).clamp(0.0, 1.0)
        structure_focus = (
            0.55 * detail_prior
            + 0.25 * directional_priors.amax(dim=1, keepdim=True)
            + 0.20 * directional_entropy.squeeze(1)
        ).clamp(0.0, 1.0)
        structure_adapter_outputs = None
        if self.structure_adapter is not None:
            structure_adapter_outputs = self.structure_adapter(
                features=features,
                detail_prior=detail_prior,
                denoise_prior=denoise_prior,
                directional_priors=directional_priors,
                structure_focus=structure_focus,
                env_embedding=env_embedding,
            )

        expert_bias_terms = [
            task_coefficients[:, 2:3].view(batch_size, 1, 1, 1, 1) * denoise_map,
            task_coefficients[:, 1:2].view(batch_size, 1, 1, 1, 1) * detail_map * horizontal_prior,
            task_coefficients[:, 1:2].view(batch_size, 1, 1, 1, 1) * detail_map * vertical_prior,
            task_coefficients[:, 1:2].view(batch_size, 1, 1, 1, 1)
            * detail_map
            * (diagonal_prior + self.texture_expert_boost * texture_prior),
        ]
        if self.num_sparse_experts >= 5:
            dominant_direction = directional_priors.amax(dim=1, keepdim=True).unsqueeze(1)
            line_prior = (detail_map * (0.65 * dominant_direction + 0.35 * diagonal_prior)).clamp(0.0, 1.0)
            line_bias = (
                (1.15 + self.line_expert_boost)
                * task_coefficients[:, 1:2].view(batch_size, 1, 1, 1, 1)
                * line_prior
                * (1.0 - 0.35 * denoise_map).clamp(0.0, 1.0)
            )
            expert_bias_terms.append(line_bias)
        expert_bias = torch.cat(expert_bias_terms, dim=2).expand(-1, subpixels, -1, -1, -1)
        expert_logits = head_outputs["expert_logits"] + expert_bias
        expert_logit_bias = stage_context.get("expert_logit_bias")
        if isinstance(expert_logit_bias, torch.Tensor):
            expert_logits = expert_logits + expert_logit_bias.view(batch_size, 1, self.num_sparse_experts, 1, 1)
        if structure_adapter_outputs is not None and self.structure_adapter_expert_scale > 0.0:
            expert_logits = expert_logits + self.structure_adapter_expert_scale * structure_adapter_outputs["expert_logit_residual"]
        expert_logits = self._sanitize_tensor(
            expert_logits,
            min_value=-18.0,
            max_value=18.0,
        )
        expert_gates = torch.softmax(expert_logits / self.expert_temperature, dim=2)

        anchor_offsets = torch.einsum(
            "bsehw,ekc->bskchw",
            expert_gates,
            self.anchor_bank.to(device=x.device, dtype=x.dtype),
        )
        anchor_weight_logits = torch.einsum(
            "bsehw,ek->bskhw",
            expert_gates,
            self.anchor_weight_bank.to(device=x.device, dtype=x.dtype),
        )
        shaped_anchor_offsets = apply_support_shape(
            anchor_offsets,
            head_outputs["support_scale"],
            head_outputs["anisotropy"],
            head_outputs["direction"],
        )
        sample_offsets = self.subpixel_base_offsets.to(device=x.device, dtype=x.dtype).view(
            1,
            self.subpixel_channels,
            1,
            2,
            1,
            1,
        ) + shaped_anchor_offsets + head_outputs["offset_residual"]
        offset_limit = stage_context.get("offset_limit")
        if isinstance(offset_limit, torch.Tensor):
            sample_offsets = sample_offsets.clamp(
                min=-offset_limit.view(batch_size, 1, 1, 1, 1, 1),
                max=offset_limit.view(batch_size, 1, 1, 1, 1, 1),
            )
            max_offset_value = float(offset_limit.max().detach().cpu().item())
        else:
            max_offset_value = float(self.asrf_head.max_offset + 1.5)
        sample_offsets = self._sanitize_tensor(
            sample_offsets,
            min_value=-max_offset_value,
            max_value=max_offset_value,
        )

        radial_distance = torch.sqrt(sample_offsets.square().sum(dim=3).clamp_min(1e-8))
        weight_logits = head_outputs["weight_logits"] + anchor_weight_logits
        weight_logits = weight_logits - (
            0.18
            * task_coefficients[:, 2:3].view(batch_size, 1, 1, 1, 1)
            * denoise_map
            * radial_distance
        )
        if structure_adapter_outputs is not None and self.structure_adapter_weight_scale > 0.0:
            weight_logits = weight_logits + self.structure_adapter_weight_scale * structure_adapter_outputs["weight_logit_residual"]
        weight_logits = self._sanitize_tensor(
            weight_logits,
            min_value=-18.0,
            max_value=18.0,
        )

        sparse_gate = head_outputs["sparse_gate"]
        complexity_prior = None
        learned_gate = None
        if self.router is not None:
            blend_map, complexity_prior, learned_gate = self.router(features, x, env_embedding)
            sparse_gate = (0.5 * sparse_gate + 0.5 * blend_map).clamp(0.0, 1.0)

        sparse_gate_bias = stage_context.get("sparse_gate_bias")
        if isinstance(sparse_gate_bias, torch.Tensor):
            sparse_gate = sparse_gate + sparse_gate_bias.view(batch_size, 1, 1, 1)

        sparse_gate = sparse_gate + (
            0.14 * task_coefficients[:, 1:2].view(batch_size, 1, 1, 1) * detail_prior
            - 0.18 * task_coefficients[:, 2:3].view(batch_size, 1, 1, 1) * denoise_prior
        )
        if structure_adapter_outputs is not None and self.structure_adapter_gate_scale > 0.0:
            sparse_gate = sparse_gate + self.structure_adapter_gate_scale * structure_adapter_outputs["sparse_gate_residual"]
        sparse_gate = sparse_gate + self.structure_gate_boost * structure_focus
        sparse_gate = sparse_gate * (1.0 - 0.1 * env_gain.view(batch_size, 1, 1, 1))
        sparse_gate = self._sanitize_tensor(
            sparse_gate,
            min_value=0.0,
            max_value=1.0,
            nan_value=0.5,
        )

        sparse_field = {
            "offset_residual": head_outputs["offset_residual"],
            "weight_logits": weight_logits,
            "anchor_weight_logits": anchor_weight_logits,
            "expert_logits": expert_logits,
            "expert_gates": expert_gates,
            "structure_focus": structure_focus,
            "support_scale": head_outputs["support_scale"],
            "anisotropy": head_outputs["anisotropy"],
            "direction": head_outputs["direction"],
            "anchor_offsets": anchor_offsets,
            "shaped_anchor_offsets": shaped_anchor_offsets,
            "sample_offsets": sample_offsets,
            "sparse_gate": sparse_gate,
            "structure_adapter_outputs": structure_adapter_outputs,
        }
        return sparse_field, complexity_prior, learned_gate

    def forward(
        self,
        x: torch.Tensor,
        mode: str | None = None,
        task_mode: str | None = None,
        sr_strength: float | None = None,
        sharpen_strength: float | None = None,
        denoise_strength: float | None = None,
        env_strength: float | None = None,
        stage_context: dict[str, torch.Tensor] | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | str | bool | None]]:
        active_mode = self.resolve_reconstruction_mode(mode)
        active_task_mode = self.resolve_task_mode(task_mode)

        env_embedding: torch.Tensor | None = None
        env_stats = estimate_environment_stats(x)
        scene_scores = estimate_scene_scores(x)
        detail_prior: torch.Tensor | None = None
        denoise_prior: torch.Tensor | None = None
        directional_priors: torch.Tensor | None = None
        task_coefficients: torch.Tensor | None = None
        env_gain: torch.Tensor | None = None
        sparse_field: dict[str, torch.Tensor] | None = None
        complexity_prior: torch.Tensor | None = None
        learned_gate: torch.Tensor | None = None
        residual_refiner_outputs: dict[str, torch.Tensor] | None = None
        residual_sparse_details: dict[str, torch.Tensor] | None = None
        residual_mix_hr: torch.Tensor | None = None

        bicubic_output, bicubic_details = self.bicubic_reconstruction(
            x,
            mode="fixed_bicubic",
            return_details=True,
        )
        if active_mode == "fixed_bicubic" or not self.use_weight_predictor:
            output = bicubic_output
            sparse_details = None
            sparse_gate_hr = None
        else:
            features = self._extract_features(x)
            if self.environment_encoder is not None:
                env_embedding, env_stats = self.environment_encoder(x)

            detail_prior, flat_prior, noise_prior = build_task_priors(x)
            denoise_prior = (flat_prior * noise_prior).clamp(0.0, 1.0)
            directional_priors = estimate_directional_priors(x)
            strengths = self._get_strengths(
                batch_size=x.size(0),
                device=x.device,
                dtype=x.dtype,
                sr_strength=sr_strength,
                sharpen_strength=sharpen_strength,
                denoise_strength=denoise_strength,
                env_strength=env_strength,
            )
            task_coefficients, env_gain = self._resolve_task_coefficients(
                active_task_mode,
                scene_scores,
                strengths,
            )
            task_coefficients = task_coefficients.to(device=x.device, dtype=x.dtype)
            env_gain = env_gain.to(device=x.device, dtype=x.dtype)

            sparse_field, complexity_prior, learned_gate = self._compose_sparse_field(
                x=x,
                features=features,
                env_embedding=env_embedding,
                task_coefficients=task_coefficients,
                env_gain=env_gain,
                detail_prior=detail_prior,
                denoise_prior=denoise_prior,
                directional_priors=directional_priors,
                stage_context=stage_context,
            )
            sparse_output, sparse_details = self.sparse_reconstruction(
                x,
                sample_offsets=sparse_field["sample_offsets"],
                weight_logits=sparse_field["weight_logits"],
                return_details=True,
            )
            sparse_gate_hr = self.sparse_reconstruction.subpixels_to_image(
                sparse_field["sparse_gate"].unsqueeze(1)
            ).clamp(0.0, 1.0)
            output = sparse_output if active_mode != "hybrid" else sparse_gate_hr * sparse_output + (1.0 - sparse_gate_hr) * bicubic_output

            if self.residual_refiner is not None and self.residual_refiner_mix_scale > 0.0:
                residual_refiner_outputs = self.residual_refiner(
                    features=features,
                    detail_prior=detail_prior,
                    denoise_prior=denoise_prior,
                    directional_priors=directional_priors,
                    structure_focus=sparse_field["structure_focus"],
                    env_embedding=env_embedding,
                )
                refined_expert_logits = self._sanitize_tensor(
                    sparse_field["expert_logits"]
                    + self.residual_refiner_expert_scale * residual_refiner_outputs["expert_logit_residual"],
                    min_value=-18.0,
                    max_value=18.0,
                )
                refined_expert_gates = torch.softmax(refined_expert_logits / self.expert_temperature, dim=2)
                refined_anchor_offsets = torch.einsum(
                    "bsehw,ekc->bskchw",
                    refined_expert_gates,
                    self.anchor_bank.to(device=x.device, dtype=x.dtype),
                )
                refined_anchor_weight_logits = torch.einsum(
                    "bsehw,ek->bskhw",
                    refined_expert_gates,
                    self.anchor_weight_bank.to(device=x.device, dtype=x.dtype),
                )
                refined_shaped_anchor_offsets = apply_support_shape(
                    refined_anchor_offsets,
                    sparse_field["support_scale"],
                    sparse_field["anisotropy"],
                    sparse_field["direction"],
                )
                refined_sample_offsets = (
                    self.subpixel_base_offsets.to(device=x.device, dtype=x.dtype).view(
                        1,
                        self.subpixel_channels,
                        1,
                        2,
                        1,
                        1,
                    )
                    + refined_shaped_anchor_offsets
                    + sparse_field["offset_residual"]
                    + self.residual_refiner_offset_scale * residual_refiner_outputs["offset_residual"]
                )
                refined_sample_offsets = self._sanitize_tensor(
                    refined_sample_offsets,
                    min_value=-(self.asrf_head.max_offset + 1.5),
                    max_value=self.asrf_head.max_offset + 1.5,
                )
                refined_weight_logits = self._sanitize_tensor(
                    sparse_field["weight_logits"]
                    + (refined_anchor_weight_logits - sparse_field["anchor_weight_logits"])
                    + self.residual_refiner_weight_scale * residual_refiner_outputs["weight_logit_residual"],
                    min_value=-18.0,
                    max_value=18.0,
                )
                refined_sparse_output, residual_sparse_details = self.sparse_reconstruction(
                    x,
                    sample_offsets=refined_sample_offsets,
                    weight_logits=refined_weight_logits,
                    return_details=True,
                )
                residual_mix = (
                    self.residual_refiner_mix_scale * residual_refiner_outputs["residual_mix"]
                    + 0.15 * sparse_field["structure_focus"].expand(-1, self.subpixel_channels, -1, -1)
                )
                refined_sparse_gate = self._sanitize_tensor(
                    sparse_field["sparse_gate"]
                    + self.residual_refiner_gate_scale * residual_refiner_outputs["sparse_gate_residual"],
                    min_value=0.0,
                    max_value=1.0,
                    nan_value=0.5,
                )
                residual_mix = self._sanitize_tensor(
                    residual_mix * refined_sparse_gate,
                    min_value=0.0,
                    max_value=1.0,
                    nan_value=0.0,
                )
                residual_mix_hr = self.sparse_reconstruction.subpixels_to_image(residual_mix.unsqueeze(1)).clamp(0.0, 1.0)
                output = output + residual_mix_hr * (refined_sparse_output - sparse_output)

        output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
        if stage_context is not None and self.training:
            output = output.clamp(-0.25, 1.25)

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
            "sparse_model": True,
            "num_support_points": self.num_support_points,
            "num_sparse_experts": self.num_sparse_experts,
            "structure_adapter_enabled": self.structure_adapter is not None,
            "residual_refiner_enabled": self.residual_refiner is not None,
            "environment_stats": env_stats,
            "scene_scores": scene_scores,
            "environment_embedding": env_embedding,
            "environment_gain": env_gain,
            "task_coefficients": task_coefficients,
            "detail_prior": detail_prior,
            "denoise_prior": denoise_prior,
            "directional_priors": directional_priors,
            "structure_focus": sparse_field["structure_focus"] if sparse_field is not None else None,
            "fixed_weights": bicubic_details["weights"],
            "adaptive_weights": sparse_details["weights"] if sparse_field is not None and sparse_details is not None else None,
            "weights": sparse_details["weights"] if sparse_field is not None and sparse_details is not None else bicubic_details["weights"],
            "blend_map": sparse_field["sparse_gate"] if sparse_field is not None else None,
            "complexity_prior": complexity_prior,
            "learned_gate": learned_gate,
            "sparse_gate_hr": sparse_gate_hr,
            "sample_offsets": sparse_field["sample_offsets"] if sparse_field is not None else None,
            "expert_gates": sparse_field["expert_gates"] if sparse_field is not None else None,
            "support_scale": sparse_field["support_scale"] if sparse_field is not None else None,
            "anisotropy": sparse_field["anisotropy"] if sparse_field is not None else None,
            "direction": sparse_field["direction"] if sparse_field is not None else None,
            "anchor_offsets": sparse_field["anchor_offsets"] if sparse_field is not None else None,
            "shaped_anchor_offsets": sparse_field["shaped_anchor_offsets"] if sparse_field is not None else None,
            "offset_residual": sparse_field["offset_residual"] if sparse_field is not None else None,
            "raw_weight_logits": sparse_field["weight_logits"] if sparse_field is not None else None,
            "structure_adapter_expert_residual": (
                sparse_field["structure_adapter_outputs"]["expert_logit_residual"]
                if sparse_field is not None and sparse_field.get("structure_adapter_outputs") is not None
                else None
            ),
            "structure_adapter_weight_residual": (
                sparse_field["structure_adapter_outputs"]["weight_logit_residual"]
                if sparse_field is not None and sparse_field.get("structure_adapter_outputs") is not None
                else None
            ),
            "structure_adapter_gate_residual": (
                sparse_field["structure_adapter_outputs"]["sparse_gate_residual"]
                if sparse_field is not None and sparse_field.get("structure_adapter_outputs") is not None
                else None
            ),
            "residual_refiner_expert_residual": (
                residual_refiner_outputs["expert_logit_residual"] if residual_refiner_outputs is not None else None
            ),
            "residual_refiner_weight_residual": (
                residual_refiner_outputs["weight_logit_residual"] if residual_refiner_outputs is not None else None
            ),
            "residual_refiner_offset_residual": (
                residual_refiner_outputs["offset_residual"] if residual_refiner_outputs is not None else None
            ),
            "residual_refiner_gate_residual": (
                residual_refiner_outputs["sparse_gate_residual"] if residual_refiner_outputs is not None else None
            ),
            "residual_mix_hr": residual_mix_hr,
            "residual_adaptive_weights": residual_sparse_details["weights"] if residual_sparse_details is not None else None,
            "stage_context": {
                key: value.detach()
                for key, value in stage_context.items()
                if isinstance(value, torch.Tensor)
            }
            if stage_context
            else None,
        }
        return output, details


__all__ = ["ABLATION_TO_RECONSTRUCTION", "SUPPORTED_TASK_MODES", "AdaptiveSparseKernelSRNet"]
