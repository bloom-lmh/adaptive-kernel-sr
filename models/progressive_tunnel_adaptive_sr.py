from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from models.tunnel_adaptive_sr import TunnelAdaptiveSRNet


class ProgressiveKernelSRNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        feat_channels: int = 48,
        cond_dim: int = 32,
        num_blocks: int = 8,
        upscale: int = 4,
        ablation_mode: str = "weight_predictor",
        cubic_a: float = -0.75,
        padding_mode: str = "reflect",
        router_prior_mix: float = 0.5,
        complexity_temperature: float = 6.0,
        default_task_mode: str = "sr_only",
        enable_sharpen_head: bool = False,
        enable_denoise_head: bool = False,
        sr_strength: float = 1.0,
        sharpen_strength: float = 0.0,
        denoise_strength: float = 0.0,
        env_strength: float = 0.0,
        residual_scale: float = 0.1,
        backbone_type: str = "distillation",
        distillation_rate: float = 0.5,
        weight_head_type: str = "directional_separable",
        num_kernel_bases: int = 12,
        detail_modulation_strength: float = 0.0,
        directional_prior_strength: float = 0.55,
        directional_fusion_mode: str = "blend",
        directional_residual_strength: float = 0.35,
    ) -> None:
        super().__init__()
        if upscale not in {2, 4}:
            raise ValueError(f"ProgressiveKernelSRNet supports x2/x4, got x{upscale}.")
        self.upscale = upscale
        self.stage_model = TunnelAdaptiveSRNet(
            in_channels=in_channels,
            out_channels=out_channels,
            feat_channels=feat_channels,
            cond_dim=cond_dim,
            num_blocks=num_blocks,
            upscale=2,
            ablation_mode=ablation_mode,
            cubic_a=cubic_a,
            padding_mode=padding_mode,
            router_prior_mix=router_prior_mix,
            complexity_temperature=complexity_temperature,
            default_task_mode=default_task_mode,
            enable_sharpen_head=enable_sharpen_head,
            enable_denoise_head=enable_denoise_head,
            sr_strength=sr_strength,
            sharpen_strength=sharpen_strength,
            denoise_strength=denoise_strength,
            env_strength=env_strength,
            residual_scale=residual_scale,
            backbone_type=backbone_type,
            distillation_rate=distillation_rate,
            weight_head_type=weight_head_type,
            num_kernel_bases=num_kernel_bases,
            detail_modulation_strength=detail_modulation_strength,
            directional_prior_strength=directional_prior_strength,
            directional_fusion_mode=directional_fusion_mode,
            directional_residual_strength=directional_residual_strength,
        )

    @property
    def head(self):
        return self.stage_model.head

    @property
    def body(self):
        return self.stage_model.body

    @property
    def body_tail(self):
        return self.stage_model.body_tail

    @property
    def sr_head(self):
        return self.stage_model.sr_head

    @property
    def sharpen_head(self):
        return self.stage_model.sharpen_head

    @property
    def denoise_head(self):
        return self.stage_model.denoise_head

    @property
    def environment_encoder(self):
        return self.stage_model.environment_encoder

    @property
    def router(self):
        return self.stage_model.router

    def remap_checkpoint_state_dict(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        mapped_state = state_dict
        if state_dict and not any(key.startswith("stage_model.") for key in state_dict.keys()):
            full_state = self.state_dict()
            candidate = {}
            for key, value in state_dict.items():
                mapped_key = f"stage_model.{key}"
                if mapped_key in full_state and full_state[mapped_key].shape == value.shape:
                    candidate[mapped_key] = value
            if candidate:
                mapped_state = candidate
        return mapped_state

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True):
        mapped_state = self.remap_checkpoint_state_dict(state_dict)
        return super().load_state_dict(mapped_state, strict=strict)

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
    ):
        stage_kwargs = {
            "mode": mode,
            "task_mode": task_mode,
            "sr_strength": sr_strength,
            "sharpen_strength": sharpen_strength,
            "denoise_strength": denoise_strength,
            "env_strength": env_strength,
        }
        if self.upscale == 2:
            return self.stage_model(x, return_details=return_details, **stage_kwargs)

        if not return_details:
            mid = self.stage_model(x, **stage_kwargs)
            mid = mid.clamp(0.0, 1.0)
            output = self.stage_model(mid, **stage_kwargs)
            return output

        mid, stage1_details = self.stage_model(x, return_details=True, **stage_kwargs)
        mid = mid.clamp(0.0, 1.0)
        output, stage2_details = self.stage_model(mid, return_details=True, **stage_kwargs)
        details = {
            "progressive": True,
            "stage1_prediction": mid,
            "stage1_details": stage1_details,
            "stage2_details": stage2_details,
            "weights": stage2_details.get("weights"),
            "adaptive_weights": stage2_details.get("adaptive_weights"),
            "fixed_weights": stage2_details.get("fixed_weights"),
            "raw_weight_logits": stage2_details.get("raw_weight_logits"),
            "modulated_weight_logits": stage2_details.get("modulated_weight_logits"),
            "sr_residual_weights": stage2_details.get("sr_residual_weights"),
            "sharpen_residual_weights": stage2_details.get("sharpen_residual_weights"),
            "denoise_residual_weights": stage2_details.get("denoise_residual_weights"),
            "detail_prior": stage2_details.get("detail_prior"),
            "denoise_prior": stage2_details.get("denoise_prior"),
            "directional_priors": stage2_details.get("directional_priors"),
            "environment_stats": stage2_details.get("environment_stats"),
            "scene_scores": stage2_details.get("scene_scores"),
            "task_coefficients": stage2_details.get("task_coefficients"),
            "blend_map": stage2_details.get("blend_map"),
            "complexity_prior": stage2_details.get("complexity_prior"),
            "learned_gate": stage2_details.get("learned_gate"),
        }
        return output, details


__all__ = ["ProgressiveKernelSRNet"]
