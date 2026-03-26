from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from models.adaptive_sparse_kernel_sr import AdaptiveSparseKernelSRNet


class ProgressiveAdaptiveSparseKernelSRNet(nn.Module):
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
        share_stage_weights: bool = False,
        clamp_intermediate: bool = True,
    ) -> None:
        super().__init__()
        if upscale not in {2, 4}:
            raise ValueError(f"ProgressiveAdaptiveSparseKernelSRNet supports x2/x4, got x{upscale}.")

        self.upscale = upscale
        self.share_stage_weights = bool(share_stage_weights)
        self.clamp_intermediate = bool(clamp_intermediate)

        stage_kwargs = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "feat_channels": feat_channels,
            "cond_dim": cond_dim,
            "num_blocks": num_blocks,
            "upscale": 2,
            "ablation_mode": ablation_mode,
            "cubic_a": cubic_a,
            "padding_mode": padding_mode,
            "router_prior_mix": router_prior_mix,
            "complexity_temperature": complexity_temperature,
            "default_task_mode": default_task_mode,
            "enable_sharpen_head": enable_sharpen_head,
            "enable_denoise_head": enable_denoise_head,
            "sr_strength": sr_strength,
            "sharpen_strength": sharpen_strength,
            "denoise_strength": denoise_strength,
            "env_strength": env_strength,
            "backbone_type": backbone_type,
            "distillation_rate": distillation_rate,
            "num_support_points": num_support_points,
            "num_sparse_experts": num_sparse_experts,
            "max_sparse_offset": max_sparse_offset,
            "base_support_scale": base_support_scale,
        }
        self.stage1_model = AdaptiveSparseKernelSRNet(**stage_kwargs)
        if upscale == 4:
            self.stage2_model = self.stage1_model if self.share_stage_weights else AdaptiveSparseKernelSRNet(**stage_kwargs)
        else:
            self.stage2_model = None

    def remap_checkpoint_state_dict(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        if not state_dict:
            return state_dict

        if any(key.startswith("stage1_model.") or key.startswith("stage2_model.") for key in state_dict.keys()):
            return state_dict

        current_state = self.state_dict()
        mapped_state: dict[str, Any] = {}
        prefixes = ["stage1_model."]
        if self.upscale == 4 and not self.share_stage_weights:
            prefixes.append("stage2_model.")

        for key, value in state_dict.items():
            candidate_keys = []
            if key.startswith("stage_model."):
                suffix = key[len("stage_model.") :]
                candidate_keys.extend(prefix + suffix for prefix in prefixes)
            else:
                candidate_keys.extend(prefix + key for prefix in prefixes)

            matched = False
            for candidate_key in candidate_keys:
                if candidate_key in current_state and current_state[candidate_key].shape == value.shape:
                    mapped_state[candidate_key] = value
                    matched = True
            if self.upscale == 4 and self.share_stage_weights and not matched:
                shared_key = f"stage1_model.{key}"
                if shared_key in current_state and current_state[shared_key].shape == value.shape:
                    mapped_state[shared_key] = value
        return mapped_state if mapped_state else state_dict

    def _run_stage(
        self,
        model: AdaptiveSparseKernelSRNet,
        x: torch.Tensor,
        stage_kwargs: dict[str, Any],
        return_details: bool,
    ):
        return model(x, return_details=return_details, **stage_kwargs)

    def _maybe_clamp(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(0.0, 1.0) if self.clamp_intermediate else x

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

        if self.upscale == 2 or self.stage2_model is None:
            return self._run_stage(self.stage1_model, x, stage_kwargs, return_details)

        if not return_details:
            stage1_prediction = self._run_stage(self.stage1_model, x, stage_kwargs, False)
            stage1_prediction = self._maybe_clamp(stage1_prediction)
            return self._run_stage(self.stage2_model, stage1_prediction, stage_kwargs, False)

        stage1_prediction, stage1_details = self._run_stage(self.stage1_model, x, stage_kwargs, True)
        stage1_prediction = self._maybe_clamp(stage1_prediction)
        output, stage2_details = self._run_stage(self.stage2_model, stage1_prediction, stage_kwargs, True)

        details: dict[str, Any] = {
            "progressive": True,
            "share_stage_weights": self.share_stage_weights,
            "stage1_prediction": stage1_prediction,
            "stage1_details": stage1_details,
            "stage2_details": stage2_details,
            "weights": stage2_details.get("weights"),
            "adaptive_weights": stage2_details.get("adaptive_weights"),
            "fixed_weights": stage2_details.get("fixed_weights"),
            "raw_weight_logits": stage2_details.get("raw_weight_logits"),
            "environment_stats": stage2_details.get("environment_stats"),
            "scene_scores": stage2_details.get("scene_scores"),
            "task_coefficients": stage2_details.get("task_coefficients"),
            "detail_prior": stage2_details.get("detail_prior"),
            "denoise_prior": stage2_details.get("denoise_prior"),
            "directional_priors": stage2_details.get("directional_priors"),
            "blend_map": stage2_details.get("blend_map"),
            "complexity_prior": stage2_details.get("complexity_prior"),
            "learned_gate": stage2_details.get("learned_gate"),
            "sample_offsets": stage2_details.get("sample_offsets"),
            "expert_gates": stage2_details.get("expert_gates"),
            "support_scale": stage2_details.get("support_scale"),
            "anisotropy": stage2_details.get("anisotropy"),
            "direction": stage2_details.get("direction"),
            "anchor_offsets": stage2_details.get("anchor_offsets"),
            "shaped_anchor_offsets": stage2_details.get("shaped_anchor_offsets"),
            "offset_residual": stage2_details.get("offset_residual"),
            "sparse_gate_hr": stage2_details.get("sparse_gate_hr"),
        }
        return output, details


__all__ = ["ProgressiveAdaptiveSparseKernelSRNet"]
