from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from models.adaptive_sparse_kernel_sr import AdaptiveSparseKernelSRNet


class ProgressiveStageAdapter(nn.Module):
    def __init__(
        self,
        num_stages: int,
        num_sparse_experts: int,
        adapter_dim: int = 16,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.enabled = bool(enabled)
        self.num_sparse_experts = int(num_sparse_experts)
        if not self.enabled:
            self.embedding = None
            self.proj = None
            return

        self.embedding = nn.Embedding(num_stages, adapter_dim)
        self.proj = nn.Linear(adapter_dim, 5 + num_sparse_experts)
        nn.init.zeros_(self.embedding.weight)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        stage_index: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        if not self.enabled or self.embedding is None or self.proj is None:
            return {}

        stage_ids = torch.full((batch_size,), int(stage_index), device=device, dtype=torch.long)
        stage_embedding = self.embedding(stage_ids)
        stage_params = self.proj(stage_embedding).to(dtype=dtype)
        offset_gain = (1.0 + 0.15 * torch.tanh(stage_params[:, 0:1])).clamp(0.70, 1.35)
        support_bias = 0.18 * torch.tanh(stage_params[:, 1:2])
        anisotropy_bias = 0.14 * torch.tanh(stage_params[:, 2:3])
        direction_gain = (1.0 + 0.20 * torch.tanh(stage_params[:, 3:4])).clamp(0.75, 1.40)
        sparse_gate_bias = 0.12 * torch.tanh(stage_params[:, 4:5])
        expert_logit_bias = 0.28 * torch.tanh(stage_params[:, 5 : 5 + self.num_sparse_experts])

        if self.embedding.num_embeddings > 1 and int(stage_index) > 0:
            offset_gain = (offset_gain * 0.88).clamp(0.60, 1.20)
            support_bias = support_bias - 0.10
            anisotropy_bias = anisotropy_bias - 0.03
            sparse_gate_bias = sparse_gate_bias - 0.10

        return {
            "offset_gain": offset_gain,
            "support_bias": support_bias,
            "anisotropy_bias": anisotropy_bias,
            "direction_gain": direction_gain,
            "sparse_gate_bias": sparse_gate_bias,
            "expert_logit_bias": expert_logit_bias,
            "offset_limit": torch.full((batch_size, 1), 1.60 if int(stage_index) > 0 else 2.20, device=device, dtype=dtype),
        }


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
        enable_stage_adapters: bool = True,
        stage_adapter_dim: int = 16,
    ) -> None:
        super().__init__()
        if upscale not in {2, 4}:
            raise ValueError(f"ProgressiveAdaptiveSparseKernelSRNet supports x2/x4, got x{upscale}.")

        self.upscale = upscale
        self.share_stage_weights = bool(share_stage_weights)
        self.clamp_intermediate = bool(clamp_intermediate)
        self.enable_stage_adapters = bool(enable_stage_adapters)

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
        self.stage_adapter = ProgressiveStageAdapter(
            num_stages=1 if upscale == 2 else 2,
            num_sparse_experts=num_sparse_experts,
            adapter_dim=stage_adapter_dim,
            enabled=enable_stage_adapters,
        )

    @staticmethod
    def _infer_scale_from_projection_channels(total_channels: int, channels_per_subpixel: int) -> int | None:
        if channels_per_subpixel <= 0 or total_channels % channels_per_subpixel != 0:
            return None
        subpixels = total_channels // channels_per_subpixel
        scale = int(round(math.sqrt(subpixels)))
        if scale * scale != subpixels:
            return None
        return scale

    @staticmethod
    def _downsample_subpixel_tensor(
        tensor: torch.Tensor,
        source_scale: int,
        target_scale: int,
        channels_per_subpixel: int,
    ) -> torch.Tensor | None:
        if source_scale == target_scale:
            return tensor
        if source_scale % target_scale != 0:
            return None
        ratio = source_scale // target_scale
        if tensor.dim() == 1:
            reshaped = tensor.view(source_scale, source_scale, channels_per_subpixel)
            reshaped = reshaped.view(target_scale, ratio, target_scale, ratio, channels_per_subpixel)
            return reshaped.mean(dim=(1, 3)).reshape(target_scale * target_scale * channels_per_subpixel)
        if tensor.dim() == 4:
            out_channels, in_channels, kernel_h, kernel_w = tensor.shape
            reshaped = tensor.view(source_scale, source_scale, channels_per_subpixel, in_channels, kernel_h, kernel_w)
            reshaped = reshaped.view(target_scale, ratio, target_scale, ratio, channels_per_subpixel, in_channels, kernel_h, kernel_w)
            return reshaped.mean(dim=(1, 3)).reshape(target_scale * target_scale * channels_per_subpixel, in_channels, kernel_h, kernel_w)
        return None

    def _remap_projection_tensor(
        self,
        value: torch.Tensor,
        target_shape: torch.Size,
        channels_per_subpixel: int,
    ) -> torch.Tensor | None:
        source_total = int(value.shape[0])
        target_total = int(target_shape[0])
        source_scale = self._infer_scale_from_projection_channels(source_total, channels_per_subpixel)
        target_scale = self._infer_scale_from_projection_channels(target_total, channels_per_subpixel)
        if source_scale is None or target_scale is None:
            return None
        remapped = self._downsample_subpixel_tensor(value, source_scale, target_scale, channels_per_subpixel)
        if remapped is None or tuple(remapped.shape) != tuple(target_shape):
            return None
        return remapped

    def _remap_single_stage_tensor(
        self,
        source_key: str,
        value: torch.Tensor,
        target_key: str,
        target_shape: torch.Size,
    ) -> torch.Tensor | None:
        suffix_to_multiplier = {
            "asrf_head.offset_head.weight": self.stage1_model.num_support_points * 2,
            "asrf_head.offset_head.bias": self.stage1_model.num_support_points * 2,
            "asrf_head.weight_head.weight": self.stage1_model.num_support_points,
            "asrf_head.weight_head.bias": self.stage1_model.num_support_points,
            "asrf_head.expert_head.weight": self.stage1_model.num_sparse_experts,
            "asrf_head.expert_head.bias": self.stage1_model.num_sparse_experts,
            "asrf_head.support_scale_head.weight": 1,
            "asrf_head.support_scale_head.bias": 1,
            "asrf_head.anisotropy_head.weight": 1,
            "asrf_head.anisotropy_head.bias": 1,
            "asrf_head.direction_head.weight": 2,
            "asrf_head.direction_head.bias": 2,
            "asrf_head.sparse_gate_head.weight": 1,
            "asrf_head.sparse_gate_head.bias": 1,
        }
        for suffix, channels_per_subpixel in suffix_to_multiplier.items():
            if not source_key.endswith(suffix) or not target_key.endswith(suffix):
                continue
            return self._remap_projection_tensor(value, target_shape, channels_per_subpixel)
        return None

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
            if not matched:
                for candidate_key in candidate_keys:
                    if candidate_key not in current_state:
                        continue
                    remapped_value = self._remap_single_stage_tensor(
                        source_key=key,
                        value=value,
                        target_key=candidate_key,
                        target_shape=current_state[candidate_key].shape,
                    )
                    if remapped_value is not None:
                        mapped_state[candidate_key] = remapped_value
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
        stage_index: int,
        return_details: bool,
    ):
        stage_context = self.stage_adapter(
            stage_index=stage_index,
            batch_size=x.size(0),
            device=x.device,
            dtype=x.dtype,
        )
        return model(x, return_details=return_details, stage_context=stage_context, **stage_kwargs)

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
            return self._run_stage(self.stage1_model, x, stage_kwargs, stage_index=0, return_details=return_details)

        if not return_details:
            stage1_prediction = self._run_stage(self.stage1_model, x, stage_kwargs, stage_index=0, return_details=False)
            stage1_prediction = self._maybe_clamp(stage1_prediction)
            return self._run_stage(self.stage2_model, stage1_prediction, stage_kwargs, stage_index=1, return_details=False)

        stage1_prediction, stage1_details = self._run_stage(
            self.stage1_model,
            x,
            stage_kwargs,
            stage_index=0,
            return_details=True,
        )
        stage1_prediction = self._maybe_clamp(stage1_prediction)
        output, stage2_details = self._run_stage(
            self.stage2_model,
            stage1_prediction,
            stage_kwargs,
            stage_index=1,
            return_details=True,
        )

        details: dict[str, Any] = {
            "progressive": True,
            "share_stage_weights": self.share_stage_weights,
            "enable_stage_adapters": self.enable_stage_adapters,
            "stage1_prediction": stage1_prediction,
            "stage1_details": stage1_details,
            "stage2_details": stage2_details,
            "stage1_context": stage1_details.get("stage_context") if isinstance(stage1_details, dict) else None,
            "stage2_context": stage2_details.get("stage_context") if isinstance(stage2_details, dict) else None,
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
