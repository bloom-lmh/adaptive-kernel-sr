from __future__ import annotations

from models.adaptive_sparse_kernel_sr import AdaptiveSparseKernelSRNet
from models.progressive_adaptive_sparse_kernel_sr import ProgressiveAdaptiveSparseKernelSRNet
from models.progressive_tunnel_adaptive_sr import ProgressiveKernelSRNet
from models.reconstruction import DifferentiableBicubicReconstructionLayer
from models.sparse_reconstruction import DifferentiableSparseReconstructionLayer
from models.tunnel_adaptive_sr import ABLATION_TO_RECONSTRUCTION, TunnelAdaptiveSRNet


def build_model(
    config: dict,
) -> TunnelAdaptiveSRNet | ProgressiveKernelSRNet | AdaptiveSparseKernelSRNet | ProgressiveAdaptiveSparseKernelSRNet:
    name = config.get("name", "TunnelAdaptiveSRNet")
    if name not in {
        "TunnelAdaptiveSRNet",
        "ProgressiveKernelSRNet",
        "AdaptiveSparseKernelSRNet",
        "ProgressiveAdaptiveSparseKernelSRNet",
    }:
        raise ValueError(f"Unsupported model name: {name}")
    legacy_mode = config.get("mode", "")
    legacy_to_ablation = {
        "fixed_bicubic": "bicubic_only",
        "learned_weight": "weight_predictor",
        "hybrid": "hybrid_router",
    }
    if name == "AdaptiveSparseKernelSRNet":
        return AdaptiveSparseKernelSRNet(
            in_channels=config.get("in_channels", 3),
            out_channels=config.get("out_channels", 3),
            feat_channels=config.get("feat_channels", 48),
            cond_dim=config.get("cond_dim", 32),
            num_blocks=config.get("num_blocks", 8),
            upscale=config.get("upscale", 4),
            ablation_mode=config.get("ablation_mode", legacy_to_ablation.get(legacy_mode, "hybrid_router")),
            cubic_a=config.get("cubic_a", -0.75),
            padding_mode=config.get("padding_mode", "reflect"),
            router_prior_mix=config.get("router_prior_mix", 0.5),
            complexity_temperature=config.get("complexity_temperature", 6.0),
            default_task_mode=config.get("default_task_mode", "auto"),
            enable_sharpen_head=config.get("enable_sharpen_head", True),
            enable_denoise_head=config.get("enable_denoise_head", True),
            sr_strength=config.get("sr_strength", 1.0),
            sharpen_strength=config.get("sharpen_strength", 0.35),
            denoise_strength=config.get("denoise_strength", 0.35),
            env_strength=config.get("env_strength", 0.25),
            backbone_type=config.get("backbone_type", "distillation"),
            distillation_rate=config.get("distillation_rate", 0.5),
            num_support_points=config.get("num_support_points", 8),
            num_sparse_experts=config.get("num_sparse_experts", 4),
            max_sparse_offset=config.get("max_sparse_offset", 0.75),
            base_support_scale=config.get("base_support_scale", 1.1),
            expert_temperature=config.get("expert_temperature", 1.0),
            texture_expert_boost=config.get("texture_expert_boost", 0.0),
            line_expert_boost=config.get("line_expert_boost", 0.0),
            structure_gate_boost=config.get("structure_gate_boost", 0.0),
            enable_structure_adapter=config.get("enable_structure_adapter", False),
            structure_adapter_hidden_dim=config.get("structure_adapter_hidden_dim", 24),
            structure_adapter_expert_scale=config.get("structure_adapter_expert_scale", 0.0),
            structure_adapter_gate_scale=config.get("structure_adapter_gate_scale", 0.0),
            structure_adapter_weight_scale=config.get("structure_adapter_weight_scale", 0.0),
            enable_residual_refiner=config.get("enable_residual_refiner", False),
            residual_refiner_hidden_dim=config.get("residual_refiner_hidden_dim", 24),
            residual_refiner_expert_scale=config.get("residual_refiner_expert_scale", 0.0),
            residual_refiner_gate_scale=config.get("residual_refiner_gate_scale", 0.0),
            residual_refiner_weight_scale=config.get("residual_refiner_weight_scale", 0.0),
            residual_refiner_offset_scale=config.get("residual_refiner_offset_scale", 0.0),
            residual_refiner_mix_scale=config.get("residual_refiner_mix_scale", 0.0),
        )
    if name == "ProgressiveAdaptiveSparseKernelSRNet":
        return ProgressiveAdaptiveSparseKernelSRNet(
            in_channels=config.get("in_channels", 3),
            out_channels=config.get("out_channels", 3),
            feat_channels=config.get("feat_channels", 48),
            cond_dim=config.get("cond_dim", 32),
            num_blocks=config.get("num_blocks", 8),
            upscale=config.get("upscale", 4),
            ablation_mode=config.get("ablation_mode", legacy_to_ablation.get(legacy_mode, "hybrid_router")),
            cubic_a=config.get("cubic_a", -0.75),
            padding_mode=config.get("padding_mode", "reflect"),
            router_prior_mix=config.get("router_prior_mix", 0.5),
            complexity_temperature=config.get("complexity_temperature", 6.0),
            default_task_mode=config.get("default_task_mode", "auto"),
            enable_sharpen_head=config.get("enable_sharpen_head", True),
            enable_denoise_head=config.get("enable_denoise_head", True),
            sr_strength=config.get("sr_strength", 1.0),
            sharpen_strength=config.get("sharpen_strength", 0.35),
            denoise_strength=config.get("denoise_strength", 0.35),
            env_strength=config.get("env_strength", 0.25),
            backbone_type=config.get("backbone_type", "distillation"),
            distillation_rate=config.get("distillation_rate", 0.5),
            num_support_points=config.get("num_support_points", 8),
            num_sparse_experts=config.get("num_sparse_experts", 4),
            max_sparse_offset=config.get("max_sparse_offset", 0.75),
            base_support_scale=config.get("base_support_scale", 1.1),
            share_stage_weights=config.get("share_stage_weights", False),
            clamp_intermediate=config.get("clamp_intermediate", True),
            enable_stage_adapters=config.get("enable_stage_adapters", True),
            stage_adapter_dim=config.get("stage_adapter_dim", 16),
        )
    model_cls = TunnelAdaptiveSRNet if name == "TunnelAdaptiveSRNet" else ProgressiveKernelSRNet
    return model_cls(
        in_channels=config.get("in_channels", 3),
        out_channels=config.get("out_channels", 3),
        feat_channels=config.get("feat_channels", 48),
        cond_dim=config.get("cond_dim", 32),
        num_blocks=config.get("num_blocks", 8),
        upscale=config.get("upscale", 4),
        ablation_mode=config.get("ablation_mode", legacy_to_ablation.get(legacy_mode, "hybrid_router")),
        cubic_a=config.get("cubic_a", -0.75),
        padding_mode=config.get("padding_mode", "reflect"),
        router_prior_mix=config.get("router_prior_mix", 0.5),
        complexity_temperature=config.get("complexity_temperature", 6.0),
        default_task_mode=config.get("default_task_mode", "auto"),
        enable_sharpen_head=config.get("enable_sharpen_head", True),
        enable_denoise_head=config.get("enable_denoise_head", True),
        sr_strength=config.get("sr_strength", 1.0),
        sharpen_strength=config.get("sharpen_strength", 0.35),
        denoise_strength=config.get("denoise_strength", 0.35),
        env_strength=config.get("env_strength", 0.25),
        residual_scale=config.get("residual_scale", 0.1),
        backbone_type=config.get("backbone_type", "distillation"),
        distillation_rate=config.get("distillation_rate", 0.5),
        weight_head_type=config.get("weight_head_type", "basis"),
        num_kernel_bases=config.get("num_kernel_bases", 10),
        detail_modulation_strength=config.get("detail_modulation_strength", 0.0),
        directional_prior_strength=config.get("directional_prior_strength", 0.55),
        directional_fusion_mode=config.get("directional_fusion_mode", "blend"),
        directional_residual_strength=config.get("directional_residual_strength", 0.35),
    )


__all__ = [
    "ABLATION_TO_RECONSTRUCTION",
    "AdaptiveSparseKernelSRNet",
    "DifferentiableBicubicReconstructionLayer",
    "DifferentiableSparseReconstructionLayer",
    "ProgressiveAdaptiveSparseKernelSRNet",
    "ProgressiveKernelSRNet",
    "TunnelAdaptiveSRNet",
    "build_model",
]
