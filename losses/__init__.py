from __future__ import annotations

from losses.image_losses import CombinedLoss, DistillationLoss


def build_loss(config: dict) -> CombinedLoss:
    return CombinedLoss(
        pixel_weight=config.get("pixel_weight", 1.0),
        luma_weight=config.get("luma_weight", 0.0),
        ssim_weight=config.get("ssim_weight", 0.1),
        y_ssim_weight=config.get("y_ssim_weight", 0.0),
        edge_weight=config.get("edge_weight", 0.05),
        contrast_weight=config.get("contrast_weight", 0.0),
        directional_weight=config.get("directional_weight", 0.0),
        structure_fidelity_weight=config.get("structure_fidelity_weight", 0.0),
        laplacian_weight=config.get("laplacian_weight", 0.0),
        frequency_weight=config.get("frequency_weight", 0.0),
    )


def build_distillation_loss(config: dict | None) -> DistillationLoss | None:
    if not config or not config.get("enabled", False):
        return None
    return DistillationLoss(
        image_weight=config.get("image_weight", 0.0),
        luma_weight=config.get("luma_weight", 0.0),
        edge_weight=config.get("edge_weight", 0.0),
        weight_weight=config.get("weight_weight", 0.0),
        adaptive_weight_weight=config.get("adaptive_weight_weight", 0.0),
    )


__all__ = ["CombinedLoss", "DistillationLoss", "build_loss", "build_distillation_loss"]
