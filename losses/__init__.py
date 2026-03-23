from __future__ import annotations

from losses.image_losses import CombinedLoss


def build_loss(config: dict) -> CombinedLoss:
    return CombinedLoss(
        pixel_weight=config.get("pixel_weight", 1.0),
        luma_weight=config.get("luma_weight", 0.0),
        ssim_weight=config.get("ssim_weight", 0.1),
        edge_weight=config.get("edge_weight", 0.05),
        laplacian_weight=config.get("laplacian_weight", 0.0),
        frequency_weight=config.get("frequency_weight", 0.0),
    )


__all__ = ["CombinedLoss", "build_loss"]
