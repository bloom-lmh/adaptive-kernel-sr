from __future__ import annotations

from losses.image_losses import CombinedLoss


def build_loss(config: dict) -> CombinedLoss:
    return CombinedLoss(
        pixel_weight=config.get("pixel_weight", 1.0),
        ssim_weight=config.get("ssim_weight", 0.1),
        edge_weight=config.get("edge_weight", 0.05),
    )


__all__ = ["CombinedLoss", "build_loss"]
