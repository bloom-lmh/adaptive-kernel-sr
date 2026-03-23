from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.metrics import ssim_tensor


class EdgeLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kernel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) / 8.0
        kernel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) / 8.0
        self.register_buffer("kernel_x", kernel_x.view(1, 1, 3, 3))
        self.register_buffer("kernel_y", kernel_y.view(1, 1, 3, 3))

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        channels = prediction.size(1)
        kernel_x = self.kernel_x.repeat(channels, 1, 1, 1)
        kernel_y = self.kernel_y.repeat(channels, 1, 1, 1)
        pred_grad_x = F.conv2d(prediction, kernel_x, padding=1, groups=channels)
        pred_grad_y = F.conv2d(prediction, kernel_y, padding=1, groups=channels)
        target_grad_x = F.conv2d(target, kernel_x, padding=1, groups=channels)
        target_grad_y = F.conv2d(target, kernel_y, padding=1, groups=channels)
        pred_edges = torch.sqrt(pred_grad_x.pow(2) + pred_grad_y.pow(2) + 1e-6)
        target_edges = torch.sqrt(target_grad_x.pow(2) + target_grad_y.pow(2) + 1e-6)
        return F.l1_loss(pred_edges, target_edges)


class SSIMLoss(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim_tensor(prediction, target).mean()


class CombinedLoss(nn.Module):
    def __init__(self, pixel_weight: float = 1.0, ssim_weight: float = 0.1, edge_weight: float = 0.05) -> None:
        super().__init__()
        self.pixel_weight = pixel_weight
        self.ssim_weight = ssim_weight
        self.edge_weight = edge_weight
        self.edge_loss = EdgeLoss()
        self.ssim_loss = SSIMLoss()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        prediction = prediction.clamp(0.0, 1.0)
        pixel = F.l1_loss(prediction, target)
        ssim = self.ssim_loss(prediction, target)
        edge = self.edge_loss(prediction, target)
        total = self.pixel_weight * pixel + self.ssim_weight * ssim + self.edge_weight * edge
        return {
            "loss": total,
            "pixel_loss": pixel.detach(),
            "ssim_loss": ssim.detach(),
            "edge_loss": edge.detach(),
        }
