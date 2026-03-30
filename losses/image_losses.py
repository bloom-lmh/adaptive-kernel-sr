from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.metrics import ssim_tensor


def rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    if x.size(1) == 1:
        return x
    weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (x[:, :3] * weights).sum(dim=1, keepdim=True)


def rgb_to_y_metric(x: torch.Tensor) -> torch.Tensor:
    if x.size(1) != 3:
        return x
    weights = x.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1) / 255.0
    bias = x.new_tensor(16.0 / 255.0)
    return (x[:, :3] * weights).sum(dim=1, keepdim=True) + bias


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


class YSSIMLoss(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim_tensor(rgb_to_y_metric(prediction), rgb_to_y_metric(target)).mean()


class LaplacianLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("kernel", kernel.view(1, 1, 3, 3))

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_luma = rgb_to_luma(prediction)
        target_luma = rgb_to_luma(target)
        pred_response = F.conv2d(pred_luma, self.kernel, padding=1)
        target_response = F.conv2d(target_luma, self.kernel, padding=1)
        return F.l1_loss(pred_response, target_response)


class FrequencyLoss(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_luma = rgb_to_luma(prediction)
        target_luma = rgb_to_luma(target)
        pred_fft = torch.fft.rfft2(pred_luma, norm="ortho")
        target_fft = torch.fft.rfft2(target_luma, norm="ortho")
        pred_mag = torch.log1p(pred_fft.abs())
        target_mag = torch.log1p(target_fft.abs())
        return F.l1_loss(pred_mag, target_mag)


class LocalContrastLoss(nn.Module):
    def __init__(self, window_size: int = 5) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.padding = self.window_size // 2

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_y = rgb_to_y_metric(prediction)
        target_y = rgb_to_y_metric(target)
        pred_mean = F.avg_pool2d(pred_y, self.window_size, stride=1, padding=self.padding)
        target_mean = F.avg_pool2d(target_y, self.window_size, stride=1, padding=self.padding)
        pred_var = F.avg_pool2d(pred_y * pred_y, self.window_size, stride=1, padding=self.padding) - pred_mean.pow(2)
        target_var = (
            F.avg_pool2d(target_y * target_y, self.window_size, stride=1, padding=self.padding) - target_mean.pow(2)
        )
        pred_std = torch.sqrt(pred_var.clamp_min(1e-6))
        target_std = torch.sqrt(target_var.clamp_min(1e-6))
        return F.l1_loss(pred_std, target_std)


class DirectionalStructureLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kernel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) / 8.0
        kernel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) / 8.0
        self.register_buffer("kernel_x", kernel_x.view(1, 1, 3, 3))
        self.register_buffer("kernel_y", kernel_y.view(1, 1, 3, 3))

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_y = rgb_to_y_metric(prediction)
        target_y = rgb_to_y_metric(target)
        pred_grad_x = F.conv2d(pred_y, self.kernel_x, padding=1)
        pred_grad_y = F.conv2d(pred_y, self.kernel_y, padding=1)
        target_grad_x = F.conv2d(target_y, self.kernel_x, padding=1)
        target_grad_y = F.conv2d(target_y, self.kernel_y, padding=1)

        pred_mag = torch.sqrt(pred_grad_x.pow(2) + pred_grad_y.pow(2) + 1e-6)
        target_mag = torch.sqrt(target_grad_x.pow(2) + target_grad_y.pow(2) + 1e-6)
        pred_dir = torch.cat([pred_grad_x, pred_grad_y], dim=1) / pred_mag.clamp_min(1e-4)
        target_dir = torch.cat([target_grad_x, target_grad_y], dim=1) / target_mag.clamp_min(1e-4)
        cosine = (pred_dir * target_dir).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)

        # Weight orientation consistency by target edge strength to emphasize structural strokes.
        direction_loss = ((1.0 - cosine) * target_mag).mean()
        magnitude_loss = F.l1_loss(pred_mag, target_mag)
        return 0.6 * magnitude_loss + 0.4 * direction_loss


class StructureFidelityLoss(nn.Module):
    def __init__(self, contrast_window_size: int = 5) -> None:
        super().__init__()
        kernel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) / 8.0
        kernel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) / 8.0
        laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        self.register_buffer("kernel_x", kernel_x.view(1, 1, 3, 3))
        self.register_buffer("kernel_y", kernel_y.view(1, 1, 3, 3))
        self.register_buffer("laplacian", laplacian.view(1, 1, 3, 3))
        self.contrast_window_size = int(contrast_window_size)
        self.contrast_padding = self.contrast_window_size // 2

    @staticmethod
    def _normalize_map(x: torch.Tensor) -> torch.Tensor:
        min_value = x.amin(dim=(2, 3), keepdim=True)
        max_value = x.amax(dim=(2, 3), keepdim=True)
        return (x - min_value) / (max_value - min_value + 1e-6)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_y = rgb_to_y_metric(prediction)
        target_y = rgb_to_y_metric(target)

        grad_x = F.conv2d(target_y, self.kernel_x, padding=1)
        grad_y = F.conv2d(target_y, self.kernel_y, padding=1)
        lap = F.conv2d(target_y, self.laplacian, padding=1).abs()
        grad_mag = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)

        local_mean = F.avg_pool2d(target_y, self.contrast_window_size, stride=1, padding=self.contrast_padding)
        local_var = (
            F.avg_pool2d(target_y * target_y, self.contrast_window_size, stride=1, padding=self.contrast_padding)
            - local_mean.pow(2)
        )
        local_std = torch.sqrt(local_var.clamp_min(1e-6))

        structure_focus = (
            0.55 * self._normalize_map(grad_mag)
            + 0.25 * self._normalize_map(lap)
            + 0.20 * self._normalize_map(local_std)
        ).clamp(0.0, 1.0)
        weights = 1.0 + 2.5 * structure_focus
        return (weights * (pred_y - target_y).abs()).mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        pixel_weight: float = 1.0,
        luma_weight: float = 0.0,
        ssim_weight: float = 0.1,
        y_ssim_weight: float = 0.0,
        edge_weight: float = 0.05,
        contrast_weight: float = 0.0,
        directional_weight: float = 0.0,
        structure_fidelity_weight: float = 0.0,
        laplacian_weight: float = 0.0,
        frequency_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.pixel_weight = pixel_weight
        self.luma_weight = luma_weight
        self.ssim_weight = ssim_weight
        self.y_ssim_weight = y_ssim_weight
        self.edge_weight = edge_weight
        self.contrast_weight = contrast_weight
        self.directional_weight = directional_weight
        self.structure_fidelity_weight = structure_fidelity_weight
        self.laplacian_weight = laplacian_weight
        self.frequency_weight = frequency_weight
        self.edge_loss = EdgeLoss()
        self.ssim_loss = SSIMLoss()
        self.y_ssim_loss = YSSIMLoss()
        self.local_contrast_loss = LocalContrastLoss()
        self.directional_structure_loss = DirectionalStructureLoss()
        self.structure_fidelity_loss = StructureFidelityLoss()
        self.laplacian_loss = LaplacianLoss()
        self.frequency_loss = FrequencyLoss()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        prediction = prediction.clamp(0.0, 1.0)
        pixel = F.l1_loss(prediction, target)
        luma = F.l1_loss(rgb_to_luma(prediction), rgb_to_luma(target))
        ssim = self.ssim_loss(prediction, target)
        y_ssim = self.y_ssim_loss(prediction, target)
        edge = self.edge_loss(prediction, target)
        contrast = self.local_contrast_loss(prediction, target)
        directional = self.directional_structure_loss(prediction, target)
        structure_fidelity = self.structure_fidelity_loss(prediction, target)
        laplacian = self.laplacian_loss(prediction, target)
        frequency = self.frequency_loss(prediction, target)
        total = (
            self.pixel_weight * pixel
            + self.luma_weight * luma
            + self.ssim_weight * ssim
            + self.y_ssim_weight * y_ssim
            + self.edge_weight * edge
            + self.contrast_weight * contrast
            + self.directional_weight * directional
            + self.structure_fidelity_weight * structure_fidelity
            + self.laplacian_weight * laplacian
            + self.frequency_weight * frequency
        )
        return {
            "loss": total,
            "pixel_loss": pixel.detach(),
            "luma_loss": luma.detach(),
            "ssim_loss": ssim.detach(),
            "y_ssim_loss": y_ssim.detach(),
            "edge_loss": edge.detach(),
            "contrast_loss": contrast.detach(),
            "directional_loss": directional.detach(),
            "structure_fidelity_loss": structure_fidelity.detach(),
            "laplacian_loss": laplacian.detach(),
            "frequency_loss": frequency.detach(),
        }


class DistillationLoss(nn.Module):
    def __init__(
        self,
        image_weight: float = 0.0,
        luma_weight: float = 0.0,
        edge_weight: float = 0.0,
        weight_weight: float = 0.0,
        adaptive_weight_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.image_weight = image_weight
        self.luma_weight = luma_weight
        self.edge_weight = edge_weight
        self.weight_weight = weight_weight
        self.adaptive_weight_weight = adaptive_weight_weight
        self.edge_loss = EdgeLoss()

    def forward(
        self,
        student_prediction: torch.Tensor,
        teacher_prediction: torch.Tensor,
        student_details: dict[str, torch.Tensor] | None = None,
        teacher_details: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        zero = student_prediction.new_tensor(0.0)
        image = F.l1_loss(student_prediction, teacher_prediction) if self.image_weight > 0 else zero
        luma = (
            F.l1_loss(rgb_to_luma(student_prediction), rgb_to_luma(teacher_prediction))
            if self.luma_weight > 0
            else zero
        )
        edge = self.edge_loss(student_prediction, teacher_prediction) if self.edge_weight > 0 else zero

        weights = zero
        adaptive = zero
        if student_details is not None and teacher_details is not None:
            student_weights = student_details.get("weights")
            teacher_weights = teacher_details.get("weights")
            if (
                self.weight_weight > 0
                and isinstance(student_weights, torch.Tensor)
                and isinstance(teacher_weights, torch.Tensor)
                and student_weights.shape == teacher_weights.shape
            ):
                weights = F.l1_loss(student_weights, teacher_weights)

            student_adaptive = student_details.get("adaptive_weights")
            teacher_adaptive = teacher_details.get("adaptive_weights")
            if (
                self.adaptive_weight_weight > 0
                and isinstance(student_adaptive, torch.Tensor)
                and isinstance(teacher_adaptive, torch.Tensor)
                and student_adaptive.shape == teacher_adaptive.shape
            ):
                adaptive = F.l1_loss(student_adaptive, teacher_adaptive)

        total = (
            self.image_weight * image
            + self.luma_weight * luma
            + self.edge_weight * edge
            + self.weight_weight * weights
            + self.adaptive_weight_weight * adaptive
        )
        return {
            "loss": total,
            "image_loss": image.detach(),
            "luma_loss": luma.detach(),
            "edge_loss": edge.detach(),
            "weight_loss": weights.detach(),
            "adaptive_weight_loss": adaptive.detach(),
        }
