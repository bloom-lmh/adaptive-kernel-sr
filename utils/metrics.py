from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F


def _rgb_to_y_channel(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.size(1) != 3:
        return tensor
    weights = tensor.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1) / 255.0
    bias = tensor.new_tensor(16.0 / 255.0)
    return (tensor * weights).sum(dim=1, keepdim=True) + bias


def _gaussian(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype)
    coords -= window_size // 2
    gauss = torch.exp(-(coords**2) / (2 * sigma**2))
    return gauss / gauss.sum()


def _create_window(window_size: int, channel: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    kernel_1d = _gaussian(window_size, 1.5, device, dtype).unsqueeze(1)
    kernel_2d = kernel_1d @ kernel_1d.t()
    window = kernel_2d.unsqueeze(0).unsqueeze(0)
    return window.expand(channel, 1, window_size, window_size).contiguous()


def ssim_tensor(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    data_range: float = 1.0,
) -> torch.Tensor:
    channel = prediction.size(1)
    window = _create_window(window_size, channel, prediction.device, prediction.dtype)
    padding = window_size // 2

    mu_pred = F.conv2d(prediction, window, padding=padding, groups=channel)
    mu_target = F.conv2d(target, window, padding=padding, groups=channel)
    mu_pred_sq = mu_pred.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_prod = mu_pred * mu_target

    sigma_pred_sq = F.conv2d(prediction * prediction, window, padding=padding, groups=channel) - mu_pred_sq
    sigma_target_sq = F.conv2d(target * target, window, padding=padding, groups=channel) - mu_target_sq
    sigma_prod = F.conv2d(prediction * target, window, padding=padding, groups=channel) - mu_prod

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mu_prod + c1) * (2 * sigma_prod + c2)
    denominator = (mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2)
    return (numerator / (denominator + 1e-12)).mean(dim=(1, 2, 3))


def _shave_border(tensor: torch.Tensor, border: int) -> torch.Tensor:
    if border <= 0:
        return tensor
    return tensor[..., border:-border, border:-border]


def _match_shape(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    height = min(prediction.shape[-2], target.shape[-2])
    width = min(prediction.shape[-1], target.shape[-1])
    return prediction[..., :height, :width], target[..., :height, :width]


def calculate_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    shave_border: int = 0,
    data_range: float = 1.0,
    metric_space: str = "rgb",
) -> float:
    prediction, target = _match_shape(prediction, target)
    if metric_space.lower() == "y":
        prediction = _rgb_to_y_channel(prediction)
        target = _rgb_to_y_channel(target)
    prediction = _shave_border(prediction, shave_border)
    target = _shave_border(target, shave_border)
    mse = torch.mean((prediction - target) ** 2).item()
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((data_range**2) / mse)


def calculate_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    shave_border: int = 0,
    data_range: float = 1.0,
    metric_space: str = "rgb",
) -> float:
    prediction, target = _match_shape(prediction, target)
    if metric_space.lower() == "y":
        prediction = _rgb_to_y_channel(prediction)
        target = _rgb_to_y_channel(target)
    prediction = _shave_border(prediction, shave_border)
    target = _shave_border(target, shave_border)
    return ssim_tensor(prediction, target, data_range=data_range).mean().item()


class LPIPSMetric:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.available = False
        self.reason = ""
        self.metric = None
        try:
            import lpips  # type: ignore

            self.metric = lpips.LPIPS(net="alex").to(device)
            self.metric.eval()
            self.available = True
        except Exception as exc:  # pragma: no cover - fallback path
            self.reason = str(exc)

    @torch.no_grad()
    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> float:
        if not self.available or self.metric is None:
            return float("nan")
        prediction, target = _match_shape(prediction, target)
        prediction = prediction.clamp(0.0, 1.0) * 2.0 - 1.0
        target = target.clamp(0.0, 1.0) * 2.0 - 1.0
        return float(self.metric(prediction, target).mean().item())


@torch.no_grad()
def benchmark_latency(
    model: torch.nn.Module,
    example_input: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    runs: int = 30,
    use_amp: bool = False,
    forward_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    inference_fn = forward_fn if forward_fn is not None else model

    for _ in range(max(0, warmup)):
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            _ = inference_fn(example_input)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    timings: list[float] = []
    for _ in range(max(1, runs)):
        start = time.perf_counter()
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            _ = inference_fn(example_input)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter() - start) * 1000.0)

    mean_ms = sum(timings) / len(timings)
    fps = 1000.0 / mean_ms if mean_ms > 0 else float("inf")
    return {"latency_ms": mean_ms, "fps": fps}


@torch.no_grad()
def profile_flops(
    model: torch.nn.Module,
    example_input: torch.Tensor,
) -> dict[str, float]:
    try:
        from thop import profile  # type: ignore

        flops, params = profile(model, inputs=(example_input,), verbose=False)
        return {"flops": float(flops), "profiled_params": float(params)}
    except Exception:  # pragma: no cover - fallback path
        return {"flops": float("nan"), "profiled_params": float("nan")}


def summarize_image_quality(
    prediction: torch.Tensor,
    target: torch.Tensor,
    shave_border: int = 0,
    data_range: float = 1.0,
    lpips_metric: LPIPSMetric | None = None,
    metric_space: str = "rgb",
) -> dict[str, float]:
    metrics = {
        "psnr": calculate_psnr(
            prediction,
            target,
            shave_border=shave_border,
            data_range=data_range,
            metric_space=metric_space,
        ),
        "ssim": calculate_ssim(
            prediction,
            target,
            shave_border=shave_border,
            data_range=data_range,
            metric_space=metric_space,
        ),
    }
    metrics["lpips"] = lpips_metric(prediction, target) if lpips_metric is not None else float("nan")
    return metrics


def sanitize_metric_dict(metrics: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            sanitized[key] = None
        else:
            sanitized[key] = value
    return sanitized


__all__ = [
    "LPIPSMetric",
    "benchmark_latency",
    "calculate_psnr",
    "calculate_ssim",
    "profile_flops",
    "sanitize_metric_dict",
    "ssim_tensor",
    "summarize_image_quality",
]
