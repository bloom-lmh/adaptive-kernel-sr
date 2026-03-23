from __future__ import annotations

import random
from typing import Any

import cv2
import numpy as np
from PIL import Image


DEFAULT_DEGRADATION_CONFIG: dict[str, Any] = {
    "low_light_prob": 0.9,
    "noise_prob": 0.9,
    "blur_prob": 0.85,
    "jpeg_prob": 0.7,
    "haze_prob": 0.35,
    "low_light_gamma_min": 1.4,
    "low_light_gamma_max": 3.0,
    "low_light_gain_min": 0.65,
    "low_light_gain_max": 1.0,
    "noise_std_min": 0.0,
    "noise_std_max": 0.03,
    "poisson_peak_min": 30.0,
    "poisson_peak_max": 120.0,
    "blur_kernel_min": 3,
    "blur_kernel_max": 11,
    "blur_sigma_min": 0.2,
    "blur_sigma_max": 2.2,
    "motion_blur_prob": 0.25,
    "jpeg_quality_min": 35,
    "jpeg_quality_max": 95,
    "haze_strength_min": 0.08,
    "haze_strength_max": 0.28,
}


def _merge_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = DEFAULT_DEGRADATION_CONFIG.copy()
    if config:
        merged.update(config)
    return merged


def _rng_to_numpy(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.randint(0, 2**32 - 1))


def _clip01(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def _to_pil(image: np.ndarray) -> Image.Image:
    image_uint8 = (_clip01(image) * 255.0).round().astype(np.uint8)
    return Image.fromarray(image_uint8)


def bicubic_resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(_to_pil(image).resize(size, Image.BICUBIC)).astype(np.float32) / 255.0


def _random_odd(minimum: int, maximum: int, rng: random.Random) -> int:
    value = rng.randint(minimum, maximum)
    if value % 2 == 0:
        value += 1
    return max(3, value)


def random_gaussian_blur(image: np.ndarray, config: dict[str, Any], rng: random.Random) -> np.ndarray:
    kernel = _random_odd(config["blur_kernel_min"], config["blur_kernel_max"], rng)
    sigma = rng.uniform(config["blur_sigma_min"], config["blur_sigma_max"])
    return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)


def random_motion_blur(image: np.ndarray, config: dict[str, Any], rng: random.Random) -> np.ndarray:
    kernel = _random_odd(3, max(3, config["blur_kernel_max"]), rng)
    line = np.zeros((kernel, kernel), dtype=np.float32)
    line[kernel // 2, :] = 1.0
    angle = rng.uniform(0.0, 180.0)
    matrix = cv2.getRotationMatrix2D((kernel / 2 - 0.5, kernel / 2 - 0.5), angle, 1.0)
    kernel_rot = cv2.warpAffine(line, matrix, (kernel, kernel))
    kernel_rot /= np.sum(kernel_rot) + 1e-8
    return cv2.filter2D(image, -1, kernel_rot)


def apply_random_blur(image: np.ndarray, config: dict[str, Any], rng: random.Random) -> np.ndarray:
    if rng.random() < config["motion_blur_prob"]:
        return random_motion_blur(image, config, rng)
    return random_gaussian_blur(image, config, rng)


def random_low_light(image: np.ndarray, config: dict[str, Any], rng: random.Random) -> np.ndarray:
    gamma = rng.uniform(config["low_light_gamma_min"], config["low_light_gamma_max"])
    gain = rng.uniform(config["low_light_gain_min"], config["low_light_gain_max"])
    color_bias = np.array(
        [
            rng.uniform(0.95, 1.05),
            rng.uniform(0.93, 1.03),
            rng.uniform(0.9, 1.02),
        ],
        dtype=np.float32,
    )
    adjusted = gain * np.power(_clip01(image), gamma)
    adjusted = adjusted * color_bias.reshape(1, 1, 3)
    return _clip01(adjusted)


def random_noise(image: np.ndarray, config: dict[str, Any], rng: random.Random) -> np.ndarray:
    np_rng = _rng_to_numpy(rng)
    gaussian_std = rng.uniform(config["noise_std_min"], config["noise_std_max"])
    gaussian_noise = np_rng.normal(0.0, gaussian_std, size=image.shape).astype(np.float32)

    peak = rng.uniform(config["poisson_peak_min"], config["poisson_peak_max"])
    poisson_noise = np_rng.poisson(_clip01(image) * peak).astype(np.float32) / peak - _clip01(image)
    noisy = image + gaussian_noise + 0.5 * poisson_noise
    return _clip01(noisy)


def random_jpeg(image: np.ndarray, config: dict[str, Any], rng: random.Random) -> np.ndarray:
    quality = int(rng.uniform(config["jpeg_quality_min"], config["jpeg_quality_max"]))
    bgr_image = cv2.cvtColor((_clip01(image) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        return image
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return _clip01(decoded)


def random_haze(image: np.ndarray, config: dict[str, Any], rng: random.Random) -> np.ndarray:
    height, width = image.shape[:2]
    np_rng = _rng_to_numpy(rng)
    fog = np_rng.random((height, width, 1), dtype=np.float32)
    sigma = max(height, width) / 14.0
    fog = cv2.GaussianBlur(fog, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if fog.ndim == 2:
        fog = fog[..., None]
    fog = fog / (fog.max() + 1e-6)
    strength = rng.uniform(config["haze_strength_min"], config["haze_strength_max"])
    airlight = np.full_like(image, rng.uniform(0.85, 1.0), dtype=np.float32)
    hazy = image * (1.0 - strength * fog) + airlight * (strength * fog)
    return _clip01(hazy)


def random_tunnel_degradation(
    hr_image: np.ndarray,
    scale: int,
    config: dict[str, Any] | None = None,
    rng: random.Random | None = None,
) -> np.ndarray:
    if rng is None:
        rng = random.Random()
    cfg = _merge_config(config)
    degraded = _clip01(hr_image.copy())

    if rng.random() < cfg["blur_prob"]:
        degraded = apply_random_blur(degraded, cfg, rng)
    if rng.random() < cfg["low_light_prob"]:
        degraded = random_low_light(degraded, cfg, rng)

    lr_h = max(1, degraded.shape[0] // scale)
    lr_w = max(1, degraded.shape[1] // scale)
    degraded = bicubic_resize(degraded, (lr_w, lr_h))

    if rng.random() < cfg["noise_prob"]:
        degraded = random_noise(degraded, cfg, rng)
    if rng.random() < cfg["haze_prob"]:
        degraded = random_haze(degraded, cfg, rng)
    if rng.random() < cfg["jpeg_prob"]:
        degraded = random_jpeg(degraded, cfg, rng)
    return _clip01(degraded)


def build_lr_image(
    hr_image: np.ndarray,
    scale: int,
    preset: str = "tunnel",
    config: dict[str, Any] | None = None,
    rng: random.Random | None = None,
) -> np.ndarray:
    if preset == "bicubic":
        lr_h = max(1, hr_image.shape[0] // scale)
        lr_w = max(1, hr_image.shape[1] // scale)
        return bicubic_resize(hr_image, (lr_w, lr_h))
    if preset == "tunnel":
        return random_tunnel_degradation(hr_image, scale=scale, config=config, rng=rng)
    raise ValueError(f"Unsupported preset: {preset}")
