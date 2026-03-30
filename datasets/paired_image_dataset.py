from __future__ import annotations

import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.degradations import build_lr_image
from utils.image_utils import list_image_files, load_image, mod_crop, numpy_to_tensor


def _reflect_pad(image: np.ndarray, target_size: int) -> np.ndarray:
    height, width = image.shape[:2]
    pad_h = max(0, target_size - height)
    pad_w = max(0, target_size - width)
    if pad_h == 0 and pad_w == 0:
        return image
    return cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)


def _random_crop(image: np.ndarray, crop_size: int, rng: random.Random) -> np.ndarray:
    image = _reflect_pad(image, crop_size)
    height, width = image.shape[:2]
    top = rng.randint(0, height - crop_size)
    left = rng.randint(0, width - crop_size)
    return image[top : top + crop_size, left : left + crop_size, :]


def _crop_with_coordinates(image: np.ndarray, crop_size: int, top: int, left: int) -> np.ndarray:
    return image[top : top + crop_size, left : left + crop_size, :]


def _estimate_patch_difficulty(image: np.ndarray, hard_mining_cfg: dict | None = None) -> float:
    hard_mining_cfg = hard_mining_cfg or {}
    if image.ndim == 3 and image.shape[2] == 3:
        luma = cv2.cvtColor((image * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    else:
        luma = image.astype(np.float32)
    grad_x = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    laplacian = cv2.Laplacian(luma, cv2.CV_32F, ksize=3)

    # Structure coherence helps prioritize long edges, repeated facades, and manga strokes.
    jxx = cv2.GaussianBlur(grad_x * grad_x, (5, 5), 0)
    jyy = cv2.GaussianBlur(grad_y * grad_y, (5, 5), 0)
    jxy = cv2.GaussianBlur(grad_x * grad_y, (5, 5), 0)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-6)

    gradient_energy = np.mean(np.sqrt(grad_x * grad_x + grad_y * grad_y))
    laplacian_energy = np.mean(np.abs(laplacian))
    local_contrast = float(luma.std())
    structure_energy = float(np.mean(coherence) * gradient_energy)
    directional_peak = float(np.mean(np.maximum(np.abs(grad_x), np.abs(grad_y))))
    small_luma = cv2.resize(luma, (64, 64), interpolation=cv2.INTER_AREA)
    window = np.outer(np.hanning(64), np.hanning(64)).astype(np.float32)
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(small_luma * window))).astype(np.float32)
    fft_mag /= float(fft_mag.mean() + 1e-6)
    center = fft_mag.shape[0] // 2
    fft_mag[center - 4 : center + 5, center - 4 : center + 5] = 0.0
    periodicity = float(np.percentile(fft_mag, 99.5) - np.percentile(fft_mag, 90.0))
    edges = cv2.Canny((small_luma * 255.0).astype(np.uint8), 80, 160).astype(np.float32) / 255.0
    stroke_density = float(edges.mean())

    gradient_weight = float(hard_mining_cfg.get("gradient_weight", 1.0))
    laplacian_weight = float(hard_mining_cfg.get("laplacian_weight", 0.5))
    contrast_weight = float(hard_mining_cfg.get("contrast_weight", 0.25))
    structure_weight = float(hard_mining_cfg.get("structure_weight", 0.9))
    directionality_weight = float(hard_mining_cfg.get("directionality_weight", 0.35))
    periodicity_weight = float(hard_mining_cfg.get("periodicity_weight", 0.0))
    stroke_weight = float(hard_mining_cfg.get("stroke_weight", 0.0))

    return float(
        gradient_weight * gradient_energy
        + laplacian_weight * laplacian_energy
        + contrast_weight * local_contrast
        + structure_weight * structure_energy
        + directionality_weight * directional_peak
        + periodicity_weight * periodicity
        + stroke_weight * stroke_density
    )


def _hard_mining_crop(image: np.ndarray, crop_size: int, rng: random.Random, hard_mining_cfg: dict | None) -> np.ndarray:
    if not hard_mining_cfg or not hard_mining_cfg.get("enabled", False):
        return _random_crop(image, crop_size, rng)

    image = _reflect_pad(image, crop_size)
    height, width = image.shape[:2]
    candidate_patches = max(2, int(hard_mining_cfg.get("candidate_patches", 6)))
    random_ratio = float(hard_mining_cfg.get("random_ratio", 0.15))
    if rng.random() < random_ratio:
        return _random_crop(image, crop_size, rng)

    best_patch: np.ndarray | None = None
    best_score = -float("inf")
    for _ in range(candidate_patches):
        top = rng.randint(0, height - crop_size)
        left = rng.randint(0, width - crop_size)
        patch = _crop_with_coordinates(image, crop_size, top, left)
        score = _estimate_patch_difficulty(patch, hard_mining_cfg)
        if score > best_score:
            best_score = score
            best_patch = patch

    if best_patch is None:
        return _random_crop(image, crop_size, rng)
    return best_patch.copy()


def _augment(image: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.5:
        image = np.flip(image, axis=1)
    if rng.random() < 0.5:
        image = np.flip(image, axis=0)
    rotation = rng.randint(0, 3)
    if rotation:
        image = np.rot90(image, rotation)
    return image.copy()


def _canonical_pair_key(stem: str, scale: int) -> str:
    lower_stem = stem.lower()
    lrbi_pattern = re.compile(rf"_lrbi_x{scale}$", re.IGNORECASE)
    generic_scale_pattern = re.compile(rf"(?:_)?x{scale}$", re.IGNORECASE)

    if lrbi_pattern.search(lower_stem):
        return lrbi_pattern.sub("", stem)
    if generic_scale_pattern.search(lower_stem):
        return generic_scale_pattern.sub("", stem)
    return stem


def _resolve_source_repeat(source_path: str | Path, source_repeat_map: dict | None) -> int:
    if not source_repeat_map:
        return 1
    path = Path(source_path)
    candidates = {
        str(path),
        path.as_posix(),
        path.name,
    }
    for key, value in source_repeat_map.items():
        if str(key) in candidates:
            return max(1, int(value))
    return 1


class OnTheFlyTunnelDataset(Dataset):
    def __init__(
        self,
        hr_dirs: list[str] | tuple[str, ...],
        patch_size: int,
        scale: int,
        repeat: int = 1,
        augment: bool = True,
        degradation_preset: str = "tunnel",
        degradation_cfg: dict | None = None,
        hard_mining_cfg: dict | None = None,
        source_repeat_map: dict | None = None,
    ) -> None:
        self.files: list[Path] = []
        for hr_dir in hr_dirs:
            source_files = list_image_files([hr_dir])
            if not source_files:
                continue
            source_repeat = _resolve_source_repeat(hr_dir, source_repeat_map)
            self.files.extend(source_files * source_repeat)
        if not self.files:
            raise FileNotFoundError(f"No HR images found in: {hr_dirs}")
        self.patch_size = patch_size
        self.scale = scale
        self.repeat = max(1, int(repeat))
        self.augment = augment
        self.degradation_preset = degradation_preset
        self.degradation_cfg = degradation_cfg or {}
        self.hard_mining_cfg = hard_mining_cfg or {}

    def __len__(self) -> int:
        return len(self.files) * self.repeat

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        path = self.files[index % len(self.files)]
        hr_image = load_image(path)
        hr_image = mod_crop(hr_image, self.scale)

        rng = random.Random()
        hr_patch = _hard_mining_crop(hr_image, self.patch_size, rng, self.hard_mining_cfg)
        if self.augment:
            hr_patch = _augment(hr_patch, rng)

        lr_patch = build_lr_image(
            hr_patch,
            scale=self.scale,
            preset=self.degradation_preset,
            config=self.degradation_cfg,
            rng=rng,
        )
        return {
            "lr": numpy_to_tensor(lr_patch),
            "hr": numpy_to_tensor(hr_patch),
            "path": str(path),
        }


class PairedImageDataset(Dataset):
    def __init__(self, hr_dir: str, lr_dir: str, scale: int) -> None:
        hr_root = Path(hr_dir)
        lr_root = Path(lr_dir)
        if not hr_root.exists():
            raise FileNotFoundError(f"HR directory not found: {hr_root}")
        if not lr_root.exists():
            raise FileNotFoundError(f"LR directory not found: {lr_root}")

        hr_files = {_canonical_pair_key(path.stem, scale): path for path in list_image_files([hr_root])}
        lr_files = {_canonical_pair_key(path.stem, scale): path for path in list_image_files([lr_root])}
        common_keys = sorted(set(hr_files) & set(lr_files))
        if not common_keys:
            raise FileNotFoundError(f"No matching image pairs found between {hr_root} and {lr_root}")

        self.pairs = [(lr_files[key], hr_files[key]) for key in common_keys]
        self.scale = scale

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        lr_path, hr_path = self.pairs[index]
        lr_image = load_image(lr_path)
        hr_image = load_image(hr_path)

        expected_h = lr_image.shape[0] * self.scale
        expected_w = lr_image.shape[1] * self.scale
        hr_image = hr_image[:expected_h, :expected_w, :]

        return {
            "lr": numpy_to_tensor(lr_image),
            "hr": numpy_to_tensor(hr_image),
            "path": str(lr_path),
            "filename": lr_path.name,
        }
