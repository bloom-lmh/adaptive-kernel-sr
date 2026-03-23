from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_image_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def list_image_files(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for root in paths:
        root_path = Path(root)
        if not root_path.exists():
            continue
        files.extend([p for p in root_path.rglob("*") if p.is_file() and is_image_file(p)])
    return sorted(files)


def load_image(path: str | Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image).astype(np.float32) / 255.0


def numpy_to_tensor(image: np.ndarray) -> torch.Tensor:
    if image.ndim != 3:
        raise ValueError(f"Expected HWC image, got shape {image.shape}.")
    return torch.from_numpy(image.transpose(2, 0, 1)).float()


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    if tensor.ndim == 4:
        tensor = tensor[0]
    tensor = tensor.detach().cpu().float().clamp(0.0, 1.0)
    return tensor.numpy().transpose(1, 2, 0)


def save_image(image: torch.Tensor | np.ndarray, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(image, torch.Tensor):
        image_np = tensor_to_image(image)
    else:
        image_np = np.clip(image, 0.0, 1.0)
    image_uint8 = (image_np * 255.0).round().astype(np.uint8)
    Image.fromarray(image_uint8).save(output_path)


def mod_crop(image: np.ndarray, scale: int) -> np.ndarray:
    height, width = image.shape[:2]
    cropped_h = height - (height % scale)
    cropped_w = width - (width % scale)
    return image[:cropped_h, :cropped_w, :]
