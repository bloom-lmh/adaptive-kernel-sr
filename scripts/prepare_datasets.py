from __future__ import annotations

import argparse
import random
import re
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.degradations import DEFAULT_DEGRADATION_CONFIG, build_lr_image
from utils.image_utils import ensure_dir, list_image_files, load_image, mod_crop, save_image

try:
    import gdown
except ImportError:  # pragma: no cover - optional dependency for Google Drive mirrors
    gdown = None


DATASET_URLS = {
    "div2k_train_hr": [
        "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    ],
    "div2k_valid_hr": [
        "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
    ],
    "flickr2k": [
        "https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar",
        "https://huggingface.co/datasets/goodfellowliu/Flickr2K/resolve/main/Flickr2K.zip",
    ],
    "df2k_train": [
        "https://drive.google.com/file/d/1TubDkirxl4qAWelfOnpwaSKoj3KLAIG4/view?usp=share_link",
    ],
    "sr_benchmark": [
        "https://drive.google.com/file/d/1yMbItvFKVaCT93yPWmlP3883XtJ-wSee/view?usp=sharing",
    ],
}

NORMALIZED_DATASET_DIRS = {
    "div2k_train_hr": "DIV2K_train_HR",
    "div2k_valid_hr": "DIV2K_valid_HR",
    "flickr2k": "Flickr2K_HR",
    "df2k_train": "DF2K",
    "sr_benchmark": "benchmark",
}

NORMALIZATION_CANDIDATES = {
    "div2k_train_hr": ["DIV2K_train_HR"],
    "div2k_valid_hr": ["DIV2K_valid_HR"],
    "flickr2k": ["Flickr2K", "Flickr2K_HR"],
    "df2k_train": ["DF2K", "DF2K_HR", "DF2K_train_HR"],
    "sr_benchmark": ["benchmark", "benchmarks"],
}


def extract_google_drive_id(url: str) -> str | None:
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def _get_confirm_token(response: requests.Response) -> str | None:
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            return value
    if "text/html" in response.headers.get("content-type", "").lower():
        match = re.search(r"confirm=([0-9A-Za-z_]+)", response.text)
        if match:
            return match.group(1)
    return None


def download_google_drive_file(file_id: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if gdown is not None:
        result = gdown.download(id=file_id, output=str(destination), quiet=False, fuzzy=True)
        if not result or not destination.exists():
            raise RuntimeError(f"gdown failed to download Google Drive file: {file_id}")
        return

    session = requests.Session()
    url = "https://drive.google.com/uc?export=download"
    response = session.get(url, params={"id": file_id}, stream=True, timeout=60)
    response.raise_for_status()
    token = _get_confirm_token(response)
    if token is not None:
        response.close()
        response = session.get(url, params={"id": file_id, "confirm": token}, stream=True, timeout=60)
        response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with destination.open("wb") as handle, tqdm(total=total, unit="B", unit_scale=True, desc=destination.name) as bar:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            handle.write(chunk)
            bar.update(len(chunk))


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    drive_file_id = extract_google_drive_id(url)
    if drive_file_id is not None:
        download_google_drive_file(drive_file_id, destination)
        return
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with destination.open("wb") as handle, tqdm(total=total, unit="B", unit_scale=True, desc=destination.name) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                bar.update(len(chunk))


def download_with_fallback(dataset_name: str, urls: Iterable[str], output_root: Path) -> Path:
    last_error: Exception | None = None
    for url in urls:
        archive_name = url.split("/")[-1].split("?")[0]
        if archive_name in {"view", "uc"}:
            archive_name = f"{dataset_name}.zip"
        archive_path = output_root / archive_name
        try:
            if not archive_path.exists():
                download_file(url, archive_path)
            return archive_path
        except Exception as error:  # noqa: BLE001
            last_error = error
            print(f"Failed to download from {url}: {error}")
            if archive_path.exists() and archive_path.stat().st_size == 0:
                archive_path.unlink(missing_ok=True)
    if last_error is None:
        raise RuntimeError("No download URLs were provided.")
    raise RuntimeError(f"All download sources failed. Last error: {last_error}") from last_error


def extract_archive(archive_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(output_dir)
        return
    if archive_path.suffix in {".tar", ".gz", ".tgz"} or archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:*") as archive:
            archive.extractall(output_dir)
        return
    raise ValueError(f"Unsupported archive format: {archive_path}")


def normalize_dataset_dir(dataset_name: str, extract_root: Path) -> None:
    expected_dir_name = NORMALIZED_DATASET_DIRS.get(dataset_name)
    if not expected_dir_name:
        return

    expected_dir = extract_root / expected_dir_name
    if expected_dir.exists():
        return

    candidate_names = NORMALIZATION_CANDIDATES.get(dataset_name, [])
    for candidate_name in candidate_names:
        candidate = extract_root / candidate_name
        if candidate.exists() and candidate.name != expected_dir_name:
            candidate.rename(expected_dir)
            return


def build_pairs(
    hr_dirs: list[str],
    output_root: Path,
    scales: list[int],
    preset: str,
    seed: int,
) -> None:
    hr_files = list_image_files(hr_dirs)
    if not hr_files:
        raise FileNotFoundError(f"No HR images found in: {hr_dirs}")

    for scale in scales:
        hr_output_dir = ensure_dir(output_root / "HR")
        lr_output_dir = ensure_dir(output_root / f"LR_{preset}" / f"X{scale}")
        for index, hr_path in enumerate(tqdm(hr_files, desc=f"Build X{scale} {preset}", leave=False)):
            image = mod_crop(load_image(hr_path), scale)
            rng = random.Random(seed + scale * 100000 + index)
            lr_image = build_lr_image(image, scale=scale, preset=preset, config=DEFAULT_DEGRADATION_CONFIG, rng=rng)

            filename = f"{hr_path.stem}.png"
            save_image(image, hr_output_dir / filename)
            save_image(lr_image, lr_output_dir / filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset tools for tunnel adaptive SR.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download", help="Download public super-resolution datasets.")
    download_parser.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        choices=sorted(DATASET_URLS.keys()),
        help="Dataset preset names to download.",
    )
    download_parser.add_argument("--output_root", type=str, default="data/raw", help="Archive output directory.")
    download_parser.add_argument("--extract_root", type=str, default="data", help="Extraction directory.")

    build_parser = subparsers.add_parser("build", help="Build LR-HR pairs from HR directories.")
    build_parser.add_argument("--hr_dirs", nargs="+", required=True, help="One or more HR directories.")
    build_parser.add_argument("--output_root", type=str, required=True, help="Output directory for pairs.")
    build_parser.add_argument("--scales", nargs="+", type=int, default=[4], help="Super-resolution scales.")
    build_parser.add_argument("--preset", type=str, default="tunnel", choices=["tunnel", "bicubic"], help="LR generation preset.")
    build_parser.add_argument("--seed", type=int, default=3407, help="Random seed for deterministic pair generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "download":
        output_root = ensure_dir(args.output_root)
        extract_root = ensure_dir(args.extract_root)
        for dataset_name in args.dataset:
            archive_path = download_with_fallback(dataset_name, DATASET_URLS[dataset_name], output_root)
            extract_archive(archive_path, extract_root)
            normalize_dataset_dir(dataset_name, extract_root)
            print(f"Downloaded and extracted {dataset_name} to {extract_root}")
        return

    if args.command == "build":
        build_pairs(
            hr_dirs=args.hr_dirs,
            output_root=Path(args.output_root),
            scales=args.scales,
            preset=args.preset,
            seed=args.seed,
        )
        print(f"Built {args.preset} pairs at {args.output_root}")
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
