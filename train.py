from __future__ import annotations

import argparse
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from datasets import OnTheFlyTunnelDataset, PairedImageDataset
from losses import build_distillation_loss, build_loss
from models import build_model
from utils import (
    AverageMeter,
    CSVLogger,
    LPIPSMetric,
    ModelEMA,
    apply_train_stage_config,
    count_parameters,
    configure_model_trainable_modules,
    ensure_dir,
    get_logger,
    load_checkpoint,
    load_config,
    sanitize_metric_dict,
    save_checkpoint,
    save_image,
    seed_everything,
    summarize_trainable_parameters,
    summarize_image_quality,
)


class NoOpOptimizer:
    def __init__(self) -> None:
        self.param_groups = [{"lr": 0.0}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        return {"noop": True}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        return None


class NoOpScheduler:
    def step(self) -> None:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tunnel adaptive image super-resolution model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default="",
        choices=["", "bicubic_only", "weight_predictor", "env_adapter", "hybrid_router"],
        help="Optional ablation override.",
    )
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint override.")
    parser.add_argument("--train_stage", type=str, default="", help="Optional staged-training preset name.")
    parser.add_argument(
        "--task_mode",
        type=str,
        default="",
        choices=["", "sr_only", "sr_sharpen", "sr_denoise", "sr_sharpen_denoise", "auto"],
        help="Optional task-mode override for the modular system.",
    )
    parser.add_argument("--sr_strength", type=float, default=-1.0, help="Optional SR strength override.")
    parser.add_argument("--sharpen_strength", type=float, default=-1.0, help="Optional sharpening strength override.")
    parser.add_argument("--denoise_strength", type=float, default=-1.0, help="Optional denoising strength override.")
    parser.add_argument("--env_strength", type=float, default=-1.0, help="Optional environment adaptation strength override.")
    parser.add_argument("--teacher_checkpoint", type=str, default="", help="Optional teacher checkpoint override for distillation.")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def build_dataloaders(config: dict[str, Any], device: torch.device) -> tuple[DataLoader, DataLoader | None]:
    data_cfg = config["data"]
    num_workers = int(data_cfg.get("num_workers", 4))
    persistent_workers = num_workers > 0
    train_dataset = OnTheFlyTunnelDataset(
        hr_dirs=data_cfg["train_hr_dirs"],
        patch_size=data_cfg["patch_size"],
        scale=data_cfg["scale"],
        repeat=data_cfg.get("train_repeat", 1),
        augment=data_cfg.get("augment", True),
        degradation_preset=data_cfg.get("train_degradation_preset", "tunnel"),
        degradation_cfg=data_cfg.get("train_degradation", {}),
        hard_mining_cfg=data_cfg.get("hard_mining"),
        source_repeat_map=data_cfg.get("source_repeat_map"),
    )
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    val_loader: DataLoader | None = None
    val_hr_dir = data_cfg.get("val_hr_dir")
    val_lr_dir = data_cfg.get("val_lr_dir")
    if val_hr_dir and val_lr_dir and Path(val_hr_dir).exists() and Path(val_lr_dir).exists():
        val_dataset = PairedImageDataset(val_hr_dir, val_lr_dir, scale=data_cfg["scale"])
        val_num_workers = max(1, num_workers // 2)
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=val_num_workers,
            pin_memory=pin_memory,
            persistent_workers=val_num_workers > 0,
        )
    return train_loader, val_loader


def build_teacher_bundle(
    config: dict[str, Any],
    device: torch.device,
    logger,
) -> tuple[torch.nn.Module | None, torch.nn.Module | None, dict[str, Any] | None]:
    distill_cfg = config.get("train", {}).get("distillation", {})
    if not distill_cfg.get("enabled", False):
        return None, None, None

    teacher_checkpoint = str(distill_cfg.get("teacher_checkpoint", "")).strip()
    if not teacher_checkpoint:
        teacher_checkpoint = str(config.get("train", {}).get("resume", "")).strip()
        if teacher_checkpoint:
            logger.info("Distillation teacher_checkpoint not provided; falling back to resume checkpoint: %s", teacher_checkpoint)
    if not teacher_checkpoint:
        logger.warning("Distillation is enabled but teacher_checkpoint is empty; distillation will be skipped.")
        return None, None, None

    teacher_state = torch.load(teacher_checkpoint, map_location="cpu")
    teacher_cfg = distill_cfg.get("teacher_model")
    if not isinstance(teacher_cfg, dict):
        teacher_cfg = teacher_state.get("config", {}).get("model", config["model"])
    else:
        merged_teacher_cfg = deepcopy(config["model"])
        for key, value in teacher_cfg.items():
            if isinstance(value, dict) and isinstance(merged_teacher_cfg.get(key), dict):
                merged_teacher_cfg[key].update(value)
            else:
                merged_teacher_cfg[key] = value
        teacher_cfg = merged_teacher_cfg

    teacher_model = build_model(teacher_cfg).to(device)
    load_checkpoint(
        teacher_model,
        teacher_checkpoint,
        strict=bool(distill_cfg.get("teacher_strict", True)),
    )
    teacher_model.eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad = False

    distill_criterion = build_distillation_loss(distill_cfg)
    if distill_criterion is None:
        logger.warning("Distillation config is present but no distillation loss was constructed; distillation will be skipped.")
        return None, None, None
    distill_criterion = distill_criterion.to(device)
    logger.info("Loaded teacher checkpoint for distillation: %s", teacher_checkpoint)
    logger.info("Teacher parameters: %.3f M", sum(parameter.numel() for parameter in teacher_model.parameters()) / 1e6)
    logger.info("Teacher task mode: %s", distill_cfg.get("teacher_task_mode", "default"))
    return teacher_model, distill_criterion, distill_cfg


def build_progressive_auxiliary_bundle(
    config: dict[str, Any],
) -> tuple[torch.nn.Module | None, dict[str, Any] | None]:
    aux_cfg = config.get("train", {}).get("progressive_auxiliary", {})
    if not aux_cfg.get("enabled", False):
        return None, None
    aux_loss_cfg = aux_cfg.get("loss")
    if isinstance(aux_loss_cfg, dict):
        return build_loss(aux_loss_cfg), aux_cfg
    return build_loss(config["loss"]), aux_cfg


def compute_progressive_auxiliary_loss(
    student_details: dict[str, Any] | None,
    hr: torch.Tensor,
    auxiliary_criterion: torch.nn.Module | None,
    auxiliary_cfg: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    zero = hr.new_tensor(0.0)
    aux_dict = {
        "loss": zero,
        "raw_loss": zero,
    }
    if auxiliary_criterion is None or auxiliary_cfg is None or not student_details:
        return aux_dict

    stage1_prediction = student_details.get("stage1_prediction")
    if not isinstance(stage1_prediction, torch.Tensor):
        return aux_dict

    target_mode = str(auxiliary_cfg.get("target_mode", "bicubic_downsample")).lower()
    target_size = stage1_prediction.shape[-2:]
    if target_mode != "bicubic_downsample":
        raise ValueError(f"Unsupported progressive auxiliary target mode: {target_mode}")
    stage1_target = F.interpolate(
        hr,
        size=target_size,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0.0, 1.0)

    raw_aux_loss = auxiliary_criterion(stage1_prediction, stage1_target)["loss"]
    weighted_aux_loss = float(auxiliary_cfg.get("weight", 0.0)) * raw_aux_loss
    aux_dict["loss"] = weighted_aux_loss
    aux_dict["raw_loss"] = raw_aux_loss.detach()
    return aux_dict


def compute_progressive_validation_metrics(
    prediction: torch.Tensor,
    student_details: dict[str, Any] | None,
    hr: torch.Tensor,
    shave_border: int,
    data_range: float,
    lpips_metric: LPIPSMetric | None,
    metric_space: str,
) -> dict[str, float]:
    metrics = {
        "stage1_psnr": float("nan"),
        "stage1_ssim": float("nan"),
        "stage1_lpips": float("nan"),
        "stage2_psnr": float("nan"),
        "stage2_ssim": float("nan"),
        "stage2_lpips": float("nan"),
    }
    stage2_metrics = summarize_image_quality(
        prediction,
        hr,
        shave_border=shave_border,
        data_range=data_range,
        lpips_metric=lpips_metric,
        metric_space=metric_space,
    )
    metrics["stage2_psnr"] = stage2_metrics["psnr"]
    metrics["stage2_ssim"] = stage2_metrics["ssim"]
    metrics["stage2_lpips"] = stage2_metrics["lpips"]

    if not student_details:
        return metrics
    stage1_prediction = student_details.get("stage1_prediction")
    if not isinstance(stage1_prediction, torch.Tensor):
        return metrics

    target_size = stage1_prediction.shape[-2:]
    stage1_target = F.interpolate(
        hr,
        size=target_size,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0.0, 1.0)
    scale_ratio = max(1.0, float(hr.shape[-2]) / float(max(1, target_size[0])))
    stage1_shave = int(round(float(shave_border) / scale_ratio))
    stage1_metrics = summarize_image_quality(
        stage1_prediction,
        stage1_target,
        shave_border=stage1_shave,
        data_range=data_range,
        lpips_metric=lpips_metric,
        metric_space=metric_space,
    )
    metrics["stage1_psnr"] = stage1_metrics["psnr"]
    metrics["stage1_ssim"] = stage1_metrics["ssim"]
    metrics["stage1_lpips"] = stage1_metrics["lpips"]
    return metrics


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    auxiliary_criterion: torch.nn.Module | None,
    auxiliary_cfg: dict[str, Any] | None,
    teacher_model: torch.nn.Module | None,
    distill_criterion: torch.nn.Module | None,
    distill_cfg: dict[str, Any] | None,
    optimizer: torch.optim.Optimizer,
    ema_model: ModelEMA | None,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    epoch: int,
    config: dict[str, Any],
    logger,
) -> dict[str, float]:
    model.train()
    amp_enabled = config["train"].get("amp", True) and device.type == "cuda"
    grad_clip = float(config["train"].get("grad_clip", 0.0))
    log_interval = int(config["train"].get("log_interval", 50))
    skipped_updates_logged = False
    non_finite_warnings = 0
    non_finite_grad_warnings = 0

    loss_meter = AverageMeter()
    pixel_meter = AverageMeter()
    luma_meter = AverageMeter()
    ssim_meter = AverageMeter()
    edge_meter = AverageMeter()
    laplacian_meter = AverageMeter()
    frequency_meter = AverageMeter()
    progressive_aux_meter = AverageMeter()
    distill_meter = AverageMeter()
    distill_image_meter = AverageMeter()
    distill_luma_meter = AverageMeter()
    distill_edge_meter = AverageMeter()
    distill_weight_meter = AverageMeter()
    distill_adaptive_meter = AverageMeter()
    structure_fidelity_meter = AverageMeter()

    progress = tqdm(loader, desc=f"Train {epoch}", leave=False)
    for step, batch in enumerate(progress, start=1):
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            distill_loss_dict = {
                "loss": lr.new_tensor(0.0),
                "image_loss": lr.new_tensor(0.0),
                "luma_loss": lr.new_tensor(0.0),
                "edge_loss": lr.new_tensor(0.0),
                "weight_loss": lr.new_tensor(0.0),
                "adaptive_weight_loss": lr.new_tensor(0.0),
            }
            progressive_aux_loss_dict = {
                "loss": lr.new_tensor(0.0),
                "raw_loss": lr.new_tensor(0.0),
            }
            needs_details = (
                (teacher_model is not None and distill_criterion is not None)
                or (auxiliary_criterion is not None and auxiliary_cfg is not None)
            )
            student_details = None
            if needs_details:
                prediction, student_details = model(lr, return_details=True)
            else:
                prediction = model(lr)
            loss_dict = criterion(prediction, hr)
            loss = loss_dict["loss"]
            progressive_aux_loss_dict = compute_progressive_auxiliary_loss(
                student_details,
                hr,
                auxiliary_criterion,
                auxiliary_cfg,
            )
            loss = loss + progressive_aux_loss_dict["loss"]
            if teacher_model is not None and distill_criterion is not None:
                teacher_task_mode = None if distill_cfg is None else distill_cfg.get("teacher_task_mode")
                with torch.no_grad():
                    teacher_prediction, teacher_details = teacher_model(
                        lr,
                        task_mode=teacher_task_mode,
                        return_details=True,
                    )
                distill_loss_dict = distill_criterion(
                    prediction,
                    teacher_prediction,
                    student_details,
                    teacher_details,
                )
                loss = loss + distill_loss_dict["loss"]

        if not torch.isfinite(loss):
            if non_finite_warnings < 5:
                logger.warning("Skipping non-finite loss at epoch %d step %d", epoch, step)
            non_finite_warnings += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        if loss.requires_grad:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grads_are_finite = True
            bad_grad_name = ""
            for parameter_name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                if not torch.isfinite(parameter.grad).all():
                    grads_are_finite = False
                    bad_grad_name = parameter_name
                    break
            if not grads_are_finite:
                if non_finite_grad_warnings < 5:
                    logger.warning(
                        "Skipping optimizer step because gradients are non-finite at epoch %d step %d (parameter=%s)",
                        epoch,
                        step,
                        bad_grad_name or "unknown",
                    )
                non_finite_grad_warnings += 1
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if ema_model is not None:
                ema_model.update(model)
        elif not skipped_updates_logged:
            logger.info("Current model mode produces a fixed baseline; optimizer updates are skipped for this epoch.")
            skipped_updates_logged = True

        batch_size = lr.size(0)
        loss_meter.update(loss.item(), batch_size)
        pixel_meter.update(loss_dict["pixel_loss"].item(), batch_size)
        luma_meter.update(loss_dict.get("luma_loss", torch.tensor(0.0, device=lr.device)).item(), batch_size)
        ssim_meter.update(loss_dict["ssim_loss"].item(), batch_size)
        edge_meter.update(loss_dict["edge_loss"].item(), batch_size)
        laplacian_meter.update(loss_dict.get("laplacian_loss", torch.tensor(0.0, device=lr.device)).item(), batch_size)
        frequency_meter.update(loss_dict.get("frequency_loss", torch.tensor(0.0, device=lr.device)).item(), batch_size)
        progressive_aux_meter.update(progressive_aux_loss_dict["raw_loss"].item(), batch_size)
        distill_meter.update(distill_loss_dict["loss"].item(), batch_size)
        distill_image_meter.update(distill_loss_dict["image_loss"].item(), batch_size)
        distill_luma_meter.update(distill_loss_dict["luma_loss"].item(), batch_size)
        distill_edge_meter.update(distill_loss_dict["edge_loss"].item(), batch_size)
        distill_weight_meter.update(distill_loss_dict["weight_loss"].item(), batch_size)
        distill_adaptive_meter.update(distill_loss_dict["adaptive_weight_loss"].item(), batch_size)
        structure_fidelity_meter.update(
            loss_dict.get("structure_fidelity_loss", torch.tensor(0.0, device=lr.device)).item(),
            batch_size,
        )

        progress.set_postfix(loss=f"{loss_meter.avg:.4f}", pixel=f"{pixel_meter.avg:.4f}")
        if step % log_interval == 0:
            logger.info(
                "Epoch %d Step %d/%d - loss=%.4f pixel=%.4f luma=%.4f ssim=%.4f edge=%.4f lap=%.4f freq=%.4f sf=%.4f aux=%.4f dist=%.4f dimg=%.4f dw=%.4f",
                epoch,
                step,
                len(loader),
                loss_meter.avg,
                pixel_meter.avg,
                luma_meter.avg,
                ssim_meter.avg,
                edge_meter.avg,
                laplacian_meter.avg,
                frequency_meter.avg,
                structure_fidelity_meter.avg,
                progressive_aux_meter.avg,
                distill_meter.avg,
                distill_image_meter.avg,
                distill_weight_meter.avg,
            )

    return {
        "loss": loss_meter.avg,
        "pixel_loss": pixel_meter.avg,
        "luma_loss": luma_meter.avg,
        "ssim_loss": ssim_meter.avg,
        "edge_loss": edge_meter.avg,
        "laplacian_loss": laplacian_meter.avg,
        "frequency_loss": frequency_meter.avg,
        "structure_fidelity_loss": structure_fidelity_meter.avg,
        "progressive_aux_loss": progressive_aux_meter.avg,
        "distill_loss": distill_meter.avg,
        "distill_image_loss": distill_image_meter.avg,
        "distill_luma_loss": distill_luma_meter.avg,
        "distill_edge_loss": distill_edge_meter.avg,
        "distill_weight_loss": distill_weight_meter.avg,
        "distill_adaptive_weight_loss": distill_adaptive_meter.avg,
    }


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
    save_dir: Path | None = None,
    lpips_metric: LPIPSMetric | None = None,
) -> dict[str, float]:
    model.eval()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    lpips_meter = AverageMeter()
    stage1_psnr_meter = AverageMeter()
    stage1_ssim_meter = AverageMeter()
    stage1_lpips_meter = AverageMeter()
    stage2_psnr_meter = AverageMeter()
    stage2_ssim_meter = AverageMeter()
    stage2_lpips_meter = AverageMeter()
    save_images = config["eval"].get("save_images", False) and save_dir is not None
    max_save_images = int(config["eval"].get("max_save_images", 8))
    shave_border = int(config["eval"].get("shave_border", config["data"]["scale"]))
    metric_space = str(config["eval"].get("metric_space", "rgb")).lower()

    for index, batch in enumerate(tqdm(loader, desc="Validate", leave=False), start=1):
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        prediction, details = model(lr, return_details=True)
        prediction = prediction.clamp(0.0, 1.0)

        image_metrics = summarize_image_quality(
            prediction,
            hr,
            shave_border=shave_border,
            data_range=1.0,
            lpips_metric=lpips_metric,
            metric_space=metric_space,
        )
        progressive_metrics = compute_progressive_validation_metrics(
            prediction,
            details if isinstance(details, dict) else None,
            hr,
            shave_border=shave_border,
            data_range=1.0,
            lpips_metric=lpips_metric,
            metric_space=metric_space,
        )
        psnr_meter.update(image_metrics["psnr"])
        ssim_meter.update(image_metrics["ssim"])
        if image_metrics["lpips"] == image_metrics["lpips"]:
            lpips_meter.update(image_metrics["lpips"])
        if progressive_metrics["stage1_psnr"] == progressive_metrics["stage1_psnr"]:
            stage1_psnr_meter.update(progressive_metrics["stage1_psnr"])
            stage1_ssim_meter.update(progressive_metrics["stage1_ssim"])
            if progressive_metrics["stage1_lpips"] == progressive_metrics["stage1_lpips"]:
                stage1_lpips_meter.update(progressive_metrics["stage1_lpips"])
        if progressive_metrics["stage2_psnr"] == progressive_metrics["stage2_psnr"]:
            stage2_psnr_meter.update(progressive_metrics["stage2_psnr"])
            stage2_ssim_meter.update(progressive_metrics["stage2_ssim"])
            if progressive_metrics["stage2_lpips"] == progressive_metrics["stage2_lpips"]:
                stage2_lpips_meter.update(progressive_metrics["stage2_lpips"])

        if save_images and index <= max_save_images:
            filename = batch["filename"][0]
            save_image(prediction, save_dir / filename)

    return {
        "psnr": psnr_meter.avg,
        "ssim": ssim_meter.avg,
        "lpips": lpips_meter.avg if lpips_meter.count > 0 else float("nan"),
        "stage1_psnr": stage1_psnr_meter.avg if stage1_psnr_meter.count > 0 else float("nan"),
        "stage1_ssim": stage1_ssim_meter.avg if stage1_ssim_meter.count > 0 else float("nan"),
        "stage1_lpips": stage1_lpips_meter.avg if stage1_lpips_meter.count > 0 else float("nan"),
        "stage2_psnr": stage2_psnr_meter.avg if stage2_psnr_meter.count > 0 else float("nan"),
        "stage2_ssim": stage2_ssim_meter.avg if stage2_ssim_meter.count > 0 else float("nan"),
        "stage2_lpips": stage2_lpips_meter.avg if stage2_lpips_meter.count > 0 else float("nan"),
    }


def is_better(candidate: float, current_best: float, mode: str) -> bool:
    if mode == "min":
        return candidate < current_best
    return candidate > current_best


def maybe_run_post_train_relay(config: dict[str, Any], run_dir: Path, logger) -> None:
    relay_cfg = config.get("train", {}).get("relay", {})
    if relay_cfg.get("enabled", True) is False:
        logger.info("Skipping relay post-train hook because train.relay.enabled=false.")
        return

    workspace_root = Path(__file__).resolve().parent
    if not (workspace_root / "orchestrator").exists():
        logger.info("Skipping relay post-train hook because no orchestrator directory was found.")
        return

    relay_script = workspace_root / "scripts" / "relay_post_train.py"
    if not relay_script.exists():
        logger.warning("Skipping relay post-train hook because relay_post_train.py was not found.")
        return

    label = str(relay_cfg.get("label", run_dir.name)).strip() or run_dir.name
    command = [
        sys.executable,
        str(relay_script),
        "--root",
        str(workspace_root),
        "--run-dir",
        str(run_dir),
        "--label",
        label,
    ]
    program_id = str(relay_cfg.get("program", "")).strip()
    if program_id:
        command.extend(["--program", program_id])

    stage_name = str(config.get("train", {}).get("active_stage", "")).strip()
    if stage_name:
        command.extend(["--note", f"Active stage: `{stage_name}`"])
    best_metric_name = str(config.get("eval", {}).get("best_metric", "psnr"))
    command.extend(["--note", f"Best metric rule: `{best_metric_name}`"])

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        command,
        cwd=str(workspace_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=env,
    )
    if proc.stdout.strip():
        logger.info("relay_post_train stdout:\n%s", proc.stdout.strip())
    if proc.stderr.strip():
        logger.warning("relay_post_train stderr:\n%s", proc.stderr.strip())
    if proc.returncode != 0:
        logger.warning("relay_post_train exited with code %d", proc.returncode)
    else:
        logger.info("relay_post_train completed successfully.")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config, stage_cfg = apply_train_stage_config(config, args.train_stage or None)
    if args.ablation_mode:
        config.setdefault("model", {})
        config["model"]["ablation_mode"] = args.ablation_mode
        config["experiment_name"] = f"{config['experiment_name']}_{args.ablation_mode}"
    if args.resume:
        config.setdefault("train", {})
        config["train"]["resume"] = args.resume
    if args.task_mode:
        config.setdefault("model", {})
        config["model"]["default_task_mode"] = args.task_mode
        config["experiment_name"] = f"{config['experiment_name']}_{args.task_mode}"
    if args.sr_strength >= 0:
        config.setdefault("model", {})
        config["model"]["sr_strength"] = args.sr_strength
    if args.sharpen_strength >= 0:
        config.setdefault("model", {})
        config["model"]["sharpen_strength"] = args.sharpen_strength
    if args.denoise_strength >= 0:
        config.setdefault("model", {})
        config["model"]["denoise_strength"] = args.denoise_strength
    if args.env_strength >= 0:
        config.setdefault("model", {})
        config["model"]["env_strength"] = args.env_strength
    if args.teacher_checkpoint:
        config.setdefault("train", {})
        config["train"].setdefault("distillation", {})
        config["train"]["distillation"]["enabled"] = True
        config["train"]["distillation"]["teacher_checkpoint"] = args.teacher_checkpoint

    seed_everything(config.get("seed", 3407))
    device = resolve_device(config.get("device", "auto"))

    run_dir = ensure_dir(Path(config["output_dir"]) / config["experiment_name"])
    checkpoints_dir = ensure_dir(run_dir / "checkpoints")
    sample_dir = ensure_dir(run_dir / "val_images")
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

    logger = get_logger(run_dir / "train.log")
    csv_logger = CSVLogger(
        run_dir / "metrics.csv",
        [
            "epoch",
            "lr",
            "train_loss",
            "train_pixel",
            "train_luma",
            "train_ssim",
            "train_edge",
            "train_laplacian",
            "train_frequency",
            "train_structure_fidelity",
            "train_progressive_aux",
            "train_distill",
            "train_distill_image",
            "train_distill_luma",
            "train_distill_edge",
            "train_distill_weight",
            "train_distill_adaptive",
            "val_psnr",
            "val_ssim",
            "val_lpips",
            "val_stage1_psnr",
            "val_stage1_ssim",
            "val_stage1_lpips",
            "val_stage2_psnr",
            "val_stage2_ssim",
            "val_stage2_lpips",
        ],
    )
    writer = SummaryWriter(log_dir=run_dir / "tensorboard")

    train_loader, val_loader = build_dataloaders(config, device)
    model = build_model(config["model"]).to(device)
    enabled_modules: list[str] = ["all"]
    missing_modules: list[str] = []
    if stage_cfg is not None:
        enabled_modules, missing_modules = configure_model_trainable_modules(model, stage_cfg.get("trainable_modules"))
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if trainable_parameters:
        optimizer: torch.optim.Optimizer | NoOpOptimizer = AdamW(
            trainable_parameters,
            lr=float(config["train"]["lr"]),
            weight_decay=float(config["train"].get("weight_decay", 0.0)),
        )
        scheduler: CosineAnnealingLR | NoOpScheduler = CosineAnnealingLR(optimizer, T_max=int(config["train"]["epochs"]))
    else:
        optimizer = NoOpOptimizer()
        scheduler = NoOpScheduler()
    criterion = build_loss(config["loss"]).to(device)
    auxiliary_criterion, auxiliary_cfg = build_progressive_auxiliary_bundle(config)
    if auxiliary_criterion is not None:
        auxiliary_criterion = auxiliary_criterion.to(device)
    teacher_model, distill_criterion, distill_cfg = build_teacher_bundle(config, device, logger)
    ema_cfg = config["train"].get("ema", {})
    ema_model = ModelEMA(model, decay=float(ema_cfg.get("decay", 0.999))) if ema_cfg.get("enabled", False) else None
    scaler = torch.cuda.amp.GradScaler(enabled=config["train"].get("amp", True) and device.type == "cuda")

    best_metric_name = config["eval"].get("best_metric", "psnr")
    best_metric_mode = config["eval"].get("best_metric_mode", "max")
    best_metric = float("inf") if best_metric_mode == "min" else -float("inf")
    start_epoch = 1

    resume_path = config["train"].get("resume", "")
    if resume_path:
        resume_strict = bool(config["train"].get("resume_strict", True))
        resume_optimizer = bool(config["train"].get("resume_optimizer", True))
        resume_reset_epoch = bool(config["train"].get("resume_reset_epoch", False))
        resume_reset_best = bool(config["train"].get("resume_reset_best", False))
        checkpoint = load_checkpoint(
            model,
            resume_path,
            optimizer=optimizer if resume_optimizer else None,
            scaler=scaler if resume_optimizer else None,
            strict=resume_strict,
        )
        if not resume_reset_epoch:
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
        if not resume_reset_best:
            best_metric = float(checkpoint.get("best_metric", best_metric))
        logger.info(
            "Resumed from %s (strict=%s, optimizer=%s, reset_epoch=%s, reset_best=%s)",
            resume_path,
            resume_strict,
            resume_optimizer,
            resume_reset_epoch,
            resume_reset_best,
        )
        loaded_keys = checkpoint.get("loaded_keys", [])
        skipped_keys = checkpoint.get("skipped_keys", [])
        logger.info("Checkpoint load summary: loaded=%d skipped=%d", len(loaded_keys), len(skipped_keys))
        if ema_model is not None:
            resume_ema = bool(config["train"].get("resume_ema", True))
            checkpoint_ema = checkpoint.get("ema_model")
            if resume_ema and checkpoint_ema is not None:
                try:
                    ema_model.load_state_dict(checkpoint_ema)
                    logger.info("Loaded EMA weights from checkpoint.")
                except RuntimeError as error:
                    ema_model.copy_from(model)
                    logger.warning(
                        "Skipped EMA checkpoint load due to incompatibility: %s. Initialized EMA from resumed model state instead.",
                        error,
                    )
            else:
                ema_model.copy_from(model)
                logger.info("Initialized EMA weights from resumed model state.")
    elif ema_model is not None:
        ema_model.copy_from(model)

    lpips_metric = None
    if config["eval"].get("compute_lpips_during_train", False):
        lpips_metric = LPIPSMetric(device)
        if not lpips_metric.available:
            logger.info("LPIPS metric unavailable during training validation: %s", lpips_metric.reason)

    logger.info("Device: %s", device)
    logger.info("Train samples: %d", len(train_loader.dataset))
    if val_loader is not None:
        logger.info("Validation samples: %d", len(val_loader.dataset))
    logger.info("Trainable parameters: %.3f M", count_parameters(model) / 1e6)
    trainable_count, total_count = summarize_trainable_parameters(model)
    logger.info("Ablation mode: %s", config["model"].get("ablation_mode", "hybrid_router"))
    logger.info("Task mode: %s", config["model"].get("default_task_mode", "auto"))
    logger.info("Active train stage: %s", config["train"].get("active_stage", "none"))
    logger.info("Trainable modules: %s", ", ".join(enabled_modules))
    if missing_modules:
        logger.warning("Missing modules in stage plan: %s", ", ".join(missing_modules))
    logger.info("Trainable parameter ratio: %.3f M / %.3f M", trainable_count / 1e6, total_count / 1e6)
    logger.info(
        "Progressive auxiliary: %s",
        f"enabled (weight={auxiliary_cfg.get('weight', 0.0):.3f})" if auxiliary_cfg is not None else "disabled",
    )
    logger.info("Distillation: %s", "enabled" if teacher_model is not None and distill_criterion is not None else "disabled")
    logger.info("EMA: %s", f"enabled (decay={ema_model.decay:.6f})" if ema_model is not None else "disabled")

    total_epochs = int(config["train"]["epochs"])
    save_interval = int(config["train"].get("save_interval", 5))
    val_interval = int(config["train"].get("val_interval", 1))

    for epoch in range(start_epoch, total_epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            auxiliary_criterion,
            auxiliary_cfg,
            teacher_model,
            distill_criterion,
            distill_cfg,
            optimizer,
            ema_model,
            scaler,
            device,
            epoch,
            config,
            logger,
        )
        scheduler.step()

        writer.add_scalar("train/loss", train_metrics["loss"], epoch)
        writer.add_scalar("train/pixel_loss", train_metrics["pixel_loss"], epoch)
        writer.add_scalar("train/luma_loss", train_metrics["luma_loss"], epoch)
        writer.add_scalar("train/ssim_loss", train_metrics["ssim_loss"], epoch)
        writer.add_scalar("train/edge_loss", train_metrics["edge_loss"], epoch)
        writer.add_scalar("train/laplacian_loss", train_metrics["laplacian_loss"], epoch)
        writer.add_scalar("train/frequency_loss", train_metrics["frequency_loss"], epoch)
        writer.add_scalar("train/structure_fidelity_loss", train_metrics["structure_fidelity_loss"], epoch)
        writer.add_scalar("train/progressive_aux_loss", train_metrics["progressive_aux_loss"], epoch)
        writer.add_scalar("train/distill_loss", train_metrics["distill_loss"], epoch)
        writer.add_scalar("train/distill_image_loss", train_metrics["distill_image_loss"], epoch)
        writer.add_scalar("train/distill_luma_loss", train_metrics["distill_luma_loss"], epoch)
        writer.add_scalar("train/distill_edge_loss", train_metrics["distill_edge_loss"], epoch)
        writer.add_scalar("train/distill_weight_loss", train_metrics["distill_weight_loss"], epoch)
        writer.add_scalar("train/distill_adaptive_weight_loss", train_metrics["distill_adaptive_weight_loss"], epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        val_metrics = {
            "psnr": 0.0,
            "ssim": 0.0,
            "lpips": float("nan"),
            "stage1_psnr": float("nan"),
            "stage1_ssim": float("nan"),
            "stage1_lpips": float("nan"),
            "stage2_psnr": float("nan"),
            "stage2_ssim": float("nan"),
            "stage2_lpips": float("nan"),
        }
        if val_loader is not None and epoch % val_interval == 0:
            epoch_save_dir = None
            if config["eval"].get("save_images", False):
                epoch_save_dir = sample_dir / f"epoch_{epoch:03d}"
                ensure_dir(epoch_save_dir)
            eval_model = ema_model.ema if ema_model is not None else model
            val_metrics = validate(eval_model, val_loader, device, config, save_dir=epoch_save_dir, lpips_metric=lpips_metric)
            writer.add_scalar("val/psnr", val_metrics["psnr"], epoch)
            writer.add_scalar("val/ssim", val_metrics["ssim"], epoch)
            if val_metrics["lpips"] == val_metrics["lpips"]:
                writer.add_scalar("val/lpips", val_metrics["lpips"], epoch)
            if val_metrics.get("stage1_psnr", float("nan")) == val_metrics.get("stage1_psnr", float("nan")):
                writer.add_scalar("val/stage1_psnr", val_metrics["stage1_psnr"], epoch)
                writer.add_scalar("val/stage1_ssim", val_metrics["stage1_ssim"], epoch)
                if val_metrics["stage1_lpips"] == val_metrics["stage1_lpips"]:
                    writer.add_scalar("val/stage1_lpips", val_metrics["stage1_lpips"], epoch)
            if val_metrics.get("stage2_psnr", float("nan")) == val_metrics.get("stage2_psnr", float("nan")):
                writer.add_scalar("val/stage2_psnr", val_metrics["stage2_psnr"], epoch)
                writer.add_scalar("val/stage2_ssim", val_metrics["stage2_ssim"], epoch)
                if val_metrics["stage2_lpips"] == val_metrics["stage2_lpips"]:
                    writer.add_scalar("val/stage2_lpips", val_metrics["stage2_lpips"], epoch)
            logger.info(
                "Epoch %d - val_psnr=%.4f val_ssim=%.4f val_lpips=%s stage1_psnr=%s stage1_ssim=%s stage2_psnr=%s stage2_ssim=%s",
                epoch,
                val_metrics["psnr"],
                val_metrics["ssim"],
                f"{val_metrics['lpips']:.4f}" if val_metrics["lpips"] == val_metrics["lpips"] else "nan",
                f"{val_metrics['stage1_psnr']:.4f}" if val_metrics["stage1_psnr"] == val_metrics["stage1_psnr"] else "nan",
                f"{val_metrics['stage1_ssim']:.4f}" if val_metrics["stage1_ssim"] == val_metrics["stage1_ssim"] else "nan",
                f"{val_metrics['stage2_psnr']:.4f}" if val_metrics["stage2_psnr"] == val_metrics["stage2_psnr"] else "nan",
                f"{val_metrics['stage2_ssim']:.4f}" if val_metrics["stage2_ssim"] == val_metrics["stage2_ssim"] else "nan",
            )

            candidate_metric = val_metrics.get(best_metric_name, float("nan"))
            if candidate_metric == candidate_metric and is_better(candidate_metric, best_metric, best_metric_mode):
                best_metric = candidate_metric
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "ema_model": ema_model.state_dict() if ema_model is not None else None,
                        "best_metric": best_metric,
                        "best_metric_name": best_metric_name,
                        "config": config,
                    },
                    checkpoints_dir / "best.pth",
                )

        if epoch % save_interval == 0 or epoch == total_epochs:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "ema_model": ema_model.state_dict() if ema_model is not None else None,
                    "best_metric": best_metric,
                    "best_metric_name": best_metric_name,
                    "config": config,
                },
                checkpoints_dir / "latest.pth",
            )

        csv_logger.write(
            sanitize_metric_dict(
                {
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                    "train_loss": train_metrics["loss"],
                    "train_pixel": train_metrics["pixel_loss"],
                    "train_luma": train_metrics["luma_loss"],
                    "train_ssim": train_metrics["ssim_loss"],
                    "train_edge": train_metrics["edge_loss"],
                    "train_laplacian": train_metrics["laplacian_loss"],
                    "train_frequency": train_metrics["frequency_loss"],
                    "train_structure_fidelity": train_metrics["structure_fidelity_loss"],
                    "train_progressive_aux": train_metrics["progressive_aux_loss"],
                    "train_distill": train_metrics["distill_loss"],
                    "train_distill_image": train_metrics["distill_image_loss"],
                    "train_distill_luma": train_metrics["distill_luma_loss"],
                    "train_distill_edge": train_metrics["distill_edge_loss"],
                    "train_distill_weight": train_metrics["distill_weight_loss"],
                    "train_distill_adaptive": train_metrics["distill_adaptive_weight_loss"],
                    "val_psnr": val_metrics["psnr"],
                    "val_ssim": val_metrics["ssim"],
                    "val_lpips": val_metrics["lpips"],
                    "val_stage1_psnr": val_metrics["stage1_psnr"],
                    "val_stage1_ssim": val_metrics["stage1_ssim"],
                    "val_stage1_lpips": val_metrics["stage1_lpips"],
                    "val_stage2_psnr": val_metrics["stage2_psnr"],
                    "val_stage2_ssim": val_metrics["stage2_ssim"],
                    "val_stage2_lpips": val_metrics["stage2_lpips"],
                }
            )
        )
        logger.info(
            "Epoch %d summary - loss=%.4f pixel=%.4f luma=%.4f ssim=%.4f edge=%.4f lap=%.4f freq=%.4f sf=%.4f aux=%.4f dist=%.4f dimg=%.4f dw=%.4f val_psnr=%.4f stage1_psnr=%s stage2_psnr=%s",
            epoch,
            train_metrics["loss"],
            train_metrics["pixel_loss"],
            train_metrics["luma_loss"],
            train_metrics["ssim_loss"],
            train_metrics["edge_loss"],
            train_metrics["laplacian_loss"],
            train_metrics["frequency_loss"],
            train_metrics["structure_fidelity_loss"],
            train_metrics["progressive_aux_loss"],
            train_metrics["distill_loss"],
            train_metrics["distill_image_loss"],
            train_metrics["distill_weight_loss"],
            val_metrics["psnr"],
            f"{val_metrics['stage1_psnr']:.4f}" if val_metrics["stage1_psnr"] == val_metrics["stage1_psnr"] else "nan",
            f"{val_metrics['stage2_psnr']:.4f}" if val_metrics["stage2_psnr"] == val_metrics["stage2_psnr"] else "nan",
        )

    writer.close()
    logger.info("Training finished. Best %s: %.4f", best_metric_name, best_metric)
    maybe_run_post_train_relay(config, run_dir, logger)


if __name__ == "__main__":
    main()
