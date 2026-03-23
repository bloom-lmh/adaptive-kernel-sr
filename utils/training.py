from __future__ import annotations

from copy import deepcopy
from typing import Any


def deep_update(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value
    return target


def apply_train_stage_config(config: dict[str, Any], stage_name: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    updated = deepcopy(config)
    resolved_stage = stage_name or updated.get("train", {}).get("stage", "")
    if not resolved_stage:
        return updated, None

    stage_plan = updated.get("train", {}).get("stage_plan", {})
    if resolved_stage not in stage_plan:
        available = ", ".join(sorted(stage_plan.keys()))
        raise ValueError(f"Unknown train stage '{resolved_stage}'. Available stages: {available}")

    stage_cfg = deepcopy(stage_plan[resolved_stage])
    suffix = stage_cfg.get("experiment_suffix", resolved_stage)
    if suffix:
        updated["experiment_name"] = f"{updated['experiment_name']}_{suffix}"

    for section_name in ("model", "train", "data", "loss", "eval", "infer", "export"):
        section_cfg = stage_cfg.get(section_name)
        if isinstance(section_cfg, dict):
            updated.setdefault(section_name, {})
            deep_update(updated[section_name], section_cfg)

    updated.setdefault("train", {})
    updated["train"]["active_stage"] = resolved_stage
    return updated, stage_cfg


def configure_model_trainable_modules(model, trainable_modules: list[str] | tuple[str, ...] | None) -> tuple[list[str], list[str]]:
    if not trainable_modules:
        for parameter in model.parameters():
            parameter.requires_grad = True
        return ["all"], []

    for parameter in model.parameters():
        parameter.requires_grad = False

    enabled: list[str] = []
    missing: list[str] = []
    for module_name in trainable_modules:
        if module_name in {"all", "*"}:
            for parameter in model.parameters():
                parameter.requires_grad = True
            return ["all"], []
        module = getattr(model, module_name, None)
        if module is None:
            missing.append(module_name)
            continue
        for parameter in module.parameters():
            parameter.requires_grad = True
        enabled.append(module_name)
    return enabled, missing


def summarize_trainable_parameters(model) -> tuple[int, int]:
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return trainable, total


__all__ = [
    "apply_train_stage_config",
    "configure_model_trainable_modules",
    "deep_update",
    "summarize_trainable_parameters",
]
