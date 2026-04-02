from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models import build_model
from utils import (
    blend_compatible_states,
    count_parameters,
    load_config,
    make_compatible_checkpoint_state,
    save_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend compatible checkpoints into a checkpoint soup.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config used to build the target model.")
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Checkpoint path. Pass multiple times to blend multiple checkpoints.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Comma-separated checkpoint weights. Defaults to uniform averaging.",
    )
    parser.add_argument(
        "--prefer-ema",
        action="store_true",
        help="Prefer EMA weights for each checkpoint when available.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output checkpoint path for the blended soup checkpoint.",
    )
    return parser.parse_args()


def parse_weights(weights_arg: str, count: int) -> list[float] | None:
    if not weights_arg.strip():
        return None
    weights = [float(item.strip()) for item in weights_arg.split(",") if item.strip()]
    if len(weights) != count:
        raise ValueError(f"Expected {count} soup weights, got {len(weights)}.")
    return weights


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model = build_model(config["model"])
    checkpoint_paths = [Path(path) for path in args.checkpoint]
    weights = parse_weights(args.weights, len(checkpoint_paths))

    compatible_states: list[dict[str, torch.Tensor]] = []
    metadata: list[dict[str, object]] = []
    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        compatible_state, loaded_keys, skipped_keys, used_ema = make_compatible_checkpoint_state(
            model,
            checkpoint,
            prefer_ema=args.prefer_ema,
        )
        compatible_states.append(compatible_state)
        metadata.append(
            {
                "checkpoint": str(checkpoint_path),
                "loaded_keys": len(loaded_keys),
                "skipped_keys": len(skipped_keys),
                "used_ema": used_ema,
            }
        )

    soup_state = blend_compatible_states(compatible_states, weights=weights)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": soup_state,
        "ema_model": soup_state,
        "config": config,
        "soup": {
            "checkpoints": [str(path) for path in checkpoint_paths],
            "weights": weights if weights is not None else [1.0 / len(checkpoint_paths)] * len(checkpoint_paths),
            "prefer_ema": args.prefer_ema,
            "model_params": count_parameters(model),
            "sources": metadata,
        },
    }
    save_checkpoint(state, output_path)
    print(json.dumps({"output": str(output_path), "soup": state["soup"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
