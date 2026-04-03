from __future__ import annotations

import argparse
from pathlib import Path

from relay_common import (
    find_active_program,
    numeric,
    read_metrics_csv,
    read_yaml,
    repo_root,
    select_best_metric_row,
    upsert_managed_block,
    write_yaml,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update STATUS.yml and CHECKPOINT.md from an experiment directory.")
    parser.add_argument("--root", default=".", help="Workspace root")
    parser.add_argument("--program", default=None, help="Program id, e.g. P-2026-001")
    parser.add_argument("--run-dir", required=True, help="Experiment output directory containing metrics.csv")
    parser.add_argument("--label", default=None, help="Human-readable line label")
    parser.add_argument("--force", action="store_true", help="Update current_best even if metrics are lower")
    args = parser.parse_args()

    root = repo_root(args.root)
    program = find_active_program(root, args.program)
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (root / run_dir).resolve()

    metrics_path = run_dir / "metrics.csv"
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "checkpoints" / "best.pth"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.csv not found under {run_dir}")

    rows = read_metrics_csv(metrics_path)
    best_row, metric_key = select_best_metric_row(rows)
    best_psnr = numeric(best_row.get(metric_key))
    best_ssim = numeric(best_row.get("val_ssim") or best_row.get("ssim"))
    epoch = best_row.get("epoch", "n/a")
    label = args.label or run_dir.name

    status = read_yaml(program.status_path)
    current_best = status.get("current_best", {})
    current_psnr = numeric(current_best.get("psnr"))
    should_update = args.force or current_psnr is None or (best_psnr is not None and best_psnr > current_psnr)

    if should_update:
        status["current_best"] = {
            "line": label,
            "psnr": round(best_psnr, 6) if best_psnr is not None else current_best.get("psnr"),
            "ssim": round(best_ssim, 6) if best_ssim is not None else current_best.get("ssim"),
            "checkpoint": f"./{checkpoint_path.relative_to(root).as_posix()}" if checkpoint_path.exists() else current_best.get("checkpoint", ""),
        }
        write_yaml(program.status_path, status)

    checkpoint_text = program.checkpoint_path.read_text(encoding="utf-8") if program.checkpoint_path.exists() else "# CHECKPOINT\n"
    managed = (
        f"## Auto-updated Run Snapshot\n\n"
        f"- Run: `{label}`\n"
        f"- Epoch: `{epoch}`\n"
        f"- Best metric column: `{metric_key}`\n"
        f"- Best PSNR: `{best_psnr}`\n"
        f"- Best SSIM: `{best_ssim}`\n"
        f"- Metrics: [{metrics_path.name}]({metrics_path.as_posix()})\n"
        f"- Config: [{config_path.name}]({config_path.as_posix()})\n"
        f"- Checkpoint: [{checkpoint_path.name}]({checkpoint_path.as_posix()})" if checkpoint_path.exists() else
        f"## Auto-updated Run Snapshot\n\n"
        f"- Run: `{label}`\n"
        f"- Epoch: `{epoch}`\n"
        f"- Best metric column: `{metric_key}`\n"
        f"- Best PSNR: `{best_psnr}`\n"
        f"- Best SSIM: `{best_ssim}`\n"
        f"- Metrics: [{metrics_path.name}]({metrics_path.as_posix()})\n"
        f"- Config: [{config_path.name}]({config_path.as_posix()})\n"
        f"- Checkpoint: `missing`"
    )
    checkpoint_text = upsert_managed_block(checkpoint_text, "AUTO-CHECKPOINT", managed)
    program.checkpoint_path.write_text(checkpoint_text, encoding="utf-8", newline="\n")

    outcome = "updated current_best" if should_update else "kept existing current_best"
    print(f"relay_checkpoint: {outcome}")
    print(f"run={label}")
    print(f"best_psnr={best_psnr}")
    print(f"best_ssim={best_ssim}")


if __name__ == "__main__":
    main()
