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
)


def iter_metric_runs(root: Path, search_roots: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    runs: list[Path] = []
    for search_root in search_roots:
        if not search_root.exists():
            continue
        for metrics_path in search_root.rglob("metrics.csv"):
            run_dir = metrics_path.parent.resolve()
            if run_dir in seen:
                continue
            seen.add(run_dir)
            runs.append(run_dir)
    return runs


def collect_run_summary(root: Path, run_dir: Path) -> dict | None:
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        return None
    rows = read_metrics_csv(metrics_path)
    if not rows:
        return None
    try:
        best_row, metric_key = select_best_metric_row(rows)
    except ValueError:
        return None

    best_psnr = numeric(best_row.get(metric_key))
    best_ssim = numeric(best_row.get("val_ssim") or best_row.get("ssim"))
    epoch = best_row.get("epoch", "n/a")
    checkpoint_path = run_dir / "checkpoints" / "best.pth"
    return {
        "run": run_dir.name,
        "path": run_dir,
        "relative_path": run_dir.relative_to(root).as_posix(),
        "metric_key": metric_key,
        "psnr": best_psnr,
        "ssim": best_ssim,
        "epoch": epoch,
        "checkpoint_exists": checkpoint_path.exists(),
    }


def build_markdown(entries: list[dict], trusted_checkpoint_rel: str | None) -> str:
    lines = [
        "# LEADERBOARD",
        "",
        "Auto-generated benchmark/result leaderboard from discovered `metrics.csv` files.",
        "",
        "| Rank | Run | Best PSNR | Best SSIM | Epoch | Metric Key | Checkpoint | Path |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    trusted_abs = None
    if trusted_checkpoint_rel:
        trusted = trusted_checkpoint_rel[2:] if trusted_checkpoint_rel.startswith("./") else trusted_checkpoint_rel
        trusted_abs = trusted.replace("\\", "/")
    for index, entry in enumerate(entries, start=1):
        checkpoint = "yes" if entry["checkpoint_exists"] else "no"
        run_label = entry["run"]
        rel_best = f"{entry['relative_path']}/checkpoints/best.pth".replace("\\", "/")
        if trusted_abs and rel_best == trusted_abs:
            run_label += " (trusted-best)"
        psnr = "n/a" if entry["psnr"] is None else f"{entry['psnr']:.6f}"
        ssim = "n/a" if entry["ssim"] is None else f"{entry['ssim']:.6f}"
        lines.append(
            f"| {index} | `{run_label}` | {psnr} | {ssim} | {entry['epoch']} | "
            f"`{entry['metric_key']}` | {checkpoint} | `{entry['relative_path']}` |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a markdown leaderboard from discovered metrics.csv files.")
    parser.add_argument("--root", default=".", help="Workspace root")
    parser.add_argument("--program", default=None, help="Program id, e.g. P-2026-001")
    parser.add_argument(
        "--search-root",
        action="append",
        default=[],
        help="Directory to scan for metrics.csv, relative to root. Defaults to outputs and outputs/_sync.",
    )
    args = parser.parse_args()

    root = repo_root(args.root)
    program = find_active_program(root, args.program)
    status = read_yaml(program.status_path)
    current_best = status.get("current_best", {})

    search_roots = [root / "outputs", root / "outputs" / "_sync"]
    for item in args.search_root:
        path = Path(item)
        search_roots.append(path if path.is_absolute() else (root / path))

    entries = []
    for run_dir in iter_metric_runs(root, search_roots):
        summary = collect_run_summary(root, run_dir)
        if summary is not None:
            entries.append(summary)

    entries.sort(
        key=lambda item: (
            item["psnr"] if item["psnr"] is not None else float("-inf"),
            item["ssim"] if item["ssim"] is not None else float("-inf"),
        ),
        reverse=True,
    )

    leaderboard_path = program.root / "workspace" / "LEADERBOARD.md"
    body = build_markdown(entries, current_best.get("checkpoint"))
    leaderboard_path.write_text(body + "\n", encoding="utf-8", newline="\n")
    print(f"relay_leaderboard: updated {leaderboard_path}")


if __name__ == "__main__":
    main()
