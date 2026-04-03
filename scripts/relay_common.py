from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError as exc:  # pragma: no cover - import guard
    raise SystemExit(
        "PyYAML is required for relay scripts. Run them with the project environment, "
        "for example: .venv\\Scripts\\python.exe scripts\\relay_boot.py"
    ) from exc


@dataclass
class ActiveProgram:
    program_id: str
    root: Path
    status_path: Path
    checkpoint_path: Path
    handoff_path: Path
    program_path: Path
    scope_path: Path
    status: dict[str, Any]


def repo_root(start: str | Path | None = None) -> Path:
    path = Path(start or ".").resolve()
    if path.is_file():
        path = path.parent
    return path


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object in {path}")
    return data


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)


def find_active_program(root: Path, program_id: str | None = None) -> ActiveProgram:
    programs_dir = root / "orchestrator" / "PROGRAMS"
    if not programs_dir.exists():
        raise FileNotFoundError(f"Programs directory not found: {programs_dir}")
    candidates = sorted([p for p in programs_dir.iterdir() if p.is_dir()])
    if not candidates:
        raise FileNotFoundError(f"No program directories found under {programs_dir}")

    if program_id:
        target = programs_dir / program_id
        if not target.exists():
            raise FileNotFoundError(f"Program not found: {target}")
        candidates = [target]

    scored: list[tuple[int, Path, dict[str, Any]]] = []
    for candidate in candidates:
        status_path = candidate / "STATUS.yml"
        if not status_path.exists():
            continue
        status = read_yaml(status_path)
        score = 0 if status.get("status") == "in_progress" else 1
        scored.append((score, candidate, status))

    if not scored:
        raise FileNotFoundError("No program with STATUS.yml found")

    _, chosen, status = sorted(scored, key=lambda item: (item[0], item[1].name))[0]
    return ActiveProgram(
        program_id=chosen.name,
        root=chosen,
        status_path=chosen / "STATUS.yml",
        checkpoint_path=chosen / "workspace" / "CHECKPOINT.md",
        handoff_path=chosen / "workspace" / "HANDOFF.md",
        program_path=chosen / "PROGRAM.md",
        scope_path=chosen / "SCOPE.yml",
        status=status,
    )


def read_metrics_csv(metrics_path: Path) -> list[dict[str, str]]:
    with metrics_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader)


def numeric(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def select_best_metric_row(rows: list[dict[str, str]]) -> tuple[dict[str, str], str]:
    if not rows:
        raise ValueError("No metric rows found")
    metric_candidates = [
        "val_psnr",
        "psnr",
        "val_stage2_psnr",
        "stage2_psnr",
        "val_stage1_psnr",
        "stage1_psnr",
    ]
    metric_key = next((key for key in metric_candidates if key in rows[0]), None)
    if not metric_key:
        raise ValueError("No PSNR-like column found in metrics.csv")

    valid_rows = [(numeric(row.get(metric_key)), row) for row in rows]
    valid_rows = [(score, row) for score, row in valid_rows if score is not None]
    if not valid_rows:
        raise ValueError(f"No numeric values in {metric_key}")

    valid_rows.sort(key=lambda item: item[0], reverse=True)
    return valid_rows[0][1], metric_key


def derive_run_dir_from_checkpoint(root: Path, checkpoint_ref: str | None) -> Path | None:
    if not checkpoint_ref:
        return None
    checkpoint_path = str(checkpoint_ref).strip()
    if checkpoint_path.startswith("./"):
        checkpoint_path = checkpoint_path[2:]
    candidate = Path(checkpoint_path)
    if not candidate.is_absolute():
        candidate = (root / candidate).resolve()
    if candidate.name == "best.pth" and candidate.parent.name == "checkpoints":
        run_dir = candidate.parent.parent
        if (run_dir / "metrics.csv").exists():
            return run_dir
    return None


def git_output(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.stdout.strip()


def upsert_managed_block(text: str, name: str, body: str) -> str:
    start = f"<!-- {name}:START -->"
    end = f"<!-- {name}:END -->"
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start in text and end in text:
        prefix = text.split(start, 1)[0].rstrip()
        suffix = text.split(end, 1)[1].lstrip()
        parts = [prefix, block, suffix]
        return "\n\n".join(part for part in parts if part).rstrip() + "\n"
    base = text.rstrip()
    if base:
        return base + "\n\n" + block + "\n"
    return block + "\n"


def pretty_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
