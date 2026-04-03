from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from relay_common import repo_root


def script_path(root: Path, name: str) -> Path:
    return (root / "scripts" / name).resolve()


def run_step(command: list[str], cwd: Path) -> tuple[int, str, str]:
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run code relay checkpoint and handoff updates after training.")
    parser.add_argument("--root", default=".", help="Workspace root")
    parser.add_argument("--program", default=None, help="Program id, e.g. P-2026-001")
    parser.add_argument("--run-dir", required=True, help="Experiment output directory containing metrics.csv")
    parser.add_argument("--label", required=True, help="Run label written into relay files")
    parser.add_argument("--note", action="append", default=[], help="Extra notes appended to handoff")
    parser.add_argument("--completed", action="append", default=[], help="Completed items appended to handoff")
    args = parser.parse_args()

    root = repo_root(args.root)
    if not (root / "orchestrator").exists():
        print("relay_post_train: skipped (no orchestrator directory found)")
        return

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (root / run_dir).resolve()

    checkpoint_cmd = [
        sys.executable,
        str(script_path(root, "relay_checkpoint.py")),
        "--root",
        str(root),
        "--run-dir",
        str(run_dir),
        "--label",
        args.label,
    ]
    if args.program:
        checkpoint_cmd.extend(["--program", args.program])

    rc, out, err = run_step(checkpoint_cmd, root)
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    if rc != 0:
        raise SystemExit(rc)

    handoff_cmd = [
        sys.executable,
        str(script_path(root, "relay_handoff.py")),
        "--root",
        str(root),
        "--completed",
        f"Finished training run `{args.label}`",
    ]
    if args.program:
        handoff_cmd.extend(["--program", args.program])
    for item in args.completed:
        handoff_cmd.extend(["--completed", item])
    handoff_cmd.extend(["--note", f"Latest finished run: `{args.label}`"])
    for item in args.note:
        handoff_cmd.extend(["--note", item])

    rc, out, err = run_step(handoff_cmd, root)
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    if rc != 0:
        raise SystemExit(rc)

    leaderboard_cmd = [
        sys.executable,
        str(script_path(root, "relay_leaderboard.py")),
        "--root",
        str(root),
    ]
    if args.program:
        leaderboard_cmd.extend(["--program", args.program])
    rc, out, err = run_step(leaderboard_cmd, root)
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
