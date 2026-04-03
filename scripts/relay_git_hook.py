from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from relay_common import derive_run_dir_from_checkpoint, find_active_program, read_yaml, repo_root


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


def run_python(root: Path, script_name: str, args: list[str]) -> None:
    command = [sys.executable, str((root / "scripts" / script_name).resolve()), *args]
    rc, out, err = run_step(command, root)
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    if rc != 0:
        raise SystemExit(rc)


def git_add(root: Path, *paths: Path) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if not existing:
        return
    rc, out, err = run_step(["git", "add", *existing], root)
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    if rc != 0:
        raise SystemExit(rc)


def handle_pre_commit(root: Path, program_id: str | None) -> None:
    program = find_active_program(root, program_id)
    run_python(
        root,
        "relay_handoff.py",
        ["--root", str(root), *(["--program", program.program_id] if program_id else []), "--note", "pre-commit hook refreshed relay state"],
    )
    run_python(root, "relay_leaderboard.py", ["--root", str(root), *(["--program", program.program_id] if program_id else [])])
    git_add(root, program.handoff_path, program.root / "workspace" / "LEADERBOARD.md")


def handle_post_merge(root: Path, program_id: str | None) -> None:
    program = find_active_program(root, program_id)
    status = read_yaml(program.status_path)
    current_best = status.get("current_best", {})
    run_dir = derive_run_dir_from_checkpoint(root, current_best.get("checkpoint"))
    if run_dir is not None:
        run_python(
            root,
            "relay_checkpoint.py",
            [
                "--root",
                str(root),
                *(["--program", program.program_id] if program_id else []),
                "--run-dir",
                str(run_dir),
                "--label",
                str(current_best.get("line", run_dir.name)),
            ],
        )
    run_python(
        root,
        "relay_handoff.py",
        ["--root", str(root), *(["--program", program.program_id] if program_id else []), "--note", "post-merge hook refreshed relay state"],
    )
    run_python(root, "relay_leaderboard.py", ["--root", str(root), *(["--program", program.program_id] if program_id else [])])


def main() -> None:
    parser = argparse.ArgumentParser(description="Code relay git hook handler.")
    parser.add_argument("--root", default=".", help="Workspace root")
    parser.add_argument("--hook", required=True, choices=["pre-commit", "post-merge"])
    parser.add_argument("--program", default=None, help="Program id, e.g. P-2026-001")
    args = parser.parse_args()

    root = repo_root(args.root)
    if not (root / "orchestrator").exists():
        print("relay_git_hook: skipped (no orchestrator directory found)")
        return

    if args.hook == "pre-commit":
        handle_pre_commit(root, args.program)
    elif args.hook == "post-merge":
        handle_post_merge(root, args.program)


if __name__ == "__main__":
    main()
