from __future__ import annotations

import argparse
from pathlib import Path

from relay_common import find_active_program, git_output, read_yaml, repo_root, upsert_managed_block


def repeated_arg(value: list[str] | None) -> list[str]:
    return [item.strip() for item in (value or []) if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Update HANDOFF.md with a machine-generated summary block.")
    parser.add_argument("--root", default=".", help="Workspace root")
    parser.add_argument("--program", default=None, help="Program id, e.g. P-2026-001")
    parser.add_argument("--completed", action="append", help="Completed item", default=[])
    parser.add_argument("--doing", action="append", help="In-progress item", default=[])
    parser.add_argument("--next", action="append", help="Next-step item", default=[])
    parser.add_argument("--note", action="append", help="Attention note", default=[])
    args = parser.parse_args()

    root = repo_root(args.root)
    program = find_active_program(root, args.program)
    status = read_yaml(program.status_path)
    current_best = status.get("current_best", {})

    branch = git_output(root, "branch", "--show-current") or "unknown"
    last_commit = git_output(root, "log", "-1", "--oneline") or "unknown"
    dirty = git_output(root, "status", "--short")

    completed_items = repeated_arg(args.completed)
    doing_items = repeated_arg(args.doing) or list(status.get("progress", {}).get("doing", []))
    next_items = repeated_arg(args.next) or list(status.get("progress", {}).get("next", []))
    note_items = repeated_arg(args.note)

    lines = [
        "## Auto-generated Session Summary",
        "",
        f"- Branch: `{branch}`",
        f"- Last commit: `{last_commit}`",
        f"- Workspace dirty: `{bool(dirty)}`",
    ]
    if current_best:
        lines.extend(
            [
                f"- Trusted best line: `{current_best.get('line', 'unknown')}`",
                f"- Trusted best PSNR: `{current_best.get('psnr', 'n/a')}`",
                f"- Trusted best SSIM: `{current_best.get('ssim', 'n/a')}`",
                f"- Trusted best checkpoint: `{current_best.get('checkpoint', 'n/a')}`",
            ]
        )

    if completed_items:
        lines.extend(["", "### Completed"])
        lines.extend([f"- {item}" for item in completed_items])
    if doing_items:
        lines.extend(["", "### Doing"])
        lines.extend([f"- {item}" for item in doing_items])
    if next_items:
        lines.extend(["", "### Next"])
        lines.extend([f"- {item}" for item in next_items])
    if note_items:
        lines.extend(["", "### Notes"])
        lines.extend([f"- {item}" for item in note_items])
    if dirty:
        lines.extend(["", "### Git Status", "```text", dirty, "```"])

    handoff_text = program.handoff_path.read_text(encoding="utf-8") if program.handoff_path.exists() else "# HANDOFF\n"
    handoff_text = upsert_managed_block(handoff_text, "AUTO-HANDOFF", "\n".join(lines))
    program.handoff_path.write_text(handoff_text, encoding="utf-8", newline="\n")
    print(f"relay_handoff: updated {program.handoff_path}")


if __name__ == "__main__":
    main()
