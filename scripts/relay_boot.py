from __future__ import annotations

import argparse
from pathlib import Path

from relay_common import find_active_program, pretty_json, repo_root


def build_summary(root: Path, program_id: str | None) -> dict:
    program = find_active_program(root, program_id)
    status = program.status
    current_best = status.get("current_best", {})
    progress = status.get("progress", {})
    return {
        "workspace_root": str(root),
        "active_program": program.program_id,
        "boot_sequence": [
            str((root / "AGENTS.md").resolve()),
            str((root / "orchestrator" / "ALWAYS" / "BOOT.md").resolve()),
            str((root / "orchestrator" / "ALWAYS" / "CORE.md").resolve()),
            str((root / "orchestrator" / "ALWAYS" / "DEV-FLOW.md").resolve()),
            str((root / "orchestrator" / "ALWAYS" / "RESOURCE-MAP.yml").resolve()),
            str(program.program_path.resolve()),
            str(program.status_path.resolve()),
            str(program.scope_path.resolve()),
            str(program.checkpoint_path.resolve()),
            str(program.handoff_path.resolve()),
        ],
        "current_best": current_best,
        "doing": progress.get("doing", []),
        "next": progress.get("next", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the active code relay boot context.")
    parser.add_argument("--root", default=".", help="Workspace root")
    parser.add_argument("--program", default=None, help="Program id, e.g. P-2026-001")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    args = parser.parse_args()

    root = repo_root(args.root)
    summary = build_summary(root, args.program)
    if args.json:
        print(pretty_json(summary))
        return

    print("Code Relay Boot")
    print(f"- Workspace: {summary['workspace_root']}")
    print(f"- Active Program: {summary['active_program']}")
    best = summary["current_best"] or {}
    if best:
        print(
            f"- Current Best: {best.get('line', 'unknown')} | "
            f"PSNR {best.get('psnr', 'n/a')} | SSIM {best.get('ssim', 'n/a')}"
        )
    print("- Boot Sequence:")
    for path in summary["boot_sequence"]:
        print(f"  - {path}")
    if summary["doing"]:
        print("- Doing:")
        for item in summary["doing"]:
            print(f"  - {item}")
    if summary["next"]:
        print("- Next:")
        for item in summary["next"]:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
