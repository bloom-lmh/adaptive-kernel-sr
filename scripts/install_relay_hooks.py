from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from relay_common import repo_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Install repository-local code relay git hooks.")
    parser.add_argument("--root", default=".", help="Workspace root")
    args = parser.parse_args()

    root = repo_root(args.root)
    hooks_dir = root / ".githooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "config", "core.hooksPath", ".githooks"],
        cwd=str(root),
        check=True,
    )
    print(f"Installed code relay hooks with core.hooksPath=.githooks in {root}")


if __name__ == "__main__":
    main()
