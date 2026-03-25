#!/usr/bin/env bash
set -euo pipefail

BRANCH="main"
BARE_REPO="/home/lmh/repos/adaptive-kernel-sr.git"
WORKTREE="/home/lmh/adaptive-kernel-sr"
SHARED_DATA_DIR="/home/lmh/bicubic/data"
ALLOW_DIRTY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --branch)
      BRANCH="$2"
      shift 2
      ;;
    --bare-repo)
      BARE_REPO="$2"
      shift 2
      ;;
    --worktree)
      WORKTREE="$2"
      shift 2
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

echo "Deploying branch '$BRANCH'"
echo "Bare repo: $BARE_REPO"
echo "Worktree: $WORKTREE"

if [[ ! -d "$BARE_REPO" ]]; then
  echo "Bare repo not found: $BARE_REPO" >&2
  exit 1
fi

mkdir -p "$(dirname "$WORKTREE")"

if [[ -d "$WORKTREE/.git" ]]; then
  if [[ $ALLOW_DIRTY -ne 1 ]]; then
    if [[ -n "$(git -C "$WORKTREE" status --porcelain)" ]]; then
      echo "Refusing to update dirty worktree: $WORKTREE" >&2
      exit 1
    fi
  fi

  if pgrep -af "$WORKTREE" >/dev/null 2>&1; then
    echo "Refusing to update while processes are using worktree: $WORKTREE" >&2
    exit 1
  fi

  if ! git -C "$WORKTREE" remote get-url origin >/dev/null 2>&1; then
    git -C "$WORKTREE" remote add origin "$BARE_REPO"
  else
    git -C "$WORKTREE" remote set-url origin "$BARE_REPO"
  fi

  git -C "$WORKTREE" fetch origin "$BRANCH"
  if git -C "$WORKTREE" show-ref --verify --quiet "refs/heads/$BRANCH"; then
    git -C "$WORKTREE" checkout "$BRANCH"
  else
    git -C "$WORKTREE" checkout -b "$BRANCH" "origin/$BRANCH"
  fi
  git -C "$WORKTREE" merge --ff-only "origin/$BRANCH"
else
  if [[ -e "$WORKTREE" ]] && [[ -n "$(find "$WORKTREE" -mindepth 1 -maxdepth 1 2>/dev/null)" ]]; then
    echo "Target directory exists and is not an empty git worktree: $WORKTREE" >&2
    exit 1
  fi
  rm -rf "$WORKTREE"
  git clone --branch "$BRANCH" "$BARE_REPO" "$WORKTREE"
fi

if [[ ! -e "$WORKTREE/data" ]] && [[ -d "$SHARED_DATA_DIR" ]]; then
  ln -s "$SHARED_DATA_DIR" "$WORKTREE/data"
fi

echo "Deployment complete."
git -C "$WORKTREE" rev-parse --short HEAD
