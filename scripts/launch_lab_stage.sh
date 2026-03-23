#!/usr/bin/env bash
set -euo pipefail

SESSION=""
WORKTREE=""
VENV_PYTHON="/home/lmh/bicubic/.venv/bin/python"
DATA_DIR="/home/lmh/bicubic/data"
CONFIG="configs/train_x4.yaml"
TRAIN_STAGE=""
RESUME=""
KILL_PATTERN=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session)
      SESSION="$2"
      shift 2
      ;;
    --worktree)
      WORKTREE="$2"
      shift 2
      ;;
    --venv-python)
      VENV_PYTHON="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --train-stage)
      TRAIN_STAGE="$2"
      shift 2
      ;;
    --resume)
      RESUME="$2"
      shift 2
      ;;
    --kill-pattern)
      KILL_PATTERN="$2"
      shift 2
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$SESSION" || -z "$WORKTREE" || -z "$TRAIN_STAGE" ]]; then
  echo "Usage: $0 --session NAME --worktree DIR --train-stage STAGE [--config PATH] [--resume CKPT] [--kill-pattern PATTERN] [-- extra args]" >&2
  exit 1
fi

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Python executable not found: $VENV_PYTHON" >&2
  exit 1
fi

mkdir -p "$WORKTREE"
ln -sfn "$DATA_DIR" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"

if [[ -n "$KILL_PATTERN" ]]; then
  while IFS= read -r pid; do
    [[ -z "$pid" ]] && continue
    if [[ "$pid" != "$$" && "$pid" != "$PPID" ]]; then
      kill "$pid" 2>/dev/null || true
    fi
  done < <(pgrep -f "$KILL_PATTERN" 2>/dev/null || true)
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux kill-session -t "$SESSION"
fi

LAUNCH_CMD="cd '$WORKTREE' && export PYTHONUNBUFFERED=1 && '$VENV_PYTHON' train.py --config '$CONFIG' --train_stage '$TRAIN_STAGE'"
if [[ -n "$RESUME" ]]; then
  LAUNCH_CMD="$LAUNCH_CMD --resume '$RESUME'"
fi
for arg in "${EXTRA_ARGS[@]}"; do
  LAUNCH_CMD="$LAUNCH_CMD '$arg'"
done

echo "Launching session: $SESSION"
echo "Worktree: $WORKTREE"
echo "Command: $LAUNCH_CMD"
tmux new-session -d -s "$SESSION" "bash -lc \"$LAUNCH_CMD\""
tmux ls
