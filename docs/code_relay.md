# Code Relay Guide

This repository uses a local `code relay` scaffold for long-running AI-assisted research work.

## Entry Files

- [AGENTS.md](/E:/learn_pgraduate/bicubic/AGENTS.md)
- [orchestrator/ALWAYS/BOOT.md](/E:/learn_pgraduate/bicubic/orchestrator/ALWAYS/BOOT.md)
- [orchestrator/ALWAYS/RESOURCE-MAP.yml](/E:/learn_pgraduate/bicubic/orchestrator/ALWAYS/RESOURCE-MAP.yml)
- [orchestrator/PROGRAMS/P-2026-001/PROGRAM.md](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/PROGRAM.md)
- [orchestrator/PROGRAMS/P-2026-001/STATUS.yml](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/STATUS.yml)
- [orchestrator/PROGRAMS/P-2026-001/workspace/CHECKPOINT.md](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/workspace/CHECKPOINT.md)
- [orchestrator/PROGRAMS/P-2026-001/workspace/HANDOFF.md](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/workspace/HANDOFF.md)

## Recommended Resume Order

1. Read `AGENTS.md`.
2. Follow the boot order in `orchestrator/ALWAYS/BOOT.md`.
3. Read the active program files in `orchestrator/PROGRAMS/P-2026-001/`.
4. Restore the trusted best checkpoint and the next recommended step from `CHECKPOINT.md` and `HANDOFF.md`.

## Current Active Program

- `P-2026-001`
- Goal: improve the fair single-stage ASRF `x4` benchmark mainline without breaking the non-end-to-end route or the lightweight budget.

## Current Trusted Best

- [best.pth](/E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish/checkpoints/best.pth)
- `PSNR 29.2726 / SSIM 0.8104`

## Local Automation Scripts

Run these with the project environment:

```powershell
E:\learn_pgraduate\bicubic\.venv\Scripts\python.exe scripts\relay_boot.py --root .
E:\learn_pgraduate\bicubic\.venv\Scripts\python.exe scripts\relay_checkpoint.py --root . --run-dir outputs\_sync\server_snapshot_20260328\best_asrf_x4_benchmark_polish --label benchmark_polish
E:\learn_pgraduate\bicubic\.venv\Scripts\python.exe scripts\relay_handoff.py --root . --completed "Your completed item" --next "Your next step"
E:\learn_pgraduate\bicubic\.venv\Scripts\python.exe scripts\relay_post_train.py --root . --run-dir outputs\your_run --label your_run_name
powershell -ExecutionPolicy Bypass -File scripts\relay_refresh.ps1
E:\learn_pgraduate\bicubic\.venv\Scripts\python.exe scripts\relay_leaderboard.py --root .
E:\learn_pgraduate\bicubic\.venv\Scripts\python.exe scripts\install_relay_hooks.py --root .
```

What they do:

- `relay_boot.py`: print the active boot order and current best summary
- `relay_checkpoint.py`: update `STATUS.yml` and append a machine-managed run block to `CHECKPOINT.md`
- `relay_handoff.py`: append a machine-managed session summary block to `HANDOFF.md`
- `relay_post_train.py`: run checkpoint and handoff updates together after a training run
- `relay_refresh.ps1`: one-command wrapper for boot + optional checkpoint refresh + optional handoff refresh
- `relay_leaderboard.py`: generate `LEADERBOARD.md` from discovered `metrics.csv` files
- `install_relay_hooks.py`: set `core.hooksPath` to `.githooks`

## Recommended Relay Flow

1. `AGENTS.md` defines the boot entry.
2. `relay_boot.py` restores the active program and current best context.
3. Training or evaluation produces a run directory with `metrics.csv` and checkpoints.
4. `relay_checkpoint.py` reads that run and updates:
   - `STATUS.yml`
   - machine-managed checkpoint block in `CHECKPOINT.md`
5. `relay_handoff.py` writes a machine-managed session summary block in `HANDOFF.md`
6. `train.py` now calls `relay_post_train.py` automatically when training finishes, so the checkpoint and handoff refresh can happen without manual intervention.
7. `relay_post_train.py` also refreshes the leaderboard after training.

## Leaderboard

The relay leaderboard lives at:

- [LEADERBOARD.md](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/workspace/LEADERBOARD.md)

It is generated from discovered `metrics.csv` files under `outputs/` and `outputs/_sync/`, then sorted by best PSNR.

Use this to answer:

- Which run is currently strongest
- Which branch is close but still below the trusted best
- Whether a new experiment is actually better or just different

## Git Hooks

This repository now includes local hook templates:

- [.githooks/pre-commit](/E:/learn_pgraduate/bicubic/.githooks/pre-commit)
- [.githooks/post-merge](/E:/learn_pgraduate/bicubic/.githooks/post-merge)

Install them with:

```powershell
E:\learn_pgraduate\bicubic\.venv\Scripts\python.exe scripts\install_relay_hooks.py --root .
```

Hook behavior:

- `pre-commit`
  - refreshes the machine-managed handoff block
  - refreshes the leaderboard
  - stages the updated handoff and leaderboard files
- `post-merge`
  - refreshes checkpoint information from the trusted best run if possible
  - refreshes the machine-managed handoff block
  - refreshes the leaderboard

For manual refresh, use:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\relay_refresh.ps1
```

For refresh from a specific run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\relay_refresh.ps1 `
  -RunDir outputs\_sync\server_snapshot_20260328\best_asrf_x4_benchmark_polish `
  -Label benchmark_polish `
  -Completed "Reviewed best run" `
  -Next "Launch next fair benchmark branch"
```
