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
```

What they do:

- `relay_boot.py`: print the active boot order and current best summary
- `relay_checkpoint.py`: update `STATUS.yml` and append a machine-managed run block to `CHECKPOINT.md`
- `relay_handoff.py`: append a machine-managed session summary block to `HANDOFF.md`
- `relay_post_train.py`: run checkpoint and handoff updates together after a training run
