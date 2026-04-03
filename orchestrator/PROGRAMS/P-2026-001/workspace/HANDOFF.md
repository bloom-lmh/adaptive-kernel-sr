# HANDOFF

## Completed

- Established local `code relay` scaffolding for this repository.
- Preserved the single-stage ASRF `benchmark_polish` checkpoint as the trusted best fair line.
- Imported the strongest checkpoint and the failed progressive logs back to local snapshots.
- Tested several fair follow-up branches:
  - structure adapter
  - structure adapter joint
  - structure adapter polish
  - residual sparse refiner

## In Progress

- Continue fair, lightweight, non-end-to-end improvements on top of the trusted single-stage ASRF line.
- Avoid spending more server time on unstable progressive variants until stage2 stability is redesigned.

## Next Recommended Steps

1. Start from the trusted best checkpoint, not from a later almost-tie branch.
2. Prefer small structural modules that only activate on high-structure regions.
3. Keep teacher distillation as a safety net so average benchmark performance does not drop.
4. Treat changes below roughly `0.001 dB` as ties unless repeated or supported by broader benchmark gains.
5. If a new fair branch wins, update `STATUS.yml`, `CHECKPOINT.md`, and this handoff immediately.

## Attention Notes

- Final public benchmark claims should stay `DF2K`-safe. Do not mix `Urban100` or `Manga109` into final training.
- The current repo name is still `bicubic`, but the active mainline is ASRF-based and no longer limited to fixed `4x4` bicubic-style kernels.
- Progressive ASRF is still a research branch; it is not the current deployment or benchmark mainline.

<!-- AUTO-HANDOFF:START -->
## Auto-generated Session Summary

- Branch: `main`
- Last commit: `a46bb1d Add relay refresh wrapper`
- Workspace dirty: `True`
- Trusted best line: `benchmark_polish`
- Trusted best PSNR: `29.272616`
- Trusted best SSIM: `0.810416`
- Trusted best checkpoint: `./outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish/checkpoints/best.pth`

### Doing
- Keep the trusted best single-stage ASRF as the mainline benchmark reference.
- Test only benchmark-safe structural improvements that can beat the trusted best without data leakage.

### Next
- Continue from the strongest fair branch, not from progressive.
- Prefer small structural modules or conservative second-pass reconstruction that preserve average benchmark performance.
- Update handoff files whenever a new fair run wins or a branch is ruled out.

### Notes
- pre-commit hook refreshed relay state

### Git Status
```text
A  .githooks/post-merge
A  .githooks/pre-commit
M  docs/code_relay.md
M  orchestrator/PROGRAMS/P-2026-001/workspace/HANDOFF.md
A  orchestrator/PROGRAMS/P-2026-001/workspace/LEADERBOARD.md
A  scripts/install_relay_hooks.py
M  scripts/relay_common.py
A  scripts/relay_git_hook.py
A  scripts/relay_leaderboard.py
M  scripts/relay_post_train.py
```
<!-- AUTO-HANDOFF:END -->
