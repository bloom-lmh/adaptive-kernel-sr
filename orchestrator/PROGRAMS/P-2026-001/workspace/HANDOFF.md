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
