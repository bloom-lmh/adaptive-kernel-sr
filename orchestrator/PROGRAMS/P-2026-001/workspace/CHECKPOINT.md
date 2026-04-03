# CHECKPOINT

Last updated: 2026-04-03

## Trusted Best

- Line: `single-stage ASRF x4 benchmark_polish`
- Metric: `PSNR 29.2726 / SSIM 0.8104`
- Checkpoint:
  - [best.pth](/E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish/checkpoints/best.pth)

## Local Provenance

- Imported server snapshot:
  - [best_asrf_x4_benchmark_polish](/E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish)
- Failed progressive snapshot:
  - [progressive_asrf_headwarm_failed](/E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/progressive_asrf_headwarm_failed)

## Ruled-Out Branches

- `progressive ASRF headwarm/joint`
  - unstable
  - stage2 repeatedly underperformed
  - non-finite gradients were observed
- `benchmark_structure_focus`
  - useful signal for structure recovery
  - not safe as final benchmark line due to test-distribution leakage

## Most Recent Fair Branch Outcomes

- `benchmark_structure_adapter`
  - stable
  - near-best but below trusted best
- `benchmark_structure_adapter_joint`
  - extremely close to best
  - did not beat trusted best
- `benchmark_structure_adapter_polish`
  - `29.2721 / 0.810405`
  - effectively tied in SSIM, slightly below in PSNR
- `benchmark_residual_refiner`
  - stable
  - `29.2710 / 0.81038`
  - did not beat trusted best

## Current Decision

Keep the old `benchmark_polish` checkpoint as the trusted mainline until a fair branch clearly exceeds it.

<!-- AUTO-CHECKPOINT:START -->
## Auto-updated Run Snapshot

- Run: `benchmark_polish`
- Epoch: `11`
- Best metric column: `val_psnr`
- Best PSNR: `29.272615524172224`
- Best SSIM: `0.8104157555103302`
- Metrics: [metrics.csv](E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish/metrics.csv)
- Config: [config.yaml](E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish/config.yaml)
- Checkpoint: [best.pth](E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish/checkpoints/best.pth)
<!-- AUTO-CHECKPOINT:END -->
