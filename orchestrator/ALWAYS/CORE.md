# CORE

## Research Constraints

- Final methods must remain non-end-to-end: predict intermediate reconstruction parameters before image synthesis.
- Intermediate parameters should stay usable for future sharpening, denoising, or hybrid reconstruction workflows.
- Fair benchmark claims must avoid leakage from `Urban100` and `Manga109` into the final training line.
- Keep the main deployment line lightweight and engineering-friendly.

## Current Trusted Baseline

- Model family: single-stage `AdaptiveSparseKernelSRNet`
- Best trusted run: `x4 benchmark_polish`
- Best local checkpoint:
  - [best.pth](/E:/learn_pgraduate/bicubic/outputs/_sync/server_snapshot_20260328/best_asrf_x4_benchmark_polish/checkpoints/best.pth)
- Best trusted metric:
  - `PSNR 29.2726`
  - `SSIM 0.8104`

## Current Cautions

- `progressive ASRF` remains a research branch, not a production mainline.
- Structure-enhanced branches must be benchmark-safe.
- Tiny deltas below about `0.001 dB` should be treated as ties unless supported by repeated evaluation.
