# Adaptive Sparse Reconstruction Field Architecture

## Goal

Upgrade the current `4x4` kernel reconstruction framework into a more expressive but still lightweight
non-end-to-end super-resolution system.

Core constraints:
- still generate intermediate reconstruction parameters instead of directly regressing HR pixels
- still support task-aware sharpening / denoising modulation
- still support cooperation with bicubic interpolation
- remain lightweight enough for tunnel monitoring deployment

## Proposed Model Name

- repository-facing name: `AdaptiveSparseKernelSRNet`
- paper-facing name: `Adaptive Sparse Reconstruction Field for Tunnel SR`
- short name: `ASRF-SR`

## High-Level Idea

Replace the fixed-grid `4x4` reconstruction kernel with a sparse adaptive reconstruction field:

- predict a small number of sampling offsets
- predict adaptive combination weights
- predict support scale / anisotropy / direction hints
- reconstruct HR through a differentiable sampling-and-aggregation layer

This keeps the method non-end-to-end because the network outputs reconstruction parameters rather than
the final HR image directly.

## Why This Is Better Than Fixed 8x8 Free Kernels

- avoids parameter explosion from predicting dense `8x8` free kernels
- gives a larger effective support region through sparse learned offsets
- adapts sampling shape to edges, texture, line-art, flat areas
- can be modulated naturally for sharpening and denoising tasks

## Recommended Form

Use a progressive `x2 -> x2` design for `x4`:

1. stage 1 predicts sparse reconstruction parameters for `x2`
2. differentiable sparse reconstruction generates intermediate SR image
3. stage 2 predicts sparse reconstruction parameters again for `x2`
4. final HR is reconstructed from the stage 2 parameter field

This is more stable than directly predicting a very large one-shot `x4` reconstruction field.

## Tensor Design

For each stage and each LR location:

- `K` sparse support points
- `scale^2` subpixel positions

Recommended default:
- `K = 8` for first implementation
- `scale = 2` per stage
- `num_experts = 4`

Per stage output heads:

- `offsets`: `[B, scale^2, K, 2, H, W]`
- `weights`: `[B, scale^2, K, H, W]`
- `expert_logits`: `[B, scale^2, num_experts, H, W]`
- `support_scale`: `[B, scale^2, 1, H, W]`
- `anisotropy`: `[B, scale^2, 1, H, W]`
- `direction`: `[B, scale^2, 2, H, W]`

Optional task heads:

- `sharp_gain`: `[B, scale^2, 1, H, W]`
- `denoise_gain`: `[B, scale^2, 1, H, W]`

## Reconstruction Equation

At one subpixel location:

```text
I_hr(x) = alpha(x) * I_bicubic(x)
        + (1 - alpha(x)) * sum_i w_i(x) * sample(I_lr, p_i(x))
```

Where:
- `p_i(x)` is the adaptive sparse sample position
- `w_i(x)` is the normalized sample weight
- `alpha(x)` is the bicubic cooperation gate

This preserves cooperation with bicubic interpolation while allowing stronger local adaptation.

## Lightweight Parameterization

To avoid heavy parameter growth:

- do not output dense per-pixel free kernels
- predict only `K` sparse samples
- use `num_experts` small expert templates
- refine offsets and weights relative to bicubic-style anchor patterns

Recommended expert families:
- smooth expert
- edge expert
- texture expert
- line-art expert

Per location:
- predict expert mixture coefficients
- predict offset residuals relative to expert anchor points
- predict weight residuals relative to expert anchor weights

This gives larger effective support without large dense kernel tensors.

## Module Layout

### 1. Model Entry

Add:

- `models/adaptive_sparse_kernel_sr.py`

Responsibilities:
- overall network entry
- stage orchestration
- task mode control
- details dictionary for visualization

Main class:
- `AdaptiveSparseKernelSRNet`

### 2. Sparse Reconstruction Layer

Add:

- `models/sparse_reconstruction.py`

Responsibilities:
- differentiable sparse sampling
- offset-based reconstruction
- bicubic cooperation
- stage-wise reconstruction

Main classes:
- `DifferentiableSparseReconstructionLayer`
- `ProgressiveSparseReconstructionLayer`

### 3. Sparse Parameter Heads

Add:

- `models/asrf_heads.py`

Responsibilities:
- offsets head
- weights head
- expert routing head
- support-shape head
- task modulation heads

Main classes:
- `SparseOffsetHead`
- `SparseWeightHead`
- `SparseExpertRouter`
- `SupportShapeHead`
- `TaskGainHead`

### 4. Shared Blocks

Add:

- `models/asrf_blocks.py`

Responsibilities:
- lightweight shared backbone blocks
- expert embedding blocks
- offset refinement blocks
- sparse context fusion blocks

### 5. Sparse Priors / Anchors

Add:

- `models/asrf_priors.py`

Responsibilities:
- predefined bicubic-style anchor offsets
- expert anchor initialization
- directional support templates
- task-specific anchor residual templates

Main functions:
- `build_bicubic_sparse_anchors`
- `build_expert_anchor_bank`
- `build_directional_support_bank`

### 6. Regularization Losses

Add:

- `losses/asrf_losses.py`

Responsibilities:
- offset smoothness loss
- expert entropy / sparsity loss
- support consistency loss
- bicubic deviation regularization

Main functions:
- `offset_smoothness_loss`
- `expert_sparsity_loss`
- `support_consistency_loss`
- `bicubic_anchor_regularization`

## File Tree

```text
models/
  __init__.py
  adaptive_sparse_kernel_sr.py
  sparse_reconstruction.py
  asrf_heads.py
  asrf_blocks.py
  asrf_priors.py

losses/
  asrf_losses.py

configs/
  train_x4_asrf.yaml
  train_x2_asrf.yaml
```

## Integration With Current Code

### `models/__init__.py`

Extend:

- support new model name `AdaptiveSparseKernelSRNet`

### Current model coexistence

Keep existing models:
- `TunnelAdaptiveSRNet`
- `ProgressiveKernelSRNet`

Add new branch:
- `AdaptiveSparseKernelSRNet`

This lets benchmark experiments continue while ASRF is introduced incrementally.

## Recommended Class Responsibilities

### `AdaptiveSparseKernelSRNet`

Contains:
- shared LR backbone
- environment encoder
- scene analyzer
- stage 1 sparse parameter generator
- stage 2 sparse parameter generator
- optional sharpen / denoise modulation heads
- bicubic cooperation gate

Returns:
- final HR
- sparse offsets
- sparse weights
- expert maps
- bicubic gates
- sharpen / denoise gains

### `DifferentiableSparseReconstructionLayer`

Input:
- LR image
- sparse offsets
- sparse weights
- bicubic gate
- expert prior data

Output:
- reconstructed SR image
- optional debug tensors

Implementation note:
- use `grid_sample` for differentiable sparse sampling
- normalize offsets in LR coordinate space
- aggregate over `K` sampled values

## Suggested Hyperparameters

First aggressive but still reasonable version:

- stages: `2`
- stage scale: `2`
- support points per subpixel: `K=8`
- experts: `4`
- feature channels: `48`
- backbone blocks: `8`
- task heads:
  - sharpen: on
  - denoise: on
- environment encoder dim: `24`

More aggressive second version:

- `K=12`
- experts: `6`
- feature channels: `56`

## Parameter Control Strategy

To stay lightweight:

- share the same backbone across stages
- only make stage heads independent
- make expert anchors global learnable parameters
- predict residual offsets, not free offsets from scratch
- predict residual weights, not dense free support maps

## Cooperation With Bicubic

Bicubic remains useful in three places:

1. as a baseline reconstruction branch
2. as initialization for sparse anchor positions and weights
3. as a regularization target to avoid unstable sampling in flat regions

This keeps the method conceptually connected to classical interpolation while going beyond the `4x4` limit.

## Task-Modular Extension

This structure naturally supports your system goals:

- SR only:
  - use sparse SR field only
- SR + sharpen:
  - raise edge-oriented gain and expert preference
- SR + denoise:
  - suppress unstable offsets and favor smooth experts
- Auto mode:
  - scene analyzer predicts the task gains

## Visualization Targets

New visualization maps to export:

- sparse offset magnitude map
- expert assignment map
- bicubic cooperation gate map
- sharpen gain map
- denoise gain map
- stage 1 / stage 2 support field maps

These are very useful for thesis figures.

## Implementation Order

Recommended order:

1. add `DifferentiableSparseReconstructionLayer`
2. add single-stage `AdaptiveSparseKernelSRNet` with `K=8`
3. verify forward / backward and benchmark sanity
4. extend to progressive `x2+x2`
5. add task modulation heads
6. add ASRF-specific regularization losses

## Migration Plan From Current Project

Phase A:
- keep current benchmark line running
- add ASRF files in parallel

Phase B:
- train `x2 ASRF`
- compare against current `x2` kernel model

Phase C:
- train `x4 ASRF progressive`
- benchmark on Set14 / BSD100 / Urban100 / Manga109

Phase D:
- reattach tunnel-specific sharpen / denoise system features

## Thesis Positioning

Recommended phrasing:

- not direct end-to-end SR image regression
- adaptive sparse reconstruction parameter generation
- bicubic-inspired but not limited to fixed `4x4` support
- larger effective support with lightweight sparse adaptive sampling
- task-modular reconstruction for tunnel monitoring enhancement
