# P-2026-001

## Name

ASRF x4 benchmark mainline improvement

## Goal

Push the fair `x4` single-stage ASRF benchmark line beyond the trusted best checkpoint while preserving:

- non-end-to-end reconstruction
- explicit intermediate parameter generation
- lightweight deployment profile
- future compatibility with sharpening / denoising workflows

## Acceptance Criteria

- Beat or clearly match the trusted best `29.2726 / 0.8104` on the same fair validation line.
- Keep the final benchmark-safe training line free of `Urban100` / `Manga109` leakage.
- Preserve the single-stage ASRF mainline as the trusted baseline unless a new branch clearly wins.
- Leave reproducible logs, checkpoint provenance, and handoff notes.

## Current Strategy

- Trusted baseline: single-stage ASRF `benchmark_polish`
- Avoid unstable `progressive` mainline work for now
- Focus on benchmark-safe structural improvements that target structured high-frequency recovery
