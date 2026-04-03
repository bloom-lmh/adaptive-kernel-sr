# AGENTS

This workspace uses a local `code relay` layout to keep long-running SR research work resumable.

## Boot Sequence

Read files in this order before making changes:

1. [orchestrator/ALWAYS/BOOT.md](/E:/learn_pgraduate/bicubic/orchestrator/ALWAYS/BOOT.md)
2. [orchestrator/ALWAYS/CORE.md](/E:/learn_pgraduate/bicubic/orchestrator/ALWAYS/CORE.md)
3. [orchestrator/ALWAYS/DEV-FLOW.md](/E:/learn_pgraduate/bicubic/orchestrator/ALWAYS/DEV-FLOW.md)
4. [orchestrator/ALWAYS/RESOURCE-MAP.yml](/E:/learn_pgraduate/bicubic/orchestrator/ALWAYS/RESOURCE-MAP.yml)
5. Active program:
   - [orchestrator/PROGRAMS/P-2026-001/PROGRAM.md](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/PROGRAM.md)
   - [orchestrator/PROGRAMS/P-2026-001/STATUS.yml](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/STATUS.yml)
   - [orchestrator/PROGRAMS/P-2026-001/SCOPE.yml](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/SCOPE.yml)
   - [orchestrator/PROGRAMS/P-2026-001/workspace/CHECKPOINT.md](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/workspace/CHECKPOINT.md)
   - [orchestrator/PROGRAMS/P-2026-001/workspace/HANDOFF.md](/E:/learn_pgraduate/bicubic/orchestrator/PROGRAMS/P-2026-001/workspace/HANDOFF.md)

## Operating Rules

- Treat the single-stage ASRF `benchmark_polish` checkpoint as the current trusted best unless a new run clearly beats it.
- Keep the final benchmark line fair. Do not mix `Urban100` or `Manga109` into the final training set used for benchmark claims.
- Preserve the non-end-to-end route: generate intermediate reconstruction parameters first, then reconstruct HR.
- Keep models lightweight by default. New mainline variants should stay near the current `<1M` parameter regime unless explicitly approved.
- Update `STATUS.yml`, `CHECKPOINT.md`, and `HANDOFF.md` whenever a meaningful experiment, code branch, or conclusion changes the next step.
