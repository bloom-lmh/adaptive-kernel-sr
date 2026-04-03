# New Session Template

Copy the block below into a new Codex session to resume this project quickly:

```text
继续 E:\learn_pgraduate\bicubic 这个项目，直接接着做，不要从头分析。

先按 code relay 启动顺序恢复上下文：
1. E:\learn_pgraduate\bicubic\AGENTS.md
2. E:\learn_pgraduate\bicubic\orchestrator\ALWAYS\BOOT.md
3. E:\learn_pgraduate\bicubic\orchestrator\ALWAYS\RESOURCE-MAP.yml
4. E:\learn_pgraduate\bicubic\orchestrator\PROGRAMS\P-2026-001\STATUS.yml
5. E:\learn_pgraduate\bicubic\orchestrator\PROGRAMS\P-2026-001\workspace\CHECKPOINT.md
6. E:\learn_pgraduate\bicubic\orchestrator\PROGRAMS\P-2026-001\workspace\HANDOFF.md

当前项目要点：
- 当前可信最强 checkpoint：E:\learn_pgraduate\bicubic\outputs\_sync\server_snapshot_20260328\best_asrf_x4_benchmark_polish\checkpoints\best.pth
- 当前可信最强指标：PSNR 29.2726 / SSIM 0.8104
- 当前主线：fair 单阶段 ASRF x4 benchmark
- progressive ASRF 目前只是研究支线，不是主线
- 要保持非端到端：先生成中间重建参数，再重建 HR
- 要保持轻量，并且避免 Urban100 / Manga109 泄漏到最终 benchmark 训练线

当前 active program：
- E:\learn_pgraduate\bicubic\orchestrator\PROGRAMS\P-2026-001\PROGRAM.md

要求：
- 先恢复上下文，再继续推进
- 每次稳定迭代后更新 STATUS / CHECKPOINT / HANDOFF
- 如果有代码改动，优先保持 mainline benchmark 的公平性
```

Short version:

```text
继续 E:\learn_pgraduate\bicubic，先读 AGENTS.md 和 orchestrator/PROGRAMS/P-2026-001/workspace/HANDOFF.md，然后接着推进 fair 单阶段 ASRF x4 benchmark 主线。当前 best 是 29.2726 / 0.8104。
```
