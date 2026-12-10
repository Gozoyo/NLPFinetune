# CPS 375 多任务微调：M7 候选 checkpoint

本仓库保存 `Qwen/Qwen3.5-9B-Base` 的课程项目复现包和公开评测结果。课程原始要求与评测代码见 [教师仓库](https://github.com/yuan-pu/cps375-575-mini-project)。本仓库的文档是实验与代码记录，**不是课程报告**。

| 公开指标 | M3 SFT | M7 SFT + 数学策略训练 |
|---|---:|---:|
| IFEval | 78.16% | 79.15% |
| MATH-500 | 69.8% | 73.6% |
| MBPP | 75.88% | 77.04% |

M7 checkpoint：`tinker://14f44525-5bd5-5c9b-8e8c-9084393a759e:train:0/sampler_weights/M7_M3_GRPO_math_replay-final`。训练从 M3 的 LoRA checkpoint 继续，执行 15 步 GRPO 风格的数学奖励更新；每步回放 2 条指令和 2 条代码 SFT 数据。训练集留出的 100 道数学题上，M3 为 32/100，M7 为 41/100。公开评测为 541 / 500 / 257 道完整样本，`role_colon`、temperature 0、top-p 1。

## 文件

- `CS375_final_code.zip`：最终候选的完整训练代码、冻结数据、依赖说明与评测记录；按其中的 `REPRODUCE_M7.md` 复现。
- `submission.json`：M7 完整公开评测结果；`submission_M3.json`：对照结果。
- `M7_EXPERIMENT.md`：方法和运行记录；`AUDIT.md`：对课程要求的核对及待确认事项。
- `results/`：M7 的训练摘要与逐步指标。

**最终 Gradescope 提交前请先读 `AUDIT.md`。** 尤其需要决定如何处理训练集与 MATH-500 的高相似变体，并用教师原始评测命令再核对一次分数。PDF 报告须由团队自行撰写并披露 AI 使用。
