# 课程要求核对（代码与实验记录，不是提交报告）

依据用户提供的课程项目 ZIP 中 `PROJECT.md`、`README.md`，以及 M3/M7 冻结代码与评测 JSON 核对。结果仅说明现有证据，不替代教师最终审核。

| 要求 | 当前证据 | 状态 |
|---|---|---|
| `Qwen/Qwen3.5-9B-Base` 出发的一个 checkpoint | M3 配置的 base model 和 M7 的 M3 续训路径；M7 `submission.json` 只指向一个 checkpoint | 符合 |
| 三项完整公开评测、默认 renderer 与生成设置 | M3 和 M7 均为 541 / 500 / 257 样本；`role_colon`、temperature 0、top-p 1、`limit: null` | 符合记录 |
| 仅用训练分割；不以基准题作 SFT/RL/蒸馏提示 | M7 的 120 道 RL 题来自固定版本 `EleutherAI/hendrycks_math` 的 `train` 文件；M3 的 OpenMathInstruct-2 来源为 `train_1M`，其余池有来源清单和排除检查 | 有残余风险，见下文 |
| 发布且不过期 | 运行后 Tinker 元数据曾确认 `public: true`、`expires_at: null` | 已记录；提交前建议再次查询 |
| 可复现代码 ZIP | 包含 M3 SFT 与 M7 续训代码、冻结训练池、配置、依赖和运行说明；ZIP 完整性检查通过 | 符合记录 |
| 报告 PDF | 未生成。CPS 375 正文最多 4 页；AI 披露与 Tinker 反馈不计页数，正文必须团队手写 | **待团队完成** |

## 数据相似性风险

独立比较了 M7 冻结的 800 道 Hendrycks MATH `train` 候选题与本地 500 道 MATH-500 公开题：逐字标准化匹配为 0；RapidFuzz `ratio >= 85` 有 7 对，其中 **4 道进入了 M7 的 120 道 RL 提示**。这些 4 对的输入数值或条件不同，并非同一题的逐字副本；但有一道多项式题只差 `+z^2` 与 `-z^2`，相似度极高。另有 1 道训练分割留出的验证题与公开题高度相似，它没有进入训练。

课程禁止以 MATH-500 样本训练，也说明会检查数据重叠。保守做法是先从 Hendrycks 训练候选中剔除这些高相似变体，再从 M3 重新训练并重新完整评测，最终改用该新 checkpoint；或者就这些不同数值的训练分割变体向教师核实。**不要在未处理该风险前宣称已证明完全无污染。** M3 的 800 条 OpenMathInstruct-2 替换题曾按相同的 85 相似度阈值筛查，本次复核为 0 对。

## 评测与解释边界

`submission.json` 由 `eval_safe.py` 调用教师的 `evaluation.eval_all.run_core` 生成，使用相同的模型、renderer、生成设置和评分核心。该包装脚本固定了数据集版本，修正 IFEval JSONL 类型读取，并隔离 MBPP 代码执行环境。它**不是**直接执行 README 的 `python -m evaluation.eval_all` 命令。Gradescope 提交前，应在可用的 Tinker 环境用教师原始命令重跑并比较结果；如有差异，以教师流程为准。

M7 对 M3 的公开分数变化：IFEval +0.99、MATH-500 +3.8、MBPP +1.17 个百分点。数学题逐题比较为 42 道由错变对、23 道由对变错，净增 19/500；MBPP 为 5 道由错变对、2 道由对变错，净增 3/257。训练分割留出的 100 题是 32→41。数学奖励更新是合理的提升解释，指令/代码回放可能减轻遗忘；**没有消融实验，所以不能证明各组件的独立因果贡献**。公开测试的提升也不保证教师隐藏测试提升。
