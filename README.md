# CPS 375 multitask fine-tuning

This repository contains reproduction materials and public evaluation results for a `Qwen/Qwen3.5-9B-Base` course project. The [instructor's repository](https://github.com/yuan-pu/cps375-575-mini-project) defines the requirements. These technical notes are **not** the team-written course report.

| Public benchmark | M3 SFT | M7 submitted | M8 ablation | M9 ablation |
|---|---:|---:|---:|---:|
| IFEval | 78.16% | 79.15% | 80.17% | 77.81% |
| MATH-500 | 69.8% | 73.6% | 73.8% | 75.0% |
| MBPP | 75.88% | 77.04% | 76.26% | 75.88% |

M7 continues the M3 LoRA checkpoint for 15 GRPO-style math reward steps, with two instruction and two code SFT examples replayed after each step. A 100-question holdout from the math training split improved from 32 to 41 correct. Full public evaluation used 541 / 500 / 257 samples, `role_colon`, temperature 0, and top-p 1.

The M7 checkpoint is `tinker://14f44525-5bd5-5c9b-8e8c-9084393a759e:train:0/sampler_weights/M7_M3_GRPO_math_replay-final`.

## Files

- `CS375_final_code.zip`: frozen training code, data, dependencies, and evaluation records; see its `REPRODUCE_M7.md`.
- `submission.json`: complete M7 public evaluation; `submission_M3.json`: baseline comparison.
- `M7_EXPERIMENT.md`: method and run record; `AUDIT.md`: requirement audit and open risks.
- `ABLATION.md`: measured RL-only versus RL-with-replay comparison.
- `M8_FILTERED_EXPERIMENT.md`: benchmark-similarity filter ablation and compliance caveat. M8 is not the submitted checkpoint.
- `M9_REPLAY_EXPERIMENT.md`: two-step multi-task replay ablation from M8. M9 is not the submitted checkpoint.
- `src/`: browsable central scripts, including the RL-only ablation.
- `results/`: training and screening records.
- `results/m7_official_attempt/`: incomplete direct evaluator output and log, retained as a diagnostic. Use the root `submission.json` for the complete three-task result.

**Read `AUDIT.md` before submitting to Gradescope.** The team must write its own PDF report and disclose AI use.
