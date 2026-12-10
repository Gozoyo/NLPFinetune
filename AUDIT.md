# Course requirement audit

This technical record checks the supplied course `PROJECT.md` and `README.md` against frozen M3/M7 code and evaluation JSON. It is not a course report or a substitute for instructor review.

| Requirement | Evidence | Status |
|---|---|---|
| One checkpoint derived from `Qwen/Qwen3.5-9B-Base` | M3 configuration, M7 continuation path, and M7 `submission.json` | Recorded as met |
| Full three-task evaluation with the required renderer | Both evaluations contain 541 / 500 / 257 samples, `role_colon`, temperature 0, top-p 1, and no limit | Recorded as met |
| Training-split-only data and no benchmark examples in training | M7 math prompts come from a pinned Hendrycks MATH `train` file; M3 sources and exclusion checks are documented in the code archive | Residual similarity risk below |
| Published, non-expiring checkpoint | Tinker metadata previously showed `public: true` and `expires_at: null` | Recheck before final submission |
| Reproducible code archive | Frozen pools, M3 SFT and M7 continuation code, configuration, and dependencies; ZIP integrity verified | Recorded as met |
| PDF report | Not created. CPS 375 allows four main-content pages; the team must write the report itself | Outstanding |

## Similarity risk

An independent comparison of the 800 frozen Hendrycks `train` candidates against the 500 public MATH-500 prompts found **zero normalized exact matches** and seven pairs with RapidFuzz ratio at least 85. Four of those candidates entered M7's 120 RL prompts. Their numerical inputs or conditions differ from the benchmark problems, but one polynomial pair differs only by the sign of its quadratic term. One training-split holdout question also has a high-similarity public counterpart; it was never trained on. M3's 800 OpenMathInstruct-2 replacement examples had zero pairs above the same threshold in this check.

The course prohibits training on MATH-500 examples and checks overlap. A conservative next experiment would exclude the similar Hendrycks variants, retrain from M3, and evaluate the new checkpoint; alternatively, ask the instructor whether different numerical instances from the official training split are acceptable. **Do not claim that all possible contamination has been ruled out.**

The M8 ablation implemented that exclusion and scored 80.17% / 73.8% / 76.26%. It selected replacements after comparing training prompts with public MATH-500 prompts. Even though no benchmark example was placed in training, this is benchmark-informed data selection and may conflict with the announcement's stricter “never use ... examples in any way” wording. **Do not submit M8 without instructor clarification.** M8 also lowers MBPP versus M7. Its raw results and method are retained for transparency, not promoted in `submission.json`.

M9 continued M8 for two small SFT replay steps using only the frozen M3 training pools. It scored 77.81% / 75.0% / 75.88%; the math gain came with lower instruction and code scores. M9 inherits M8's data-selection caveat and is also excluded from `submission.json`.

## Evaluation and interpretation limits

`submission.json` came from `eval_safe.py`, which calls the instructor's `evaluation.eval_all.run_core` with matching model, renderer, generation settings, and scoring core. The wrapper pins dataset revisions, preserves IFEval JSONL types, and isolates MBPP code execution. It is **not** a direct run of the README's `python -m evaluation.eval_all` command.

On December 10, the team ran the README's full command against the same M7 checkpoint, without `--limit`, on instructor repository HEAD `4520259743ff47f03958ac0e9d9c4503d29d30b8`. Its process returned exit code **0**, but the output was **incomplete**: `ifeval/error` was `"'str' object has no attribute 'items'"`, so it did not produce an IFEval score. Its MATH-500 accuracy was **0.736** and MBPP accuracy **0.7704280155642024**, matching `eval_safe.py`. The direct output is **not** a valid final `submission.json`. Keep the wrapper-produced complete file, disclose the compatibility issue, and verify with staff before Gradescope submission if possible. A zero process exit code alone is insufficient to establish a complete run.

The incomplete direct output and console log are preserved under `results/m7_official_attempt/` solely as diagnostics. Do not submit that JSON in place of the root `submission.json`.

M7 improved over M3 by 0.99 percentage points on IFEval, 3.8 on MATH-500, and 1.17 on MBPP. On MATH-500, 42 problems changed from wrong to correct and 23 from correct to wrong, for a net gain of 19/500. On MBPP, five improved and two regressed, for a net gain of 3/257. The math training-split holdout improved from 32/100 to 41/100. The completed RL-only ablation is documented in `ABLATION.md`: M7 is higher on all three public metrics, while RL only is higher on the train-split math holdout. One stochastic run per condition cannot establish a population-average causal effect. Public benchmark gains do not guarantee gains on held-out instructor tests.
