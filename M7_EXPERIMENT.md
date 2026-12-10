# M7: train-only math policy optimization from M3

## Motivation

M3 is the best verified single-checkpoint result: IFEval 0.7815563, MATH-500
0.698, MBPP 0.7587549. M6 (question-derived formula/table math views) improved
the 100-question *training-split* math holdout from 32 to 40 correct, but its
full public evaluation was 0.7727884 / 0.694 / 0.7782101. We rejected M6
because math and instruction accuracy fell. The M6 numbers were read from the
completed Colab `M6_SCREENING` output on 2026-12-09.

## Method

`run_m7_policy_rl.py` starts from the published M3 LoRA sampler checkpoint
using Tinker's weights-only training-client API. It runs a small GRPO-style
policy-gradient pilot (15 steps, 8 math questions per step, 4 samples per
question, 1536 generated tokens max, Adam learning rate 2e-5). The reward is
1 only when the final `ANSWER:` line matches the gold mathematical answer;
group-centered advantages are passed to `importance_sampling`. After each
policy step, 2 instruction and 2 code supervised examples are replayed to
reduce forgetting. The replay loss runs at half the RL learning rate.

All RL prompts come from a frozen subset of `EleutherAI/hendrycks_math` **train**
(Level 3/4, without Asymptote diagrams). The 100 held-out math questions also
come from that source's train split, have disjoint IDs and normalized question
text, and are never used for training. Frozen file hashes and sources are
checked before any Tinker training call. The prior M3 instruction and code
pools were benchmark-screened during preparation. No IFEval, MATH-500 or MBPP
example is used for training or reward generation.

## Screening and promotion

Evaluate the train-only math holdout first. If M7 scores no more than M3's
32/100, reject without public benchmark evaluation. Otherwise run the full
course evaluator (541 IFEval, 500 MATH-500, 257 MBPP). Promote only if MATH-500
is strictly higher than M3 and IFEval and MBPP are each at least M3's result.
The existing M3 submission remains intact until that rule is met.

## Reproduction

Upload `m7_m3_grpo_bundle.zip` to Colab session storage, make the existing
`TINKER_API_KEY` secret available to the notebook, and run the contents of
`m7_colab_bootstrap.py` in a Colab cell. This clones the course repository at
commit `4520259743ff47f03958ac0e9d9c4503d29d30b8`, installs its pinned
requirements and Tinker SDK 0.42.0 (needed for weights-only resume from a
sampler checkpoint), verifies the bundle SHA-256, trains and evaluates, and
creates `/content/m7_results.zip`.

M7 notebook: https://colab.research.google.com/drive/1U90R4UgCrPaPxClc9tgf7uimOEt4xOQC

## Result

M7 completed all 15 policy steps on 2026-12-09 (America/New_York). The
training-split math holdout improved from M3's 32/100 to 41/100. The full
public evaluator returned IFEval 0.7914854807 (541 samples), MATH-500 0.736
(500), and MBPP 0.7704280156 (257), so the promotion rule passed for all
three tasks. The results are archived under `m7_results/`. The M7 sampler
checkpoint was published; Tinker reported `public: true`, `expires_at: null`,
and base model `Qwen/Qwen3.5-9B-Base`. The active `submission.json` was updated
to the full M7 evaluation, while `submission_M3_backup.json` preserves M3.
