# M7 replay ablation

## Question

Does the instruction/code SFT replay after each math policy update help preserve IFEval and MBPP performance?

## Controlled comparison

Both runs start from the published M3 SFT LoRA checkpoint and use the same frozen Hendrycks MATH `train` file, deterministic math-prompt selection, 15 steps, eight prompts per step, four sampled completions per prompt, 1,536-token generation cap, learning rate `2e-5`, group-centered binary answer reward, and Tinker's `importance_sampling` loss. M7 adds two instruction and two code SFT replay examples after each policy step at half the learning rate. The RL-only ablation removes those 15 replay updates (60 examples total). See `src/run_rl_only_ablation.py` and `src/run_m7_policy_rl.py`.

The sampling process is stochastic and this is a single run per condition. Even with the same selected prompts, sampled trajectories and optimizer states can differ. The comparison tests the effect of removing replay in this implementation, without proving a population-average causal effect.

## Data rule

Both conditions use the same 120 selected math training prompts. As described in `AUDIT.md`, four prompts are high-similarity numerical variants of public MATH-500 problems. There are no normalized exact matches. The ablation does not resolve that similarity concern; a conservative filtered-data retraining is a separate experiment.

## Results

The RL-only run completed all 15 policy steps. Every recorded `replay_ids` list is empty. Its frozen manifest matches M7 on selected math IDs, source hashes, model start point, and policy hyperparameters. Both checkpoints were evaluated on all 541 IFEval, 500 MATH-500, and 257 MBPP examples with `role_colon`, temperature 0, top-p 1, and no limit.

| Condition | IFEval | MATH-500 | MBPP | Math training-split holdout |
|---|---:|---:|---:|---:|
| M3 SFT starting point | 78.16% | 69.8% | 75.88% | 32/100 |
| RL only, no replay | 78.42% | 71.2% | 76.26% | 44/100 |
| M7, RL plus replay | **79.15%** | **73.6%** | **77.04%** | 41/100 |

Compared with RL only, M7 gained 0.73 percentage points on IFEval, 2.4 on MATH-500, and 0.78 on MBPP. The holdout moved in the opposite direction (44 to 41 correct), so the evidence does not support a simple claim that replay improves every math measure. This is one stochastic run per condition, and the public test was used for model comparison; further seeds or a filtered-data rerun would strengthen the conclusion.

The RL-only checkpoint is `tinker://de044140-b568-5367-b32f-c65df5b6dd70:train:0/sampler_weights/M7_ABLATION_RL_ONLY-final`. Tinker metadata confirmed it is public, non-expiring, and based on `Qwen/Qwen3.5-9B-Base`. Raw logs, manifests, holdout results, and full evaluation JSON are under `results/rl_only/`. M7 remains the higher-scoring public benchmark checkpoint and the current `submission.json` target.
