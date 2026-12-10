# M8: conservative math-prompt filter

M8 tests whether M7's public benchmark gains survive removal of high-similarity Hendrycks MATH training variants. It starts from the same published M3 SFT checkpoint and uses M7's 15-step math policy training and instruction/code replay schedule.

`src/prepare_filtered_math.py` compares frozen Hendrycks `train` prompts against the 500 public MATH-500 prompts **for exclusion only**. It removes seven training candidates at RapidFuzz ratio >=85 and replaces them with seven other Hendrycks `train` rows matched by category and difficulty. The benchmark prompts are not written to the training file or sent to a model. `results/m8_filtered_math_train.manifest.json` records input hashes, excluded IDs, replacement IDs, and the final SHA-256. The 800-row order is preserved, leaving 116 of M7's 120 policy prompts unchanged. Four selected prompts change.

`src/run_m8_filtered.py` verifies the frozen data hash before any Tinker call. Its training schedule and held-out math comparison match M7. M8 uses a separate checkpoint and work directory. The original M7 submission remains unchanged until M8 is fully evaluated on all three tasks and reviewed.

## Results (December 10, 2026)

The 15-step run completed from M3, and the frozen 100-question training-split math holdout scored 44/100, versus M3's 32/100 and M7's 41/100. The full public evaluation returned:

| Checkpoint | IFEval | MATH-500 | MBPP |
|---|---:|---:|---:|
| M7 | 79.15% | 73.6% | 77.04% |
| M8 | 80.17% | 73.8% | 76.26% |
| M8 minus M7 | +1.02 pp | +0.2 pp | -0.78 pp |

The M8 checkpoint is `tinker://b022cb8f-196c-5a34-bed4-11d72e8e8739:train:0/sampler_weights/M8_filtered_math_GRPO_replay-final`. Raw records are in `results/m8/`. The script's `decision: promote` checks improvement over **M3**, not M7; it is not a final-checkpoint selection. M7 remains the submitted checkpoint while M8 lowers MBPP.

**Compliance caveat:** M8's preparation script consulted public MATH-500 prompts to exclude similar training questions. It did not train on benchmark examples, but this is benchmark-informed data selection. The course wording requires a conservative interpretation. The team should not submit M8 without instructor clarification; M8 is retained here as a transparent research ablation.
