# M8: conservative math-prompt filter

M8 tests whether M7's public benchmark gains survive removal of high-similarity Hendrycks MATH training variants. It starts from the same published M3 SFT checkpoint and uses M7's 15-step math policy training and instruction/code replay schedule.

`src/prepare_filtered_math.py` compares frozen Hendrycks `train` prompts against the 500 public MATH-500 prompts **for exclusion only**. It removes seven training candidates at RapidFuzz ratio >=85 and replaces them with seven other Hendrycks `train` rows matched by category and difficulty. The benchmark prompts are not written to the training file or sent to a model. `results/m8_filtered_math_train.manifest.json` records input hashes, excluded IDs, replacement IDs, and the final SHA-256. The 800-row order is preserved, leaving 116 of M7's 120 policy prompts unchanged. Four selected prompts change.

`src/run_m8_filtered.py` verifies the frozen data hash before any Tinker call. Its training schedule and held-out math comparison match M7. M8 uses a separate checkpoint and work directory. The original M7 submission remains unchanged until M8 is fully evaluated on all three tasks and reviewed.

Results: pending.
