# Reproduce the final M7 checkpoint

Final model: `Qwen/Qwen3.5-9B-Base` with a LoRA adapter trained by M3 SFT,
then 15 GRPO-style math policy steps with instruction/code SFT replay.

Published, non-expiring checkpoint:
`tinker://14f44525-5bd5-5c9b-8e8c-9084393a759e:train:0/sampler_weights/M7_M3_GRPO_math_replay-final`

## Files in this ZIP

- The root files, including `REPRODUCE_CHECKPOINT.md`, reproduce the M3 SFT
  starting checkpoint.
- `m7/run_m7_policy_rl.py` is the M7 policy-gradient training and screening
  program.
- `m7/math_train_only_m4_train.jsonl` and
  `m7/math_train_only_m4_holdout.jsonl` are frozen, disjoint Hendrycks MATH
  **training-split** subsets. Their SHA-256 values are checked in the script.
- `m7/m3work/` holds the screened M3 instruction/code replay pools and their
  preparation metadata.
- `m7_colab_bootstrap.py` installs the course dependencies and Tinker 0.42.0,
  checks the M7 bundle hash, runs training, and creates a result archive.
- `m7/results/` contains the M7 manifest, 15-step metrics, holdout result,
  full public evaluation, and screening decision.
- `submission_M7.json` is the complete three-task evaluation used for the
  final submission.

## Run

1. Reproduce M3 with the root `REPRODUCE_CHECKPOINT.md`, or start from its
   already-published checkpoint referenced in `m7/run_m7_policy_rl.py`.
2. Follow the course README to install its requirements in Python 3.11.
   Upgrade the Tinker SDK to `tinker==0.42.0` for weights-only training from
   a sampler checkpoint. Set `TINKER_API_KEY` in the environment.
3. From the course repository root, run
   `python /path/to/unzipped/code/m7/run_m7_policy_rl.py`.
4. The script checks training source and hashes, saves a non-expiring candidate,
   evaluates 100 training-split holdout problems, then runs the full course
   evaluation only when the holdout improves over M3. It keeps the M3 result
   intact if any public task regresses.
5. After a successful run, publish the saved sampler checkpoint with
   `tinker checkpoint publish <checkpoint_path>` and remove any expiration with
   `tinker checkpoint set-ttl <checkpoint_path> --remove`.

The final checkpoint was published and checked via Tinker metadata:
`public: true`, `expires_at: null`, base model `Qwen/Qwen3.5-9B-Base`.

Training never uses IFEval, MATH-500, or MBPP examples as SFT, RL, or
distillation prompts. The public benchmarks are used only in evaluation.
