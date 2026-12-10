# M9: short multi-task replay pilot

M9 tests whether two low-learning-rate SFT steps from M8 can recover its MBPP regression while retaining its math and instruction scores. Each step uses eight code, two instruction, and two math rows from the frozen M3 **training** pools. The script records selected IDs, screens on the 100-question math training-split holdout, and evaluates all three public benchmarks only if at least 41/100 holdout questions are correct. It never uses a public benchmark example for training.

This experiment is exploratory. Because it starts from M8, it inherits M8's benchmark-informed data-selection caveat. It cannot replace M7 as the submitted checkpoint without resolving that issue and beating M7 on all three scores.

## Results (December 10, 2026)

The two SFT updates completed. The math training-split holdout scored 43/100, so full public evaluation ran. Raw records are in `results/m9/`.

| Checkpoint | IFEval | MATH-500 | MBPP |
|---|---:|---:|---:|
| M7 submitted | 79.15% | 73.6% | 77.04% |
| M8 filtered ablation | 80.17% | 73.8% | 76.26% |
| M9 replay pilot | 77.81% | 75.0% | 75.88% |

M9 improved MATH-500 by 1.2 percentage points over M8, but lost 2.36 points on IFEval and 0.39 points on MBPP. It is rejected as a final checkpoint. The M9 checkpoint path is `tinker://5a402fa8-fa2c-5a8d-83aa-ded4e39f1a77:train:0/sampler_weights/M9_M8_multitask_replay-final`. A single short run cannot establish whether replay caused these changes on the wider task distributions.
