# M9: short multi-task replay pilot

M9 tests whether two low-learning-rate SFT steps from M8 can recover its MBPP regression while retaining its math and instruction scores. Each step uses eight code, two instruction, and two math rows from the frozen M3 **training** pools. The script records selected IDs, screens on the 100-question math training-split holdout, and evaluates all three public benchmarks only if at least 41/100 holdout questions are correct. It never uses a public benchmark example for training.

This experiment is exploratory. Because it starts from M8, it inherits M8's benchmark-informed data-selection caveat. It cannot replace M7 as the submitted checkpoint without resolving that issue and beating M7 on all three scores.

Results: pending.
