"""Small multi-task SFT repair pilot from the frozen M8 checkpoint.

Use only the frozen M3 training pools. Evaluate on the M3 train-split math
holdout first, then run the three public benchmarks if the holdout passes.
"""

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

M8 = "tinker://b022cb8f-196c-5a34-bed4-11d72e8e8739:train:0/sampler_weights/M8_filtered_math_GRPO_replay-final"
MATH_HOLD_SHA = "6c1713dc8ecf311bbffe10629c0ea70dcd237b1c6cb794cde02ac0fc297a04d1"
ROOT = Path(__file__).resolve().parent
WORK = ROOT / "m9work"
NAME = "M9_M8_multitask_replay"


def run(*args):
    env = dict(os.environ, PYTHONPATH=str(Path.cwd()) + os.pathsep + str(ROOT)
               + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=Path.cwd(),
                   env=env, check=True)


def main():
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is required")
    if not (Path.cwd() / "evaluation/eval_all.py").is_file():
        raise RuntimeError("Run from the instructor repository root")
    if hashlib.sha256((ROOT / "math_train_only_m4_holdout.jsonl").read_bytes()).hexdigest() != MATH_HOLD_SHA:
        raise ValueError("Math train-split holdout hash mismatch")
    if WORK.exists():
        raise FileExistsError("M9 run directory exists; refuse duplicate charges")
    WORK.mkdir()

    import tinker
    import sft_ab as sft
    pools = sft.load_pools(ROOT / "m3work")
    selected = {}
    for task, count, seed in (("code", 16, 375901),
                              ("instruction", 4, 375902),
                              ("math", 4, 375903)):
        candidates = list(pools[task])
        random.Random(seed).shuffle(candidates)
        selected[task] = candidates[:count]
        if len(selected[task]) != count or any(row["task"] != task for row in selected[task]):
            raise ValueError("Insufficient or mislabeled frozen pool")
    manifest = {"start_checkpoint": M8, "source": "frozen M3 training pools",
                "steps": 2, "learning_rate": 5e-6,
                "rows_per_step": {"code": 8, "instruction": 2, "math": 2},
                "selected_ids": {k: [r["id"] for r in v] for k, v in selected.items()}}
    sft.dump(WORK / "manifest.json", manifest)
    trainer = tinker.ServiceClient(display_name=NAME).create_training_client_from_state(M8).result()
    with (WORK / "metrics.jsonl").open("w", encoding="utf8") as handle:
        for step in range(2):
            batch = (selected["code"][step * 8:(step + 1) * 8]
                     + selected["instruction"][step * 2:(step + 1) * 2]
                     + selected["math"][step * 2:(step + 1) * 2])
            datums = [sft.to_datum(row["messages"])[0] for row in batch]
            fb = trainer.forward_backward(datums, loss_fn="cross_entropy")
            op = trainer.optim_step(tinker.AdamParams(learning_rate=5e-6,
                beta1=0.9, beta2=0.95, eps=1e-8))
            fb.result(); op.result()
            record = {"step": step + 1, "ids": [r["id"] for r in batch]}
            handle.write(json.dumps(record) + "\n"); handle.flush()
            print("M9_STEP", step + 1, flush=True)
    cp = trainer.save_weights_for_sampler(name=NAME + "-final", ttl_seconds=None).result().path
    print("M9_CHECKPOINT", cp, flush=True)
    run(ROOT / "eval_math_holdout.py", "--holdout", ROOT / "math_train_only_m4_holdout.jsonl",
        "--checkpoint", cp, "--output", WORK / "holdout.json",
        "--log-dir", WORK / "logs_holdout")
    holdout = sft.load(WORK / "holdout.json")
    if holdout["holdout_sha256"] != MATH_HOLD_SHA or holdout["total"] != 100:
        raise ValueError("Incomplete holdout evaluation")
    if holdout["correct"] < 41:
        result = {"checkpoint_path": cp, "holdout_correct": holdout["correct"],
                  "decision": "reject_on_train_holdout"}
        sft.dump(WORK / "summary.json", result)
        print("M9_SUMMARY", json.dumps(result), flush=True)
        return
    run(ROOT / "eval_safe.py", "--checkpoint-path", cp,
        "--output", WORK / "eval_full.json", "--log-dir", WORK / "logs_full")
    full = sft.load(WORK / "eval_full.json")
    scores = {"ifeval": full["ifeval"]["metrics"]["google/IFEval/final_acc"],
              "math500": full["math500"]["metrics"]["math500/accuracy"],
              "mbpp": full["mbpp"]["metrics"]["mbpp/accuracy"]}
    result = {"checkpoint_path": cp, "holdout_correct": holdout["correct"],
              "scores": scores, "beats_m7_all_three":
              scores["ifeval"] >= 0.7914854807466412 and
              scores["math500"] >= 0.736 and
              scores["mbpp"] >= 0.7704280155642024}
    sft.dump(WORK / "summary.json", result)
    print("M9_SUMMARY", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
