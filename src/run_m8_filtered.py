"""Small GRPO policy-gradient pilot starting from the published M3 LoRA.

Use only the frozen Hendrycks MATH train subset. Interleave instruction/code
SFT replay to reduce forgetting, then evaluate all three course benchmarks.
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
M3 = "tinker://46de8a3f-f928-5876-9ce6-3a6cf82603e3:train:0/sampler_weights/M3_openmath2_quality-final"
TRAIN_SHA = "9629b98237163a09c082ae17e1d9886a0a8d705c659ec361ab0a311d518b708d"
HOLD_SHA = "6c1713dc8ecf311bbffe10629c0ea70dcd237b1c6cb794cde02ac0fc297a04d1"
NAME = "M8_filtered_math_GRPO_replay"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def answer_from_solution(text):
    if "ANSWER:" not in text:
        raise ValueError("missing ANSWER marker in train solution")
    answer = text.rsplit("ANSWER:", 1)[1].strip().splitlines()[0].strip()
    if not answer:
        raise ValueError("empty train answer")
    return answer


def extract_answer(text):
    matches = re.findall(r"(?im)^\s*ANSWER:\s*(.+?)\s*$", text)
    return matches[-1].strip() if matches else ""


def math_reward(text, target):
    from math_verify import parse, verify
    answer = extract_answer(text)
    if not answer:
        return 0.0
    try:
        if verify(parse(f"${target}$"), parse(f"${answer}$")):
            return 1.0
    except Exception:
        pass
    return float(" ".join(answer.casefold().split()) == " ".join(target.casefold().split()))


def invoke(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=Path.cwd(),
                   env=env, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()
    if not os.environ.get("TINKER_API_KEY"):
        ap.error("TINKER_API_KEY required")
    if not (Path.cwd() / "evaluation/eval_all.py").is_file():
        ap.error("run from course repository root")
    if not (1 <= args.steps <= 20 and 1 <= args.batch <= 8 and 2 <= args.group <= 4
            and 256 <= args.max_tokens <= 1536 and 0 < args.lr <= 4e-5):
        ap.error("pilot limits exceeded")

    import torch
    import tinker
    import sft_ab as sft
    from tinker import TensorData
    from tinker_cookbook.renderers import get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    train_path = ROOT / "m8_filtered_math_train.jsonl"
    hold_path = ROOT / "math_train_only_m4_holdout.jsonl"
    if digest(train_path) != TRAIN_SHA or digest(hold_path) != HOLD_SHA:
        raise ValueError("frozen train/holdout checksum mismatch")
    train, hold = rows(train_path), rows(hold_path)
    if len(train) != 800 or len(hold) != 100:
        raise ValueError("unexpected split sizes")
    if {r["id"] for r in train} & {r["id"] for r in hold}:
        raise ValueError("holdout ID leakage")
    held_questions = {sft.norm(r["messages"][0]["content"]) for r in hold}
    if any(sft.norm(r["messages"][0]["content"]) in held_questions for r in train):
        raise ValueError("holdout question leakage")
    if any(r["source"] != "EleutherAI/hendrycks_math" or r["split"] != "train"
           for r in train + hold):
        raise ValueError("non-train source")
    # Images, diagrams, and very hard questions give unreliable text-only reward.
    candidates = [r for r in train if r["level"] in ("Level 3", "Level 4")
                  and "[asy]" not in r["messages"][0]["content"]]
    random.Random(3757007).shuffle(candidates)
    selected = candidates[:args.steps * args.batch]
    if len(selected) != args.steps * args.batch:
        raise ValueError("not enough eligible training rows")
    targets = [answer_from_solution(r["messages"][-1]["content"]) for r in selected]
    if len(set(r["id"] for r in selected)) != len(selected):
        raise ValueError("duplicate RL prompts")

    work = ROOT / "m8work"
    work.mkdir(exist_ok=True)
    state_path = work / "run.json"
    if state_path.exists():
        raise FileExistsError("M8 already has a run; do not repeat charges")
    manifest = {"source": "EleutherAI/hendrycks_math", "revision":
                "21a5633873b6a120296cce3e2df9d5550074f4a3", "split": "train",
                "train_sha256": TRAIN_SHA, "holdout_sha256": HOLD_SHA,
                "selected_ids": [r["id"] for r in selected], "steps": args.steps,
                "batch": args.batch, "group": args.group, "max_tokens": args.max_tokens,
                "learning_rate": args.lr, "start_checkpoint": M3}
    service = tinker.ServiceClient(display_name=NAME)
    trainer = service.create_training_client_from_state(M3).result()
    sft.dump(work / "manifest.json", manifest)
    state = {"status": "running", "completed_steps": 0, "start_checkpoint": M3}
    sft.dump(state_path, state)
    renderer = get_renderer("role_colon", get_tokenizer(sft.MODEL))
    params = tinker.SamplingParams(max_tokens=args.max_tokens,
                                   temperature=0.8, stop=renderer.get_stop_sequences())
    opt = tinker.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8)
    pools = sft.load_pools(ROOT / "m3work")
    replay = {task: list(pools[task]) for task in ("instruction", "code")}
    for task, seed in (("instruction", 3757008), ("code", 3757009)):
        random.Random(seed).shuffle(replay[task])
        if len(replay[task]) < 2 * args.steps:
            raise ValueError(f"not enough {task} replay rows")
    with (work / "metrics.jsonl").open("w", encoding="utf8") as log:
        for step in range(args.steps):
            batch = selected[step * args.batch:(step + 1) * args.batch]
            gold = targets[step * args.batch:(step + 1) * args.batch]
            sampler = trainer.save_weights_and_get_sampling_client().result()
            prompts = [renderer.build_generation_prompt([{"role": "user", "content":
                       r["messages"][0]["content"] +
                       "\n\nSolve the problem. End with a final line in the form ANSWER: <answer>."}])
                       for r in batch]
            futures = [sampler.sample(prompt=p, num_samples=args.group,
                                      sampling_params=params) for p in prompts]
            data, reward_means, active = [], [], 0
            for future, prompt, target in zip(futures, prompts, gold):
                sequences = future.result().sequences
                rewards = [math_reward(get_text_content(renderer.parse_response(s.tokens)[0]),
                                       target) for s in sequences]
                mean = sum(rewards) / len(rewards)
                reward_means.append(mean)
                if min(rewards) == max(rewards):
                    continue
                active += 1
                prefix = prompt.length - 1
                for seq, reward in zip(sequences, rewards):
                    if not seq.tokens or seq.logprobs is None:
                        raise RuntimeError("missing sampled tokens/logprobs")
                    inp = prompt.append(tinker.EncodedTextChunk(tokens=seq.tokens[:-1]))
                    targets_rl = [0] * prefix + seq.tokens
                    logprobs = [0.0] * prefix + seq.logprobs
                    advantages = [0.0] * prefix + [reward - mean] * len(seq.tokens)
                    if not len(targets_rl) == len(logprobs) == len(advantages) == inp.length:
                        raise RuntimeError("RL datum tensor length mismatch")
                    data.append(tinker.Datum(model_input=inp, loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(targets_rl)),
                        "logprobs": TensorData.from_torch(torch.tensor(logprobs)),
                        "advantages": TensorData.from_torch(torch.tensor(advantages)),
                    }))
            if data:
                fb = trainer.forward_backward(data, loss_fn="importance_sampling")
                update = trainer.optim_step(opt)
                fb.result(); update.result()
            # A small frozen multi-task replay batch protects instruction/code.
            rs = (replay["instruction"][step * 2:(step + 1) * 2] +
                  replay["code"][step * 2:(step + 1) * 2])
            replay_data = [sft.to_datum(r["messages"])[0] for r in rs]
            fb = trainer.forward_backward(replay_data, loss_fn="cross_entropy")
            update = trainer.optim_step(tinker.AdamParams(
                learning_rate=args.lr / 2, beta1=0.9, beta2=0.95, eps=1e-8))
            fb.result(); update.result()
            record = {"step": step + 1, "reward": sum(reward_means) / len(reward_means),
                      "active_groups": active, "rl_datums": len(data),
                      "replay_ids": [r["id"] for r in rs]}
            log.write(json.dumps(record) + "\n"); log.flush()
            state["completed_steps"] = step + 1
            sft.dump(state_path, state)
            print("M8_STEP", json.dumps(record), flush=True)
    cp = trainer.save_weights_for_sampler(name=NAME + "-final", ttl_seconds=None).result().path
    state.update(status="completed", checkpoint_path=cp)
    sft.dump(state_path, state)
    print("M8_FINAL_CHECKPOINT", cp, flush=True)
    invoke(ROOT / "eval_math_holdout.py", "--holdout", hold_path,
           "--checkpoint", cp, "--output", work / "holdout.json",
           "--log-dir", work / "logs_holdout")
    hold_result = sft.load(work / "holdout.json")
    m3_hold_result = sft.load(ROOT / "m3_holdout.json")
    if (hold_result["holdout_sha256"] != HOLD_SHA or
            m3_hold_result["holdout_sha256"] != HOLD_SHA or
            hold_result["total"] != 100 or m3_hold_result["total"] != 100 or
            set(hold_result["by_id"]) != set(m3_hold_result["by_id"])):
        raise ValueError("holdout comparison is incomplete or mismatched")
    base = sft.load(ROOT / "m3_aggregate_scores.json")["scores"]
    if hold_result["correct"] <= m3_hold_result["correct"]:
        result = {"checkpoint_path": cp, "m3_holdout_correct": m3_hold_result["correct"],
                  "holdout_correct": hold_result["correct"], "m3_scores": base,
                  "decision": "reject_on_train_holdout"}
        sft.dump(work / "summary.json", result)
        print("M8_SUMMARY", json.dumps(result), flush=True)
        return
    invoke(ROOT / "eval_safe.py", "--checkpoint-path", cp,
           "--output", work / "eval_full.json", "--log-dir", work / "logs_full")
    full = sft.load(work / "eval_full.json")
    scores = {"ifeval": full["ifeval"]["metrics"]["google/IFEval/final_acc"],
              "math500": full["math500"]["metrics"]["math500/accuracy"],
              "mbpp": full["mbpp"]["metrics"]["mbpp/accuracy"]}
    result = {"checkpoint_path": cp, "m3_holdout_correct": m3_hold_result["correct"],
              "holdout_correct": hold_result["correct"],
              "m3_scores": base, "m7_scores": scores,
              "decision": "promote" if scores["math500"] > base["math500"] and
              scores["ifeval"] >= base["ifeval"] and scores["mbpp"] >= base["mbpp"]
              else "reject"}
    sft.dump(work / "summary.json", result)
    print("M8_SUMMARY", json.dumps(result), flush=True)
    # Publishing remains a separate action after inspecting the full evaluation.


if __name__ == "__main__":
    main()
