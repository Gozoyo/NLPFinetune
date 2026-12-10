"""Replace MATH-500-similar Hendrycks train rows before policy training.

Benchmark prompts are read only for exclusion. They are never output as
training rows or sent to the model.
"""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz, process


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt(row):
    return norm(row["messages"][0]["content"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--benchmark-exclusion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    original, candidates, holdout = (rows(p) for p in
                                     (args.original, args.candidates, args.holdout))
    benchmark = [norm(row["problem"]) for row in rows(args.benchmark_exclusion)]
    if len(original) != 800 or len(holdout) != 100 or len(benchmark) != 500:
        raise ValueError("unexpected input size")
    if any(row["source"] != "EleutherAI/hendrycks_math" or row["split"] != "train"
           for row in original + candidates + holdout):
        raise ValueError("non-training source")
    if any(row["id"] in {item["id"] for item in holdout} for row in original):
        raise ValueError("original and holdout overlap")
    def near_benchmark(row):
        return process.extractOne(prompt(row), benchmark, scorer=fuzz.ratio,
                                  score_cutoff=85) is not None
    removed = [row for row in original if near_benchmark(row)]
    kept = [row for row in original if not near_benchmark(row)]
    used_ids = {row["id"] for row in original + holdout}
    used_prompts = [prompt(row) for row in kept + holdout]
    replacements = []
    for lost in removed:
        choices = [row for row in candidates if row["id"] not in used_ids
                   and row["category"] == lost["category"]
                   and row["level"] == lost["level"] and not near_benchmark(row)]
        choices.sort(key=lambda row: (abs(len(row["messages"][0]["content"])
                                          - len(lost["messages"][0]["content"])), row["id"]))
        for row in choices:
            q = prompt(row)
            if process.extractOne(q, used_prompts, scorer=fuzz.ratio, score_cutoff=85):
                continue
            replacements.append(row)
            used_ids.add(row["id"])
            used_prompts.append(q)
            break
        else:
            raise ValueError(f"no safe replacement for {lost['id']}")
    replacement_by_id = {lost["id"]: new for lost, new in zip(removed, replacements)}
    output = [replacement_by_id.get(row["id"], row) for row in original]
    if len(output) != 800 or any(near_benchmark(row) for row in output):
        raise ValueError("filtered output failed benchmark exclusion")
    if {row["id"] for row in output} & {row["id"] for row in holdout}:
        raise ValueError("holdout overlap")
    with args.output.open("w", encoding="utf8", newline="\n") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "source": "EleutherAI/hendrycks_math", "split": "train",
        "original_sha256": digest(args.original),
        "candidate_sha256": digest(args.candidates),
        "holdout_sha256": digest(args.holdout),
        "benchmark_exclusion_sha256": digest(args.benchmark_exclusion),
        "similarity_metric": "RapidFuzz ratio", "threshold": 85,
        "removed_ids": [row["id"] for row in removed],
        "replacement_ids": [row["id"] for row in replacements],
        "output_rows": len(output), "output_sha256": digest(args.output),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
