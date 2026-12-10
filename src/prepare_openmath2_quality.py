"""Select a diverse, answer-checked math TRAIN subset for a controlled SFT run.

Benchmark prompts are read only to reject near-duplicate training candidates.
No evaluation prompt or answer is written to the output or sent to a model.
"""
import argparse
import hashlib
import json
import re
import urllib.parse
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz, process

from prepare_openmath2 import DATASET, ROWS_API, fetch_json, norm
from prepare_hard_math import boxed_answer

REVISION = "469216e3f46f4dacf476b382e192485ea51a143e"
CATEGORIES = ("geometry", "number_theory", "counting", "algebra", "other")
PATTERNS = {
    "geometry": r"triangle|circle|angle|polygon|rectangle|square|area|volume|radius|diameter|trigon|sin\\b|cos\\b",
    "number_theory": r"prime|divisib|greatest common|least common|gcd|lcm|remainder|modulo|integer|factorial",
    "counting": r"probability|permutation|combination|how many|number of ways|choose|counting|arrang",
    "algebra": r"equation|polynomial|function|roots?|solve|simplify|quadratic|expression|sequence|inequal",
}
BAD_PHRASES = ("i apologize", "cannot be determined", "not enough information", "as an ai", "seems to be incorrect")


def category(question):
    plain = norm(question)
    for name in CATEGORIES[:-1]:
        if re.search(PATTERNS[name], plain):
            return name
    return "other"


def quality_score(question, solution):
    # Predeclared source-only heuristics: multi-step reasoning, math notation,
    # and a length window that avoids trivial and truncated solutions.
    sentence_count = len(re.findall(r"[.!?](?:\s|$)|\\\]|\n", solution))
    math_count = len(re.findall(r"[=+^]|\\(?:frac|sqrt|sum|int|binom)", solution))
    score = min(sentence_count, 12) + min(math_count, 12)
    score += min(len(question) // 80, 5)
    score += 5 if 900 <= len(solution) <= 2500 else 0
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math500-screen", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, required=True,
                        help="Previously selected math TRAIN candidates to replace, not reuse")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=1000)
    parser.add_argument("--scan", type=int, default=8000)
    parser.add_argument("--target", type=int, default=800)
    args = parser.parse_args()
    if args.output.exists() or args.offset < 0 or args.scan <= 0 or args.target <= 0:
        raise ValueError("invalid output or scan arguments")
    if fetch_json(f"https://huggingface.co/api/datasets/{DATASET}")["sha"] != REVISION:
        raise RuntimeError("OpenMathInstruct-2 revision changed")
    benchmark = [norm(json.loads(line)["problem"]) for line in
                 args.math500_screen.open(encoding="utf8") if line.strip()]
    if len(benchmark) != 500:
        raise ValueError("expected 500 screening prompts")
    previous = {norm(row["messages"][0]["content"]) for row in
                (json.loads(line) for line in args.exclude.open(encoding="utf8") if line.strip())}
    seen = set(previous)
    counters = Counter()
    candidates = []
    for offset in range(args.offset, args.offset + args.scan, 100):
        query = urllib.parse.urlencode({"dataset": DATASET, "config": "default",
                                        "split": "train_1M", "offset": offset,
                                        "length": min(100, args.offset + args.scan - offset)})
        batch = fetch_json(ROWS_API + "?" + query)["rows"]
        for item in batch:
            counters["scanned"] += 1
            row = item["row"]
            source = row["problem_source"]
            if source not in ("math", "augmented_math"):
                counters["other_source"] += 1
                continue
            question = row["problem"].strip()
            solution = row["generated_solution"].strip()
            answer = str(row["expected_answer"]).strip()
            key = norm(question)
            if key in seen:
                counters["duplicate_or_previous"] += 1
                continue
            seen.add(key)
            if process.extractOne(key, benchmark, scorer=fuzz.ratio, score_cutoff=85):
                counters["benchmark_overlap_excluded"] += 1
                continue
            if not 80 <= len(question) <= 2400 or not 700 <= len(solution) <= 3500:
                counters["length"] += 1
                continue
            if not answer or len(answer) > 200 or norm(boxed_answer(solution) or "") != norm(answer):
                counters["answer_mismatch"] += 1
                continue
            if any(phrase in norm(solution) for phrase in BAD_PHRASES):
                counters["uncertain_solution"] += 1
                continue
            if len(re.findall(r"[.!?](?:\s|$)|\\\]|\n", solution)) < 3:
                counters["few_steps"] += 1
                continue
            ident = hashlib.sha256((key + "\n" + norm(solution)).encode()).hexdigest()
            candidates.append({"id": "openmath2q:" + ident[:20], "source": DATASET,
                               "revision": REVISION, "split": "train_1M",
                               "source_index": item["row_idx"], "problem_source": source,
                               "category": category(question),
                               "quality_score": quality_score(question, solution),
                               "messages": [{"role": "user", "content": question},
                                            {"role": "assistant", "content": solution + "\nANSWER: " + answer}]})
            counters["quality_pass"] += 1
    if fetch_json(f"https://huggingface.co/api/datasets/{DATASET}")["sha"] != REVISION:
        raise RuntimeError("OpenMathInstruct-2 revision changed during extraction")
    by_category = {name: [] for name in CATEGORIES}
    for row in candidates:
        by_category[row["category"]].append(row)
    for rows in by_category.values():
        rows.sort(key=lambda r: (-r["quality_score"], r["source_index"]))
    selected, selected_prompts = [], []
    while len(selected) < args.target and any(by_category.values()):
        for name in CATEGORIES:
            rows = by_category[name]
            while rows:
                row = rows.pop(0)
                question = norm(row["messages"][0]["content"])
                if process.extractOne(question, selected_prompts, scorer=fuzz.ratio, score_cutoff=90):
                    counters["near_duplicate_selected"] += 1
                    continue
                selected.append(row)
                selected_prompts.append(question)
                break
            if len(selected) >= args.target:
                break
    if len(selected) != args.target:
        raise ValueError(f"only {len(selected)} quality rows; increase --scan")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="\n") as out:
        for row in selected:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {"dataset": DATASET, "revision": REVISION, "split": "train_1M",
                "source_offset": args.offset, "scanned": args.scan, "target": args.target,
                "screen_only": "MATH-500 test prompt exclusion, rapidfuzz ratio >=85",
                "previous_train_candidates_sha256": hashlib.sha256(args.exclude.read_bytes()).hexdigest(),
                "counters": dict(counters),
                "selected_categories": dict(Counter(r["category"] for r in selected)),
                "selected_sources": dict(Counter(r["problem_source"] for r in selected)),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
