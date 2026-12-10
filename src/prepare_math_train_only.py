"""Build M4 candidates solely from pinned Hendrycks MATH training files."""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import requests

SOURCE = "EleutherAI/hendrycks_math"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
CATEGORIES = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
              "number_theory", "prealgebra", "precalculus")
EXPECTED_SHA = {
    "algebra": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
    "counting_and_probability": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31",
    "geometry": "9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f",
    "intermediate_algebra": "0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6",
    "number_theory": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
    "prealgebra": "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc",
    "precalculus": "28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e",
}


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(cache, category):
    filename = f"{category}/train-00000-of-00001.parquet"
    path = cache / SOURCE.replace("/", "__") / REVISION / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/{filename}"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(response.content)
        temporary.replace(path)
    return path, filename


def boxed_answer(solution):
    starts = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", solution))
    for match in reversed(starts):
        start, depth = match.end(), 1
        for i in range(start, len(solution)):
            ch = solution[i]
            if ch == "{" and (i == 0 or solution[i - 1] != "\\"):
                depth += 1
            elif ch == "}" and (i == 0 or solution[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    answer = re.sub(r"\s+", " ", solution[start:i]).strip()
                    return answer or None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path(".math_source_cache"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.path.insert(0, str(Path(__file__).parent / ".math_tools"))
        import pyarrow.parquet as pq
    candidates, files, counts, seen = [], [], Counter(), set()
    for category in CATEGORIES:
        path, filename = fetch(args.cache, category)
        if sha(path) != EXPECTED_SHA[category]:
            raise ValueError(f"source checksum mismatch: {category}")
        files.append({"repo": SOURCE, "revision": REVISION, "file": filename,
                      "sha256": sha(path), "use": "train"})
        for index, row in enumerate(pq.read_table(path).to_pylist()):
            counts["source_rows"] += 1
            problem, solution, level = row["problem"], row["solution"], str(row["level"])
            key = norm(problem)
            if not re.fullmatch(r"Level [345]", level):
                counts["lower_difficulty"] += 1; continue
            if not key or key in seen:
                counts["duplicate_or_empty"] += 1; continue
            answer = boxed_answer(solution)
            if not answer or len(solution) < 80 or len(problem) > 3000 or len(solution) > 12000:
                counts["format_or_length"] += 1; continue
            seen.add(key)
            digest = hashlib.sha256((problem + "\n" + solution).encode("utf8")).hexdigest()
            candidates.append({
                "id": f"hendrycks_math:{category}:train:{index}:{digest[:12]}",
                "source": SOURCE, "revision": REVISION, "split": "train",
                "category": category, "level": level, "source_index": index,
                "messages": [
                    {"role": "user", "content": problem},
                    {"role": "assistant", "content": solution.rstrip() + "\nANSWER: " + answer},
                ],
            })
            counts[f"kept_{category}"] += 1
            counts[f"kept_{level.replace(' ', '_')}"] += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="\n") as f:
        for row in candidates:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {"source": SOURCE, "revision": REVISION, "candidate_split": "train",
              "files": files, "counts": dict(counts), "output_sha256": sha(args.output),
              "output_rows": len(candidates)}
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
