"""Run the course's full three-task evaluator with pinned data and isolated MBPP.

This preserves the course submission.json schema. The MBPP sandbox helper is
copied from our team's earlier single-task comparison implementation.
"""
import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path.cwd()))  # course repository when launched via project_python
from mbpp_isolation import make_scoring_command, protect_code_scoring

MODEL = "Qwen/Qwen3.5-9B-Base"
IFEVAL_REV = "966cd89545d6b6acfd7638bc708b98261ca58e84"
MATH500_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MBPP_REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
EXPECTED = {"ifeval": 541, "math500": 500, "mbpp": 257}


def pin_evaluation_sources():
    from huggingface_hub import hf_hub_download
    from inspect_ai.dataset import MemoryDataset

    ifeval = importlib.import_module("inspect_evals.ifeval.ifeval")
    mbpp = importlib.import_module("inspect_evals.mbpp.mbpp")
    from evaluation import eval_math

    original_mbpp_hf = mbpp.hf_dataset
    original_mbpp_load = mbpp.load_dataset
    original_math_load = eval_math.load_dataset

    def load_ifeval(path, split, sample_fields):
        if path != "google/IFEval" or split != "train":
            raise ValueError("Unexpected IFEval dataset requested")
        source = hf_hub_download(path, "ifeval_input_data.jsonl",
                                 revision=IFEVAL_REV, repo_type="dataset")
        with Path(source).open(encoding="utf8") as f:
            samples = [sample_fields(json.loads(line)) for line in f if line.strip()]
        if len(samples) != EXPECTED["ifeval"]:
            raise ValueError("Unexpected IFEval sample count")
        return MemoryDataset(samples, name=path, location=path)

    def load_mbpp_hf(*args, **kwargs):
        return original_mbpp_hf(*args, revision=MBPP_REV, **kwargs)

    def load_mbpp_rows(*args, **kwargs):
        return original_mbpp_load(*args, revision=MBPP_REV, **kwargs)

    def load_math500(path, *args, **kwargs):
        if path == "HuggingFaceH4/MATH-500":
            kwargs["revision"] = MATH500_REV
        return original_math_load(path, *args, **kwargs)

    ifeval.hf_dataset = load_ifeval
    mbpp.hf_dataset = load_mbpp_hf
    mbpp.load_dataset = load_mbpp_rows
    eval_math.load_dataset = load_math500


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-path", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if Path("/content/drive/MyDrive").exists():
        p.error("Unmount Drive before evaluating generated MBPP code")
    if a.output.exists():
        p.error("Output already exists")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.log_dir.mkdir(parents=True, exist_ok=True)
    from evaluation.eval_all import MAX_TOKENS, run_core
    from inspect_ai.log import list_eval_logs, read_eval_log

    pin_evaluation_sources()
    with TemporaryDirectory(prefix="cs375-mbpp-") as temporary:
        protect_code_scoring(make_scoring_command(Path(temporary)))
        metrics, results = asyncio.run(run_core(
            base_model=MODEL, checkpoint_path=a.checkpoint_path,
            renderer_name="role_colon", temperature=0.0, top_p=1.0,
            limit=a.limit, log_dir=str(a.log_dir), verbose=False))
    expected = {task: min(n, a.limit) if a.limit else n for task, n in EXPECTED.items()}
    counts = {task: len(result.get("samples", [])) for task, result in results.items()}
    if counts != expected or any("error" in result or not result.get("metrics")
                                  for result in results.values()):
        raise RuntimeError(f"Evaluation incomplete: {counts} expected {expected}")
    scored = {"ifeval": "google/IFEval/final_acc", "math500": "math500/accuracy",
              "mbpp": "mbpp/accuracy"}
    if any(metric not in metrics for metric in scored.values()):
        raise RuntimeError("Missing course benchmark metric")
    for task, result in results.items():
        ids = [str(sample["id"]) for sample in result["samples"]]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate {task} sample IDs")
    headers = [read_eval_log(entry.name, header_only=True)
               for entry in list_eval_logs(str(a.log_dir))]
    completed = sorted(log.results.completed_samples for log in headers
                       if log.status == "success" and log.results is not None)
    if completed != sorted(expected.values()):
        raise RuntimeError(f"Inspect logs incomplete: {completed}")
    submission = {"checkpoint_path": a.checkpoint_path, "base_model": MODEL,
                  "settings": {"renderer_name": "role_colon", "temperature": 0.0, "top_p": 1.0,
                               "max_tokens": MAX_TOKENS, "limit": a.limit},
                  **results}
    a.output.write_text(json.dumps(submission, indent=2, allow_nan=False) + "\n",
                        encoding="utf8")
    print(json.dumps({"output": str(a.output), "samples": counts,
                      "scores": {task: metrics[name] for task, name in scored.items()}},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
