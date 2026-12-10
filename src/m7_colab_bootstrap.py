"""Paste this into one Colab cell after uploading m7_m3_grpo_bundle.zip.

The Tinker key is read from Colab Secrets and is never printed or stored in the
experiment bundle. The cell streams only compact progress lines.
"""

from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

from google.colab import userdata

BUNDLE = Path("/content/m7_m3_grpo_bundle.zip")
EXPECTED_SHA256 = "d6c237603d7f8056c16a6c57979e1f2f07eb95095c1c196d1d386fae71cdcf9f"
REPO = Path("/content/cps375-575-mini-project")
WORK = Path("/content/cs375-m7")
COMMIT = "4520259743ff47f03958ac0e9d9c4503d29d30b8"


def checked(command, cwd=None):
    process = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
    if process.returncode:
        print(process.stdout[-5000:], flush=True)
        process.check_returncode()
    return process.stdout


assert BUNDLE.is_file(), f"Upload {BUNDLE.name} using Colab's Files pane first"
assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == EXPECTED_SHA256
key = userdata.get("TINKER_API_KEY")
assert key, "Allow this notebook to access the existing TINKER_API_KEY secret"
env = dict(os.environ, TINKER_API_KEY=key)
if not REPO.exists():
    checked(["git", "clone", "https://github.com/yuan-pu/cps375-575-mini-project", str(REPO)])
checked(["git", "checkout", COMMIT], cwd=REPO)
checked([sys.executable, "-m", "pip", "install", "-q", "uv"])
checked(["uv", "python", "install", "3.11"])
python = REPO / ".venv/bin/python"
if not python.exists():
    checked(["uv", "venv", "--python", "3.11", str(REPO / ".venv")])
checked(["uv", "pip", "install", "--python", str(python), "-r", str(REPO / "requirements.txt")])
checked(["uv", "pip", "install", "--python", str(python), "tinker==0.42.0"])
checked([str(python), "-c", "import tinker, tinker_cookbook, math_verify, torch; "
         "assert hasattr(tinker.ServiceClient, 'create_training_client_from_state')"])
WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(BUNDLE) as archive:
    archive.extractall(WORK)
env["PYTHONPATH"] = str(REPO) + os.pathsep + str(WORK)
env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
print("M7_PREFLIGHT_OK", json.dumps({"bundle_sha256": EXPECTED_SHA256,
                                     "repo_commit": COMMIT}), flush=True)
log_path = WORK / "m7_console.log"
with log_path.open("w", encoding="utf8") as log:
    with subprocess.Popen([str(python), "-u", str(WORK / "run_m7_policy_rl.py")],
                          cwd=REPO, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            if any(marker in line for marker in ("M7_STEP", "M7_FINAL_CHECKPOINT",
                                                 "M7_SUMMARY", "Traceback", "Error:")):
                print(line.rstrip(), flush=True)
        exit_code = process.wait()
print("M7_EXIT_CODE", exit_code, flush=True)
if exit_code:
    print(log_path.read_text(encoding="utf8")[-6000:], flush=True)
    raise RuntimeError("M7 training or evaluation failed")
result_files = ("manifest.json", "metrics.jsonl", "run.json", "holdout.json",
                "eval_full.json", "summary.json")
with zipfile.ZipFile("/content/m7_results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for name in result_files:
        path = WORK / "m7work" / name
        if path.is_file():
            archive.write(path, arcname=name)
    archive.write(log_path, arcname="m7_console.log")
print("M7_RESULTS_ZIP", Path("/content/m7_results.zip").stat().st_size, flush=True)
