"""Task 1: rewrites from three larger open-weight models, then the average of four rankers.

    bash task1_final/build_llama.sh                              # once: llama.cpp server, tag b13019
    uv run python -m task1_final.four_rewriters                  # about 1 hour on an A100 (40 GB)

One model at a time: download its Q8_0 GGUF file, start a local llama.cpp server, rewrite the training and
the test queries with the research code of this repository, stop the server, delete the file. Then the text
embeddings for the three audio-text models, one ranker per rewriter, and the average of the four rankers.
Needs the cached steps of scripts/setup.sh. No manual step; a model that cannot be started is skipped and
the average is made from the rewriters that worked (the script says so).

Output: runs/open_comparison/<models>/average.csv, copied to submissions/task1_average_<n>_rankers.csv

This is the logic of cells 5 to 10 of task1_final/colab/IRIE_Task1_final_colab.ipynb as a command-line program.
The notebook is what produced our submissions; this file has been checked for syntax only.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
GGUF = {  # alias must match the names in src/task1/analysis; files are the Q8_0 conversions we used
    "dense": dict(alias="qwen3.8-27b-q8_0", repo="bartowski/Qwen3.8-27B-GGUF", extra="",
                  files=["Qwen3.8-27B-Q8_0.gguf"]),
    "glimmer": dict(alias="muse-glimmer-1.5-30b-q8_0", repo="ggml-org/Muse-Glimmer-1.5-30B-GGUF",
                    extra="--reasoning-budget 0", files=["Muse-Glimmer-1.5-30B-Q8_0.gguf"]),
    "lab": dict(alias="qwen4-35b-a3b-q8_0", repo="ggml-org/Qwen4-35B-A3B-GGUF", extra="",
                files=[f"Qwen4-35B-A3B-Q8_0-0000{i}-of-00003.gguf" for i in (1, 2, 3)]),
}
SERVER_TRIES = [  # first the lab's setting; the later ones use less GPU memory
    "-ngl 999 -c 32768 -np 12 -fa on --jinja",
    "-ngl 999 -c 16384 -np 6 -fa on --jinja",
    "-ngl 999 -c 8192 -np 2 -fa on --jinja",
]
AUDIO_TAGS = ["clap_fusion_w10", "clap_msa_w10", "peav_large_w30"]

ap = argparse.ArgumentParser()
ap.add_argument("--llama", default=str(ROOT / "cache/llama/llama-server"))
ap.add_argument("--port", type=int, default=18080)
ap.add_argument("--models", nargs="+", default=["dense", "glimmer", "lab"], choices=list(GGUF))
ap.add_argument("--gguf-dir", default=str(ROOT / "cache/gguf"))
ap.add_argument("--keep-gguf", action="store_true")
args = ap.parse_args()
BASE = f"http://127.0.0.1:{args.port}/v1"
LOGS = ROOT / "runs/logs"
LOGS.mkdir(parents=True, exist_ok=True)
assert os.access(args.llama, os.X_OK), f"llama-server not found at {args.llama}: run bash task1_final/build_llama.sh"


def run(module_and_args):
    print(f"[run] {module_and_args}", flush=True)
    subprocess.run(f"uv run python -m {module_and_args}", shell=True, cwd=ROOT, check=True)


def http_json(url, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def stop_server(proc):
    if proc and proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    time.sleep(8)


def start_server(key, model_path):
    g = GGUF[key]
    for flags in SERVER_TRIES:
        cmd = f'{args.llama} -m "{model_path}" --alias {g["alias"]} --host 127.0.0.1 --port {args.port} {flags} {g["extra"]}'
        print(f"[server] {key}: {flags} {g['extra']}", flush=True)
        t0 = time.time()
        proc = subprocess.Popen(cmd, shell=True, stdout=open(LOGS / f"server_{key}.log", "ab"), stderr=subprocess.STDOUT,
                                preexec_fn=os.setsid)
        ok = False
        while proc.poll() is None and time.time() - t0 < 1500:
            try:
                if http_json(f"http://127.0.0.1:{args.port}/health", timeout=5).get("status") == "ok":
                    ok = True
                    break
            except Exception:
                pass
            time.sleep(5)
        if ok:
            kwargs = {"reasoning_effort": "low"} if key == "glimmer" else {"enable_thinking": False}
            reply = http_json(f"{BASE}/chat/completions", {
                "model": g["alias"], "messages": [{"role": "user", "content": "Reply with the single word OK."}],
                "temperature": 0, "max_tokens": 1024 if key == "glimmer" else 50, "chat_template_kwargs": kwargs})
            text = (reply["choices"][0]["message"].get("content") or "").strip()
            if text and "<think>" not in text:
                print(f"[server] {key}: loaded in {time.time() - t0:.0f} s", flush=True)
                return proc, int(re.search(r"-np (\d+)", flags).group(1))
        stop_server(proc)
    raise RuntimeError(f"{key}: the server did not start with any setting (see {LOGS}/server_{key}.log)")


def rewrite_with(key):
    study = ROOT / "runs/rewrite_study"
    train = study / "lab.json" if key == "lab" else study / "mechanisms" / f"{key}_full.json"
    test = study / "mechanisms" / f"{key}_test.json"
    if train.exists() and test.exists():
        print(f"[rewrite] {key}: already done, skipped", flush=True)
        return
    folder = Path(args.gguf_dir) / key
    for f in GGUF[key]["files"]:
        hf_hub_download(GGUF[key]["repo"], f, local_dir=folder, token=os.environ.get("HF_TOKEN"))
    proc = None
    try:
        proc, workers = start_server(key, folder / GGUF[key]["files"][0])
        if key == "lab":
            run(f"src.task1.analysis.rewrite_study generate --models lab --base {BASE}")
        else:
            run(f"src.task1.analysis.mechanisms {key} full --workers {workers} --base {BASE}")
        run(f"src.task1.analysis.mechanisms {key} test --workers 1 --base {BASE}")
    finally:
        stop_server(proc)
        if not args.keep_gguf:
            shutil.rmtree(folder, ignore_errors=True)


run("src.task1.analysis.rewrite_study prepare")
ok = []
for key in args.models:
    try:
        rewrite_with(key)
        ok.append(key)
    except Exception as e:
        print(f"[rewrite] {key} failed and is left out: {type(e).__name__}: {str(e)[:300]}", flush=True)
models = ["7b"] + [k for k in ("lab", "dense", "glimmer") if k in ok]
names = " ".join(models)
for tag in AUDIO_TAGS:
    run(f"src.task1.analysis.contest {tag} --models {names}")
run(f"src.task1.analysis.contest evaluate --models {names}")
dest = ROOT / "runs/open_comparison" / ("" if models == ["7b", "lab", "dense"] else "_".join(models))
(ROOT / "submissions").mkdir(exist_ok=True)
out = ROOT / "submissions" / f"task1_average_{len(models)}_rankers.csv"
shutil.copy(dest / "average.csv", out)
print(f"[done] rankers averaged: {models}; submission: {out}")
if len(models) < 4:
    print("[done] WARNING: not all three larger rewriters worked; this is not the four-ranker average.")
