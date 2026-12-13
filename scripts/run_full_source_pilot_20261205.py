"""Full-source ablation of the 2026-12-04 anchor pilot; same tasks and budget."""
import argparse
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cli import main
from src.evaluation.kb_musa_revision import benchmark_source_sha256
from src.providers.openai_provider import OpenAICompatibleProvider

def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)

def run(base, credential_path):
    credentials = json.loads(credential_path.read_text())
    credential_path.unlink()
    key = credentials.pop("key")
    url = credentials.pop("url").rstrip("/")
    model = credentials.pop("model")
    os.environ.update(OPENAI_API_KEY=key, OPENAI_BASE_URL=url + "/v1",
        OPENAI_MODEL=model, OPENAI_WIRE_API="chat_completions",
        OPENAI_MAX_TOKENS="16384", OPENAI_REASONING_EFFORT="low",
        OPENAI_DISABLE_RESPONSE_STORAGE="true", PYTHONUNBUFFERED="1")
    original_post = OpenAICompatibleProvider._post_json
    current = {}
    def captured_post(self, endpoint, body):
        folder = current["folder"]
        index = current.get("requests", 0) + 1
        current["requests"] = index
        safe_body = json.loads(json.dumps(body))
        write_json(folder / f"request-{index:03d}.json", {
            "endpoint": endpoint, "body": safe_body,
            "role": os.environ.get("PYRAMID_COST_ROLE"),
        })
        try:
            payload = original_post(self, endpoint, body)
            write_json(folder / f"response-{index:03d}.json", payload)
            return payload
        except Exception as exc:
            write_json(folder / f"response-{index:03d}-error.json",
                       {"type": type(exc).__name__, "message": str(exc).replace(key, "[REDACTED]")})
            raise
    OpenAICompatibleProvider._post_json = captured_post
    benchmark = ROOT.parent / "KernelBench-MUSA"
    audit = ROOT.parent / "results/reference_full_20261129_210642/manifest.json"
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    pin = benchmark_source_sha256(benchmark)
    expected_pin = "24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f"
    if pin != expected_pin:
        raise RuntimeError("Benchmark differs from the historical anchor pilot")
    state = {"status": "starting", "historical_control": str(ROOT.parent / "results/anchor-pilot-20261204"), "pid": os.getpid(), "model": model,
        "base_url": url + "/v1", "workflow": "stark", "search_profile": "quick",
        "anchor_policy": "disabled", "candidate_edit_mode": "full_source", "max_generated_attempts_per_task": 5,
        "tasks": [[1, 19], [2, 12]], "results": [],
        "benchmark_source_sha256": pin, "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "limits": "5 generated attempts plus separately recorded scaffold root evaluation per task; search may stop early per existing policy",
        "generation": {"max_tokens":16384,"reasoning_effort":"low",
                       "plan_temperature":0.7,"code_temperature":0.2,"debug_temperature":0.1},
        "memory_wiki_local_tuning": "disabled by quick profile",
        "performance": {"input_trials":2,"warmup":2,"repeats":3,"seed":7,"boundary_cases":True}}
    # Pin every non-secret framework source file before the first provider call.
    manifest = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if any(part in {"runs", "cache"} for part in path.relative_to(ROOT).parts):
            continue
        if path.name == ".env" or path.name.endswith(".secret"):
            continue
        relative = path.relative_to(ROOT).as_posix()
        manifest.append([relative, hashlib.sha256(path.read_bytes()).hexdigest()])
    write_json(base / "framework_manifest.json", manifest)
    state["framework_manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, separators=(",", ":")).encode()
    ).hexdigest()
    write_json(base / "supervisor.json", state)
    # A tiny transport check is recorded separately from candidate attempts.
    probe = {"model":model,"messages":[{"role":"user","content":"Reply OK."}],
             "max_tokens":32,"reasoning_effort":"low"}
    request = urllib.request.Request(url + "/v1/chat/completions",
        data=json.dumps(probe).encode(), headers={"Content-Type":"application/json",
        "Authorization":"Bearer " + key,"User-Agent":"curl/8.5.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read())
        write_json(base / "api_probe.json", {"ok":bool(payload.get("choices")),
                   "model":payload.get("model"),"usage":payload.get("usage")})
        if not payload.get("choices"):
            raise RuntimeError("API probe returned no choices")
    except Exception as exc:
        state.update(status="api_preflight_failed", error_type=type(exc).__name__, http_status=getattr(exc, "code", None))
        write_json(base / "supervisor.json", state)
        print("API_PREFLIGHT_FAILED", type(exc).__name__, flush=True)
        return
    for level, pid in state["tasks"]:
        driver = subprocess.run(["mthreads-gmi"],capture_output=True,text=True,timeout=15)
        if driver.returncode or "No running processes found" not in driver.stdout:
            state.update(status="device_busy", current_task=[level,pid])
            write_json(base / "supervisor.json", state)
            return
        task_root = base / f"l{level}p{pid}"
        task_root.mkdir()
        current.clear();current.update(folder=task_root,requests=0)
        os.environ["PYRAMID_COST_LOG"] = str(task_root / "cost_http.jsonl")
        os.environ["PYRAMID_COST_TASK"] = f"L{level}/P{pid}"
        state.update(status="running",current_task=[level,pid])
        write_json(base / "supervisor.json", state)
        args = ["run-kb-musa", "--kb-root", str(benchmark),
            "--reference-audit-manifest", str(audit),
            "--expected-kb-source-sha256", pin,
            "--expected-audit-sha256", digest(audit),
            "--expected-runner-sha256", digest(benchmark / "scripts/evaluate_musa_candidate.py"),
            "--expected-candidate-eval-sha256", digest(benchmark / "src/kernelbench/candidate_eval.py"),
            "--level", str(level), "--problem-id", str(pid),
            "--output-dir", str(task_root / "run"),
            "--cache-root", str(ROOT.parent / "cache/full-source-ablation-20261205"),
            "--judge-python", sys.executable, "--experiment", "musa_main",
            "--search-config", "quick", "--workflow", "stark",
            "--provider", "openai-compatible", "--route-config", "all_gpt",
            "--candidate-edit-mode", "full_source", "--max-attempts", "5", "--input-trials", "2", "--warmup", "2",
            "--repeats", "3", "--max-jobs", "2", "--seed", "7",
            "--boundary-cases", "--env-file", str(base / "no-env-file"), "--verbose"]
        started = time.monotonic()
        write_json(task_root / "invocation.json", {"argv":args,"python":sys.executable})
        try:
            code = main(args)
            row = {"task":[level,pid],"cli_exit":code,"requests":current["requests"],
                   "seconds":round(time.monotonic()-started,3),"run_path":str(task_root / "run/run.json")}
        except Exception as exc:
            row = {"task":[level,pid],"error_type":type(exc).__name__,
                   "error":str(exc).replace(key,"[REDACTED]"),"requests":current["requests"]}
        state["results"].append(row)
        write_json(base / "supervisor.json", state)
    state.update(status="completed",finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(base / "supervisor.json", state)
    from report_full_source_ablation_20261205 import report
    report(base)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--credential-file",type=Path,required=True)
    args = parser.parse_args()
    run(args.output,args.credential_file)
