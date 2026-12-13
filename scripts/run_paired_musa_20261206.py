"""Run a paired anchor/full-source MUSA experiment on four L1/L2 tasks."""
import argparse, datetime, hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.cli import main
from src.evaluation.kb_musa_revision import benchmark_source_sha256
from src.evaluation.kb_musa_source import load_kb_musa_source_inventory
from src.evaluation.kb_musa_candidate import build_kb_musa_candidate_task
from src.providers.openai_provider import OpenAICompatibleProvider
from scripts.report_paired_musa_20261206 import aggregate, write_report
TASKS=((1,40),(1,88),(2,37),(2,76))
MODE_ORDER={(1,40):("anchors","full_source"),(1,88):("full_source","anchors"),(2,37):("anchors","full_source"),(2,76):("full_source","anchors")}
EXPECTED_BENCHMARK_SHA="24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f"
EXPECTED_AUDIT_SHA="6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b"
def write_json(path,value):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");tmp.replace(path)
def run(base,credential_path):
    base=Path(base);base.mkdir(parents=True,exist_ok=True)
    credential_path=Path(credential_path)
    unexpected=[p.name for p in base.iterdir() if p.resolve()!=credential_path.resolve() and p.name!="launcher.log"]
    if unexpected:raise RuntimeError(f"experiment output must contain only the runtime credential before launch: {unexpected}")
    credentials=json.loads(credential_path.read_text());credential_path.unlink()
    key=credentials.pop("key");url=credentials.pop("url").rstrip("/");model=credentials.pop("model")
    os.environ.update(OPENAI_API_KEY=key,OPENAI_BASE_URL=url+"/v1",OPENAI_MODEL=model,
      OPENAI_WIRE_API="chat_completions",OPENAI_MAX_TOKENS="16384",OPENAI_REASONING_EFFORT="low",
      OPENAI_DISABLE_RESPONSE_STORAGE="true",PYTHONUNBUFFERED="1")
    benchmark=ROOT.parent/"KernelBench-MUSA";audit=ROOT.parent/"results/reference_full_20261129_210642/manifest.json"
    pin=benchmark_source_sha256(benchmark)
    if pin!=EXPECTED_BENCHMARK_SHA:raise RuntimeError("benchmark content hash changed")
    audit_sha=hashlib.sha256(audit.read_bytes()).hexdigest()
    if audit_sha!=EXPECTED_AUDIT_SHA:raise RuntimeError("reference audit hash changed")
    inventory=load_kb_musa_source_inventory(benchmark,audit,expected_kb_commit="sha256:"+pin,expected_audit_sha256=audit_sha)
    for level,pid in TASKS:build_kb_musa_candidate_task(inventory,level,pid)
    original=OpenAICompatibleProvider._post_json;current={}
    def capture(self,endpoint,body):
        folder=current["folder"];index=current.get("requests",0)+1;current["requests"]=index
        safe=json.loads(json.dumps(body));write_json(folder/f"request-{index:03d}.json",{"endpoint":endpoint,"body":safe,"role":os.environ.get("PYRAMID_COST_ROLE")})
        try:
            result=original(self,endpoint,body);write_json(folder/f"response-{index:03d}.json",result);return result
        except Exception as exc:
            write_json(folder/f"response-{index:03d}-error.json",{"type":type(exc).__name__,"message":str(exc).replace(key,"[REDACTED]")});raise
    OpenAICompatibleProvider._post_json=capture
    state={"status":"starting","pid":os.getpid(),"model":model,"base_url":url+"/v1","tasks":[list(x) for x in TASKS],
      "modes":["anchors","full_source"],"run_order":{"L1P40":["anchors","full_source"],"L1P88":["full_source","anchors"],"L2P37":["anchors","full_source"],"L2P76":["full_source","anchors"]},"max_attempts_per_task_mode":5,"benchmark_source_sha256":pin,"audit_sha256":audit_sha,
      "framework_head":None,"framework_dirty":None,"started_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "generation":{"max_tokens":16384,"reasoning_effort":"low","plan_temperature":0.7,"code_temperature":0.2,"debug_temperature":0.1},
      "measurement":{"input_trials":2,"warmup":2,"repeats":3,"seed":7,"boundary_cases":True},"runs":[]}
    manifest=[]
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:continue
        if any(x in {"runs","cache"} for x in p.relative_to(ROOT).parts) or p.name==".env" or p.name.endswith(".secret"):continue
        manifest.append([p.relative_to(ROOT).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()])
    write_json(base/"framework_manifest.json",manifest)
    state["framework_manifest_sha256"]=hashlib.sha256(json.dumps(manifest,separators=(",",":")).encode()).hexdigest()
    write_json(base/"supervisor.json",state)
    probe={"model":model,"messages":[{"role":"user","content":"Reply OK."}],"max_tokens":32,"reasoning_effort":"low"}
    req=urllib.request.Request(url+"/v1/chat/completions",data=json.dumps(probe).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key,"User-Agent":"curl/8.5.0"})
    try:
        with urllib.request.urlopen(req,timeout=90) as res:payload=json.loads(res.read())
        write_json(base/"api_probe.json",{"ok":bool(payload.get("choices")),"model":payload.get("model"),"usage":payload.get("usage")})
        if not payload.get("choices"):raise RuntimeError("API returned no choices")
    except Exception as exc:
        state.update(status="api_preflight_failed",error_type=type(exc).__name__,http_status=getattr(exc,"code",None));write_json(base/"supervisor.json",state);print("API_PREFLIGHT_FAILED",type(exc).__name__,flush=True);return
    for level,pid in TASKS:
        for mode in MODE_ORDER[(level,pid)]:
            gpu=subprocess.run(["mthreads-gmi"],capture_output=True,text=True,timeout=15)
            if gpu.returncode or "No running processes found" not in gpu.stdout:
                state.update(status="device_busy",current_task=[level,pid],current_mode=mode);write_json(base/"supervisor.json",state);return
            task_dir=base/mode/f"l{level}p{pid}";task_dir.mkdir(parents=True)
            current.clear();current.update(folder=task_dir,requests=0)
            os.environ["PYRAMID_COST_LOG"]=str(task_dir/"cost_http.jsonl");os.environ["PYRAMID_COST_TASK"]=f"{mode}:L{level}/P{pid}"
            state.update(status="running",current_task=[level,pid],current_mode=mode);write_json(base/"supervisor.json",state)
            args=["run-kb-musa","--kb-root",str(benchmark),"--reference-audit-manifest",str(audit),
              "--expected-kb-source-sha256",pin,"--expected-audit-sha256",audit_sha,
              "--expected-runner-sha256",hashlib.sha256((benchmark/"scripts/evaluate_musa_candidate.py").read_bytes()).hexdigest(),
              "--expected-candidate-eval-sha256",hashlib.sha256((benchmark/"src/kernelbench/candidate_eval.py").read_bytes()).hexdigest(),
              "--level",str(level),"--problem-id",str(pid),"--output-dir",str(task_dir/"run"),
              "--cache-root",str(ROOT.parent/f"cache/paired-musa-20261206/{mode}/l{level}p{pid}"),
              "--judge-python",sys.executable,"--experiment","musa_main","--search-config","quick","--workflow","stark",
              "--provider","openai-compatible","--route-config","all_gpt","--candidate-edit-mode",mode,
              "--max-attempts","5","--input-trials","2","--warmup","2","--repeats","3","--max-jobs","2","--seed","7",
              "--boundary-cases","--env-file",str(base/"no-env-file"),"--verbose"]
            write_json(task_dir/"invocation.json",{"argv":args,"python":sys.executable})
            start=time.monotonic()
            try:
                rc=main(args);record={"task":[level,pid],"mode":mode,"cli_exit":rc,"requests":current["requests"],"seconds":round(time.monotonic()-start,3),"run_path":str(task_dir/"run/run.json")}
            except Exception as exc:
                record={"task":[level,pid],"mode":mode,"error_type":type(exc).__name__,"error":str(exc).replace(key,"[REDACTED]"),"requests":current["requests"],"seconds":round(time.monotonic()-start,3)}
            state["runs"].append(record);write_json(base/"supervisor.json",state)
    state.update(status="completed",finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write_json(base/"supervisor.json",state)
    summary=aggregate(base);write_report(base,summary)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",required=True,type=Path);parser.add_argument("--credential-file",required=True,type=Path);args=parser.parse_args();run(args.output,args.credential_file)
