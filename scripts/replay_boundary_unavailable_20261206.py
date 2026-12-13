"""Replay compiled paired-run candidates without unsupported task boundary profiles."""
from __future__ import annotations
import contextlib, datetime, hashlib, io, json, subprocess, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.cli import main
from src.evaluation.kb_musa_revision import benchmark_source_sha256
TASKS=((1,40),(1,88),(2,37),(2,76));MODES=("anchors","full_source")
def write_json(path,value):
 tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");tmp.replace(path)
def run(base):
 base=Path(base); source_root=ROOT.parent/"KernelBench-MUSA"
 pin=benchmark_source_sha256(source_root)
 if pin!="24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f":raise RuntimeError("benchmark source pin changed")
 audit=ROOT.parent/"results/reference_full_20261129_210642/manifest.json"
 digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 state={"status":"running","pid":__import__('os').getpid(),"mode":"official_inputs_only_boundary_disabled",
  "source_experiment":"/root/autodl-tmp/dyj-musa/results/paired-anchor-fullsource-20261206",
  "benchmark_source_sha256":pin,"audit_sha256":digest(audit),"started_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
  "completed":[],"remaining":0,"boundary_cases":False,"settings":{"input_trials":2,"warmup":2,"repeats":3,"max_jobs":2,"seed":7,"atol":0.001,"rtol":0.001}}
 work=[]
 for level,pid in TASKS:
  for mode in MODES:
   src_dir=base.parent.parent/"paired-anchor-fullsource-20261206"/mode/f"l{level}p{pid}"
   run=json.loads((src_dir/"run/run.json").read_text());nodes=run["nodes"];nodes=list(nodes.values()) if isinstance(nodes,dict) else nodes
   candidates=[n for n in nodes if n.get("node_id")!="root"]
   files=sorted((src_dir/"run/candidates").glob("attempt-*.py"))[1:]
   if len(candidates)!=len(files):raise RuntimeError(f"candidate/node mismatch {mode} L{level}/P{pid}: {len(candidates)} != {len(files)}")
   for node,path in zip(candidates,files):
    if node.get("compile_ok") is True:work.append((level,pid,mode,node,path))
 state["remaining"]=len(work);write_json(base/"replay-progress.json",state)
 for index,(level,pid,mode,node,candidate) in enumerate(work,1):
  gpu=subprocess.run(["mthreads-gmi"],capture_output=True,text=True,timeout=15)
  if gpu.returncode or "No running processes found" not in gpu.stdout:
   state.update(status="device_busy",current={"level":level,"problem_id":pid,"mode":mode,"node":node["node_id"]});write_json(base/"replay-progress.json",state);return
  folder=base/mode/f"l{level}p{pid}"/node["node_id"]
  folder.mkdir(parents=True,exist_ok=False)
  args=["run-kb-musa","--kb-root",str(source_root),"--reference-audit-manifest",str(audit),
   "--expected-kb-source-sha256",pin,"--expected-audit-sha256",digest(audit),
   "--expected-runner-sha256",digest(source_root/"scripts/evaluate_musa_candidate.py"),
   "--expected-candidate-eval-sha256",digest(source_root/"src/kernelbench/candidate_eval.py"),
   "--level",str(level),"--problem-id",str(pid),"--candidate",str(candidate),
   "--candidate-edit-mode",mode,"--output-dir",str(folder/"run"),
   "--cache-root",str(ROOT.parent/f"cache/paired-musa-20261206/{mode}/l{level}p{pid}"),
   "--judge-python",sys.executable,"--experiment","musa_main","--workflow","stark","--max-attempts","1",
   "--input-trials","2","--warmup","2","--repeats","3","--max-jobs","2","--seed","7","--atol","0.001","--rtol","0.001",
   "--env-file",str(base/"no-env-file"),"--verbose"]
  (folder/"invocation.json").write_text(json.dumps({"argv":args,"source_candidate":str(candidate),"source_node_id":node["node_id"],"original_compile_ok":node.get("compile_ok"),"original_failure_type":node.get("failure_type"),"boundary_cases":False},indent=2)+"\n")
  capture=io.StringIO();start=time.monotonic();rc=None;error=None
  try:
   with contextlib.redirect_stdout(capture):rc=main(args)
  except BaseException as exc:error=f"{type(exc).__name__}: {exc}";capture.write("\n"+traceback.format_exc())
  (folder/"console.log").write_text(capture.getvalue())
  direct=None
  runpath=folder/"run/run.json"
  if runpath.exists():
   result=json.loads(runpath.read_text());nodes2=result["nodes"];nodes2=list(nodes2.values()) if isinstance(nodes2,dict) else nodes2
   n=next((x for x in nodes2 if x.get("node_id")=="root"),{})
   direct={k:n.get(k) for k in ["compile_ok","correct","runtime","reference_runtime","speedup","failure_type","latest_failure_stage","logs"]}
  row={"index":index,"total":len(work),"level":level,"problem_id":pid,"mode":mode,"source_node_id":node["node_id"],"candidate_sha256":digest(candidate),"cli_exit":rc,"error":error,"seconds":round(time.monotonic()-start,3),"result":direct,"run_path":str(runpath) if runpath.exists() else None}
  state["completed"].append(row);state["remaining"]=len(work)-index;state["last_completed_at_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
  with (base/"replay-results.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
  write_json(base/"replay-progress.json",state)
  print(f"REPLAY {index}/{len(work)} L{level}/P{pid} {mode} {node['node_id']} correct={None if direct is None else direct.get('correct')} speedup={None if direct is None else direct.get('speedup')}",flush=True)
 state.update(status="completed",finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write_json(base/"replay-progress.json",state)
if __name__=="__main__":run(Path(sys.argv[1]))
