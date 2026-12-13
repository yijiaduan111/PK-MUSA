"""Aggregate the full-source MUSA pilot and its historical anchor control."""
from __future__ import annotations
import json, math, statistics
from pathlib import Path

CONTROL = Path("/root/autodl-tmp/dyj-musa/results/anchor-pilot-20261204/analysis.json")

def write(path, value):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temp.replace(path)

def node_list(run):
    nodes=run.get("nodes",[])
    return list(nodes.values()) if isinstance(nodes,dict) else nodes

def task_metrics(folder):
    run_path=folder/"run/run.json"
    if not run_path.is_file(): return {"status":"not_run"}
    run=json.loads(run_path.read_text())
    nodes=node_list(run)
    candidates=[n for n in nodes if n.get("node_id")!="root"]
    correct=[n for n in candidates if n.get("compile_ok") is True and n.get("correct") is True]
    compile_ok=[n for n in candidates if n.get("compile_ok") is True]
    speedups=[float(n["speedup"]) for n in correct if isinstance(n.get("speedup"),(int,float)) and math.isfinite(float(n["speedup"]))]
    attempts=json.loads("["+",".join((folder/"run/judge_attempts.jsonl").read_text().splitlines())+"]") if (folder/"run/judge_attempts.jsonl").exists() else []
    root=[n for n in nodes if n.get("node_id")=="root"]
    best=run.get("best_node_id")
    selected=next((n for n in nodes if n.get("node_id")==best),{})
    candidate_files=sorted((folder/"run/candidates").glob("attempt-*.py")) if (folder/"run/candidates").exists() else []
    return {
        "status":"complete", "task":run.get("task_name"), "level":run.get("level"), "problem_id":run.get("problem_id"),
        "framework_attempts":(run.get("stats") or {}).get("attempt_count"),
        "provider_errors":(run.get("stats") or {}).get("provider_errors"),
        "generated_candidates":len(candidates), "evaluated_candidates":len(attempts),
        "compiled_candidates":len(compile_ok), "correct_candidates":len(correct),
        "candidate_compile_rate":len(compile_ok)/len(candidates) if candidates else None,
        "candidate_correct_rate":len(correct)/len(candidates) if candidates else None,
        "task_compiled":bool(compile_ok), "task_correct":bool(correct),
        "success_at_5":bool(correct), "fast1_at_5":any(x>=1.0 for x in speedups),
        "candidate_speedups":speedups, "best_correct_speedup":max(speedups) if speedups else None,
        "selected_node_id":best,"selected_correct":selected.get("correct"),"selected_speedup":selected.get("speedup"),
        "first_correct_candidate_index":next((i for i,n in enumerate(candidates,1) if n in correct),None),
        "refine_gain":(max(speedups)/next((float(n["speedup"]) for n in candidates if n in correct and isinstance(n.get("speedup"),(int,float)) and float(n["speedup"])>0),1.0)) if speedups else None,
        "root_status":root[0].get("node_status") if root else None,
        "candidate_files":len(candidate_files),
        "candidate_anchor_marker_counts":[sum(1 for line in p.read_text(errors="replace").splitlines() if "<<<IMPROVE:" in line or "<<<END_IMPROVE" in line) for p in candidate_files],
        "cost":(run.get("run_meta") or {}).get("tokens"),
        "run_path":str(run_path),
    }

def report(base: Path):
    tasks={"L1P19":task_metrics(base/"l1p19"),"L2P12":task_metrics(base/"l2p12")}
    complete=[v for v in tasks.values() if v.get("status")=="complete"]
    solved=[v["best_correct_speedup"] for v in complete if v.get("best_correct_speedup") is not None]
    full={"experiment":"full_source_ablation_2026-12-05","candidate_edit_mode":"full_source","tasks":tasks,
      "metrics":{"tasks_completed":len(complete),"task_compile_rate":sum(x.get('task_compiled',False) for x in complete)/len(complete) if complete else None,
        "task_correct_rate":sum(x.get('task_correct',False) for x in complete)/len(complete) if complete else None,
        "success_at_5":sum(x.get('success_at_5',False) for x in complete)/len(complete) if complete else None,
        "fast1_at_5":sum(x.get('fast1_at_5',False) for x in complete)/len(complete) if complete else None,
        "geomean_best_correct_speedup":math.exp(sum(math.log(x) for x in solved)/len(solved)) if solved else None,
        "median_best_correct_speedup":statistics.median(solved) if solved else None,
        "best_speedup":max(solved) if solved else None}}
    control=json.loads(CONTROL.read_text()) if CONTROL.is_file() else None
    full["historical_anchor_control"]=control
    full["comparison"]={}
    if control:
      for key in ["task_compile_rate","task_correct_rate","success_at_5","fast1_at_5","geomean_best_correct_speedup","median_best_correct_speedup","best_speedup","first_correct_median_attempt","refine_gain_median"]:
       full["comparison"][key]={"anchor":control.get('metrics',{}).get(key),"full_source":full['metrics'].get(key)}
    write(base/"comparison.json",full)
    lines=["# Full-source ablation results","", "This report excludes the deliberately failing scaffold root from candidate-level denominators.","", "| Task | Generated | Compile | Correct | Best correct speedup | Selected-node speedup | First correct candidate |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name,x in tasks.items():
      f=lambda v: "n/a" if v is None else f"{v:.3f}x"
      lines.append(f"| {name} | {x.get('generated_candidates','n/a')} | {x.get('compiled_candidates','n/a')} | {x.get('correct_candidates','n/a')} | {f(x.get('best_correct_speedup'))} | {f(x.get('selected_speedup'))} | {x.get('first_correct_candidate_index','n/a')} |")
    lines += ["", "| Metric | Anchor control | Full source |", "|---|---:|---:|"]
    for key,v in full['comparison'].items():
      a=v['anchor']; b=v['full_source']
      show=lambda z: "n/a" if z is None else f"{z:.4f}" if isinstance(z,(float,int)) else str(z)
      lines.append(f"| {key} | {show(a)} | {show(b)} |")
    lines += ["", "Generated by `scripts/report_full_source_ablation_20261205.py`.","Speedup values below 1.0 are slower than the reference.",""]
    (base/"report.md").write_text("\n".join(lines))
    return full

if __name__=="__main__":
    import sys
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
