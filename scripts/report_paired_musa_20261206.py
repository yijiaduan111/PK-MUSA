"""Aggregate paired anchor/full-source MUSA searches and historical P19/P12 results."""
from __future__ import annotations
import json, math, statistics
from pathlib import Path

TASKS=((1,40),(1,88),(2,37),(2,76))
MODES=("anchors","full_source")

def _nodes(run):
    values=run.get("nodes",[])
    return list(values.values()) if isinstance(values,dict) else values

def _task_metrics(run_dir: Path) -> dict:
    run_path=run_dir/"run/run.json"
    if not run_path.is_file(): return {"status":"not_run"}
    run=json.loads(run_path.read_text()); all_nodes=_nodes(run)
    candidates=[n for n in all_nodes if n.get("node_id")!="root"]
    correct=[n for n in candidates if n.get("compile_ok") is True and n.get("correct") is True]
    compiled=[n for n in candidates if n.get("compile_ok") is True]
    speeds=[float(n["speedup"]) for n in correct if isinstance(n.get("speedup"),(int,float)) and math.isfinite(float(n["speedup"]))]
    attempts=[]; log=run_dir/"run/judge_attempts.jsonl"
    if log.is_file(): attempts=[json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    static=sum(bool((x.get("judge") or {}).get("official_result",{}).get("candidate_static_valid") is True) for x in attempts[1:])
    selected=next((n for n in all_nodes if n.get("node_id")==run.get("best_node_id")),{})
    files=sorted((run_dir/"run/candidates").glob("attempt-*.py")) if (run_dir/"run/candidates").exists() else []
    return {"status":"complete","task":run.get("task_name"),"level":run.get("level"),"problem_id":run.get("problem_id"),
      "framework_attempts":(run.get("stats") or {}).get("attempt_count"),"provider_errors":(run.get("stats") or {}).get("provider_errors"),
      "generated_candidates":len(candidates),"static_valid_candidates":static,"compiled_candidates":len(compiled),"correct_candidates":len(correct),
      "candidate_compile_rate":len(compiled)/len(candidates) if candidates else None,"candidate_correct_rate":len(correct)/len(candidates) if candidates else None,
      "candidate_correct_given_compile_rate":len(correct)/len(compiled) if compiled else None,"task_compile_success":bool(compiled),"task_correct_success":bool(correct),
      "success_at_5":bool(correct),"fast1_at_5":any(x>1.0 for x in speeds),"candidate_speedups":speeds,
      "best_correct_speedup":max(speeds) if speeds else None,"selected_node_id":run.get("best_node_id"),"selected_speedup":selected.get("speedup"),
      "first_correct_candidate_index":next((i for i,n in enumerate(candidates,1) if n in correct),None),
      "refine_gain":max(speeds)/speeds[0] if speeds and speeds[0]>0 else None,
      "candidate_marker_counts":[sum("<<<IMPROVE:" in line or "<<<END_IMPROVE" in line for line in n.get("code","").splitlines()) for n in candidates],
      "trajectory":[{k:n.get(k) for k in ("node_id","parent_id","origin","compile_ok","correct","speedup","failure_type","plan_strategy_name")} for n in candidates],
      "run_path":str(run_path)}

def _api_counts(task_dir: Path) -> dict:
    requests=list(task_dir.glob("request-*.json")); errors=list(task_dir.glob("response-*-error.json"));ok=missing=ins=outs=0
    for p in task_dir.glob("response-*.json"):
        if p.name.endswith("-error.json"):continue
        d=json.loads(p.read_text());ok+=bool(d.get("choices"));u=d.get("usage")
        if isinstance(u,dict):ins+=int(u.get("prompt_tokens",0) or 0);outs+=int(u.get("completion_tokens",0) or 0)
        else:missing+=1
    return {"requests":len(requests),"successful_responses":ok,"errors":len(errors),"known_prompt_tokens":ins,"known_completion_tokens":outs,"responses_missing_usage":missing}

def _mode_metrics(rows):
    done=[x for x in rows if x.get("status")=="complete"];n=sum(x["generated_candidates"] for x in done);c=sum(x["compiled_candidates"] for x in done);ok=sum(x["correct_candidates"] for x in done)
    solved=[x["best_correct_speedup"] for x in done if x.get("best_correct_speedup") is not None]
    first=[x["first_correct_candidate_index"] for x in done if x.get("first_correct_candidate_index") is not None]
    gains=[x["refine_gain"] for x in done if x.get("refine_gain") is not None]
    return {"tasks_completed":len(done),"generated_candidates":n,"static_valid_candidates":sum(x["static_valid_candidates"] for x in done),
      "compiled_candidates":c,"correct_candidates":ok,"candidate_compile_rate":c/n if n else None,"candidate_correct_rate":ok/n if n else None,
      "candidate_correct_given_compile_rate":ok/c if c else None,"task_compile_rate":sum(x["task_compile_success"] for x in done)/len(done) if done else None,
      "task_correct_rate":sum(x["task_correct_success"] for x in done)/len(done) if done else None,"success_at_5":sum(x["success_at_5"] for x in done)/len(done) if done else None,
      "fast1_at_5":sum(x["fast1_at_5"] for x in done)/len(done) if done else None,
      "geomean_best_correct_speedup":math.exp(sum(math.log(x) for x in solved)/len(solved)) if solved else None,
      "median_best_correct_speedup":statistics.median(solved) if solved else None,"mean_best_correct_speedup":statistics.mean(solved) if solved else None,
      "best_speedup":max(solved) if solved else None,"first_correct_median_attempt":statistics.median(first) if first else None,
      "refine_gain_median":statistics.median(gains) if gains else None}

def aggregate(base: Path) -> dict:
    tasks={}
    for level,pid in TASKS:
        name=f"L{level}P{pid}";tasks[name]={}
        for mode in MODES:
            folder=base/mode/f"l{level}p{pid}";tasks[name][mode]=_task_metrics(folder);tasks[name][mode]["api"]=_api_counts(folder)
    history=base.parent
    for name,folder in [("L1P19",("anchor-pilot-20261204/l1p19","full-source-ablation-20261205/l1p19")),
                        ("L2P12",("anchor-pilot-20261204/l2p12","full-source-ablation-20261205/l2p12"))]:
        tasks[name]={}
        tasks[name]["anchors"]=_task_metrics(history/folder[0]);tasks[name]["full_source"]=_task_metrics(history/folder[1])
        tasks[name]["anchors"]["api"]=_api_counts(history/folder[0]);tasks[name]["full_source"]["api"]=_api_counts(history/folder[1])
    new_names=[f"L{l}P{p}" for l,p in TASKS]
    return {"experiment":"paired_anchor_vs_full_source_2026-12-06","candidate_edit_mode":"paired anchors/full_source",
      "status":"completed" if all(tasks[n][m].get("status")=="complete" for n in new_names for m in MODES) else "incomplete",
      "newly_paired_tasks":new_names,"historical_context_tasks":["L1P19","L2P12"],"tasks":tasks,
      "new_paired_metrics":{m:_mode_metrics([tasks[n][m] for n in new_names]) for m in MODES},
      "all_six_context_metrics":{m:_mode_metrics([tasks[n][m] for n in tasks]) for m in MODES},
      "comparability_note":"Four added tasks run paired in this campaign at one base URL. P19/P12 rows are historical single-run context; the anchor and full-source sides used different dates/endpoints, so the six-task aggregate is descriptive, not a controlled A/B estimate."}

def write_report(base: Path, summary: dict) -> None:
    (base/"comparison.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    lines=["# Paired anchor vs full-source MUSA experiment","","The initial failing root scaffold is excluded from candidate metrics.","",
      "| Task | Anchor compile/correct | Full-source compile/correct | Anchor best | Full-source best | Full-source selected |",
      "|---|---:|---:|---:|---:|---:|"]
    for name,pair in summary["tasks"].items():
      a=pair["anchors"];f=pair["full_source"]
      ratio=lambda x:"n/a" if x is None else f"{x:.3f}x"
      lines.append(f"| {name} | {a.get('compiled_candidates','n/a')}/{a.get('correct_candidates','n/a')} of {a.get('generated_candidates','n/a')} | {f.get('compiled_candidates','n/a')}/{f.get('correct_candidates','n/a')} of {f.get('generated_candidates','n/a')} | {ratio(a.get('best_correct_speedup'))} | {ratio(f.get('best_correct_speedup'))} | {ratio(f.get('selected_speedup'))} |")
    for title,key in [("Four newly paired tasks","new_paired_metrics"),("All six tasks including historical context","all_six_context_metrics")]:
      lines += ["",f"## {title}","","| Metric | Anchor | Full source |","|---|---:|---:|"]
      for metric in ["task_compile_rate","task_correct_rate","success_at_5","fast1_at_5","candidate_compile_rate","candidate_correct_rate","candidate_correct_given_compile_rate","geomean_best_correct_speedup","median_best_correct_speedup","mean_best_correct_speedup","best_speedup","first_correct_median_attempt","refine_gain_median"]:
        a=summary[key]["anchors"].get(metric);f=summary[key]["full_source"].get(metric)
        show=lambda x:"n/a" if x is None else f"{x:.4f}"
        lines.append(f"| {metric} | {show(a)} | {show(f)} |")
    for name,pair in summary["tasks"].items():
      lines += ["",f"## {name}",""]
      for mode in MODES:
        item=pair[mode];lines.append(f"### {mode}: {item.get('generated_candidates','n/a')} candidates")
        for n in item.get("trajectory",[]):
          result=f"correct {n['speedup']:.4f}x" if n.get("correct") else str(n.get("failure_type"))
          lines.append(f"- {n['node_id']} {n['origin']}: {result}; {n.get('plan_strategy_name')}")
    lines += ["",summary["comparability_note"],""]
    (base/"report.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    import sys
    base=Path(sys.argv[1]);summary=aggregate(base);write_report(base,summary);print(json.dumps(summary,indent=2,allow_nan=False))
