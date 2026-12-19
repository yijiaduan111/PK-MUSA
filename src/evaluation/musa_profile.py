"""Optional MCU observations of an officially validated MUSA candidate.

The benchmark remains the source of correctness and Event timing. MCU runs a
separate replay of the evaluated build and never changes the candidate score.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import uuid

from ..utils import normalized_code_hash
from .kb_musa_judge import _child_environment


METRICS = (
    "gpu__time_duration.max",
    "mp__cycles_active.max",
    "mp__cycles_elapsed.max",
    "mp__throughput.avg.pct_of_peak_sustained_elapsed",
    "mp__memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "l1__sector_hit_rate.pct",
)
REQUIRED_METRICS = METRICS[:3]
LAUNCH_LIMIT = 128
BEGIN = "KW_MCU_FORWARD_BEGIN"
END = "KW_MCU_FORWARD_END"


def parse_mcu_output(text: str) -> list[dict]:
    """Select report rows belonging to the marked candidate forward only.

    MCU emits a global profile index before each launch, then tables in index
    order. Application replays must select exactly the same launch indices.
    Fail closed if that association is ambiguous or the collection is clipped.
    """
    if "==ERROR==" in text:
        raise ValueError("MCU reported an error")
    if any(int(value) != 0 for value in re.findall(r"exit code\((-?\d+)\)", text)):
        raise ValueError("MCU application replay failed")
    inside = False
    selections = []
    selected = None
    indices = set()
    for line in text.splitlines():
        if line.strip() == BEGIN:
            if inside:
                raise ValueError("nested forward marker")
            inside, selected = True, []
        elif line.strip() == END:
            if not inside:
                raise ValueError("unmatched forward marker")
            inside = False
            selections.append(selected)
        elif "==PROF== Profiling" in line:
            match = re.search(r'" - (\d+) \(', line)
            if match:
                index = int(match[1])
                indices.add(index)
                if inside:
                    selected.append(index)
    if inside or not selections or not selections[0]:
        raise ValueError("no marked candidate launches")
    if any(values != selections[0] for values in selections):
        raise ValueError("candidate launch order changed across MCU replays")
    if len(indices) >= LAUNCH_LIMIT:
        raise ValueError("MCU launch limit reached, forward coverage unproven")
    records = []
    current = None
    header = re.compile(r"^\s+\d+ - (.+), Context \d+, Stream \d+, Device \d+\s*$")
    for line in text.splitlines():
        match = header.match(line)
        if match:
            current = {"kernel": match[1][:700], "metrics": {}}
            records.append(current)
        elif current is not None:
            parts = line.split()
            if parts and parts[0] in METRICS:
                value = float(parts[-1].replace(",", ""))
                current["metrics"][parts[0]] = value
    if indices != set(range(len(records))):
        raise ValueError("MCU launch/report association is ambiguous")
    result = []
    for index in selections[0]:
        row = records[index]
        if not set(REQUIRED_METRICS).issubset(row["metrics"]):
            raise ValueError("incomplete MCU core counters")
        if row["metrics"]["gpu__time_duration.max"] <= 0:
            raise ValueError("invalid MCU duration")
        if row["metrics"]["mp__cycles_elapsed.max"] <= 0:
            raise ValueError("invalid MCU cycle count")
        invalid = []
        for name, value in row["metrics"].items():
            if not math.isfinite(value) or value < 0 or (".pct" in name and value > 100.01):
                if name in REQUIRED_METRICS:
                    raise ValueError("invalid MCU core metric")
                invalid.append(name)
        for name in invalid:
            row["metrics"].pop(name, None)
        result.append({"profile_index": index, **row})
    return result


def profile_candidate(binding, attempts, node, config, stats: dict) -> dict:
    """Profile only an exact source previously accepted by this evaluator."""
    if not node.correct or not node.compile_ok:
        stats["profile_feedback_status"] = "candidate_not_validated"
        return {}
    raw_hash = hashlib.sha256(node.code.encode("utf-8")).hexdigest()
    record = next((item for item in reversed(attempts)
                   if item.get("candidate_sha256_raw") == raw_hash
                   and item.get("evaluation", {}).get("correct")
                   and item.get("judge", {}).get("passed")), None)
    if record is None:
        stats["profile_feedback_status"] = "missing_validated_artifact"
        return {}
    executable = os.environ.get("KW_MCU_PATH") or shutil.which("mcu")
    if not executable or not Path(executable).is_file():
        stats["profile_feedback_status"] = "mcu_not_found"
        return {}
    output = binding.output_root / "profiles" / (node.node_id + "-" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    feedback = {}
    status = "unavailable"
    details = {"candidate_sha256_raw": raw_hash, "observed_node_id": node.node_id,
               "observed_code_hash": normalized_code_hash(node.code),
               "official_result": record["judge"]["result_path"]}
    try:
        job_path = Path(record["judge"]["invocation_dir"]) / "job.json"
        job = json.loads(job_path.read_text())
        actual_hash = hashlib.sha256(Path(job["candidate_path"]).read_bytes()).hexdigest()
        if actual_hash != raw_hash:
            raise ValueError("profile source differs from the validated candidate")
        details["profiled_library_sha256"] = hashlib.sha256(Path(job["extension_path"]).read_bytes()).hexdigest()
        worker_result = output / "worker_result.json"
        command = [str(executable), "--devices", "0", "-c", str(LAUNCH_LIMIT),
                   "--sampling-interval", "1000", "--sampling-buffer-size", str(16 * 1024 * 1024),
                   "--metrics", ",".join(METRICS), "-o", str(output / "capture"),
                   str(binding.python_executable), "-u", str(Path(__file__).with_name("musa_profile_worker.py")),
                   str(job_path), str(worker_result)]
        details["command"] = command
        with (output / "mcu.log").open("w") as log:
            process = subprocess.Popen(command, cwd=binding.inventory.kb_root,
                                       env=_child_environment(binding.inventory.kb_root),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = process.wait(timeout=config.profile_feedback_timeout_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise TimeoutError("MCU profiling exceeded its time budget") from None
        details["returncode"] = returncode
        if returncode != 0 or not worker_result.is_file():
            raise ValueError("MCU workload failed or returned no validation result")
        validation = json.loads(worker_result.read_text())
        details["replay_validation"] = validation
        if not validation.get("correct") or validation.get("candidate_sha256_raw") != raw_hash:
            raise ValueError("profile replay did not preserve correctness")
        reports = list(output.glob("*.mcu-rep"))
        if not reports or not all(path.stat().st_size for path in reports):
            raise ValueError("MCU returned no nonempty report")
        launches = parse_mcu_output((output / "mcu.log").read_text(errors="replace"))
        details["launches"] = launches
        dominant = sorted(launches, key=lambda row: row["metrics"][METRICS[0]], reverse=True)
        total_ns = sum(row["metrics"][METRICS[0]] for row in launches)
        # Bound prompt size. Raw counters and all launch rows stay in artifacts.
        top = [{"kernel": row["kernel"][:400], "profile_index": row["profile_index"],
                "duration_us": row["metrics"][METRICS[0]] / 1000,
                "share_of_profiled_duration": row["metrics"][METRICS[0]] / total_ns,
                "compute_pct_of_peak": row["metrics"].get(METRICS[3]),
                "memory_pipe_pct_of_peak": row["metrics"].get(METRICS[4]),
                "l1_hit_rate_pct": row["metrics"].get(METRICS[5])} for row in dominant[:4]]
        feedback = {
            "backend": "musa", "tool": "mcu", "observed_node_id": node.node_id,
            "observed_code_hash": normalized_code_hash(node.code),
            "scope": "one marked official-input candidate forward, separate application replay",
            "launch_count": len(launches), "top_launches": top,
            "profiled_duration_us": total_ns / 1000,
            "limitations": "Profiled durations are instrumented, not Event scores. Memory-pipe pressure is not DRAM bandwidth. Library kernels are included. No occupancy or whole-model bottleneck claim.",
            "strategy_hint": "Compare the observed code hash with the current candidate. Inspect dominant launches and redundant work. Treat optimization ideas as hypotheses and retain official correctness checks.",
        }
        status = "available"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as exc:
        details["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    details.update(status=status, feedback=feedback)
    (output / "profile.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
    stats["profile_feedback_status"] = status
    stats["profile_feedback_artifact"] = str(output / "profile.json")
    if feedback:
        stats["profile_feedback"] = feedback
    return feedback
