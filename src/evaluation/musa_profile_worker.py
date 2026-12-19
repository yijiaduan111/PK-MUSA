"""Replay one built candidate for MCU, with explicit forward launch markers.

This process uses the benchmark's loading and correctness helpers, and does not
compile anything. Initialization, warmup, and reference work are outside markers.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def replay(job):
    from kernelbench.candidate import load_candidate
    from kernelbench.candidate_worker import (
        ExtensionProxy, _assert_outputs, _clone_tree, _load_module,
        _move_to_device, tree_equal,
    )
    from kernelbench.runtime import MusaRuntime

    candidate = load_candidate(job["candidate_path"])
    if candidate.source_sha256 != job["candidate_sha256"]:
        raise ValueError("candidate source hash changed")
    if hashlib.sha256(Path(job["task_source"]).read_bytes()).hexdigest() != job["source_sha256"]:
        raise ValueError("reference source hash changed")
    runtime = MusaRuntime()
    torch = runtime.torch
    spec = importlib.util.spec_from_file_location(job["extension_module_name"], job["extension_path"])
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    proxy = ExtensionProxy(extension, candidate.functions)
    module = _load_module("profile_candidate", Path(job["candidate_path"]), {"MUSA_EXTENSION": proxy})
    reference = _load_module("profile_reference", Path(job["task_source"]))
    runtime.seed(job["seed"])
    ref_model = reference.Model(*_move_to_device(reference.get_init_inputs(), torch, runtime.device)).eval().to(runtime.device)
    runtime.seed(job["seed"])
    model = module.ModelNew(*_move_to_device(reference.get_init_inputs(), torch, runtime.device)).eval().to(runtime.device)
    runtime.seed(job["seed"])
    inputs = _move_to_device(reference.get_inputs(), torch, runtime.device)
    snapshot = _clone_tree(inputs, torch)
    with torch.no_grad():
        for _ in range(job["warmup"]):
            output = model(*inputs)
            runtime.synchronize()
            del output
        before = proxy.total_calls()
        runtime.synchronize()
        print("KW_MCU_FORWARD_BEGIN", flush=True)
        output = model(*inputs)
        runtime.synchronize()
        print("KW_MCU_FORWARD_END", flush=True)
        calls = proxy.total_calls() - before
        if calls <= 0:
            raise ValueError("profile forward skipped the compiled extension")
        expected = ref_model(*inputs)
        runtime.synchronize()
        # Avoid profiling the judge's many comparison/reduction launches.
        # Values and input snapshots are checked on CPU after the marked work.
        cpu = torch.device("cpu")
        errors = _assert_outputs(_move_to_device(expected, torch, cpu),
                                 _move_to_device(output, torch, cpu),
                                 torch, cpu, job["atol"], job["rtol"])
        if not tree_equal(_move_to_device(inputs, torch, cpu),
                          _move_to_device(snapshot, torch, cpu), torch):
            raise ValueError("profile replay modified inputs")
    return {"correct": True, "custom_op_calls": calls, "errors": errors,
            "candidate_sha256_raw": hashlib.sha256(Path(job["candidate_path"]).read_bytes()).hexdigest()}


if __name__ == "__main__":
    job_path, result_path = map(Path, sys.argv[1:])
    try:
        result = replay(json.loads(job_path.read_text()))
    except Exception as exc:
        result = {"correct": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result["correct"] else 1)
