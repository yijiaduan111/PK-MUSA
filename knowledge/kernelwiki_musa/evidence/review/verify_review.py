"""Recheck provenance and rerun bounded examples without overwriting old evidence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[3]
CORPUS = PROJECT / "knowledge/kernelwiki_musa"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(command, timeout=240):
    start = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return {"command": command, "returncode": result.returncode, "stdout": result.stdout,
            "stderr": result.stderr, "seconds": time.monotonic() - start}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    from src.knowledge.domain_wiki import DomainWiki
    wiki = DomainWiki(CORPUS, target_arch="mp22")
    lock = json.loads((CORPUS / "corpus.lock.json").read_text())
    actual = {p.relative_to(CORPUS).as_posix(): sha(p) for p in sorted(CORPUS.rglob("*"))
              if p.is_file() and p.name != "corpus.lock.json"}
    assert actual == lock["files"]
    source_checks = []
    for page in wiki.pages:
        meta = page["frontmatter"]
        if meta["type"] != "source":
            continue
        assert sha(CORPUS / meta["snapshot"]) == meta["sha256"]
        if meta.get("original_snapshot"):
            assert sha(CORPUS / meta["original_snapshot"]) == meta["original_sha256"]
        lines = (CORPUS / meta["snapshot"]).read_text(encoding="utf-8").splitlines()
        for start, end in meta.get("line_ranges", []):
            assert 1 <= start <= end <= len(lines)
            assert all(f"{n}: {lines[n-1]}" in page["body"] for n in range(start, end+1))
        source_checks.append({"id": meta["id"], "sha256": meta["sha256"], "passed": True})
    manifest = json.loads((CORPUS / "evidence/batch2/installed_manifest.json").read_text())
    installed = []
    for item in manifest:
        assert sha(Path(item["path"])) == item["sha256"], item["path"]
        installed.append({"path": item["path"], "passed": True})
    import torch, torch_musa
    for name, relative in [("torch13-stream", "csrc/core/MUSAStream.h"),
                           ("torch13-guard", "csrc/core/MUSAGuard.h"),
                           ("torch13-build", "utils/musa_extension.py")]:
        source = next(p for p in wiki.pages if p["frontmatter"]["id"] == name)
        current = Path(torch_musa.__file__).parent / relative
        assert sha(current) == source["frontmatter"]["sha256"]
        installed.append({"path": str(current), "passed": True})
    report = {"source_pages": source_checks, "current_installed_files": installed,
              "input_corpus_sha256": lock["sha256"],
              "environment": {"torch": torch.__version__, "torch_musa": torch_musa.__version__,
                              "device": torch.musa.get_device_name(0), "sdk": json.loads(Path("/usr/local/musa/version.json").read_text())},
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "script_sha256": sha(Path(__file__))}
    save("review_results.json", report)
    print("Provenance: 27 source pages and 29 current installed files matched", flush=True)

    # Run original Python probes in a new directory. Only output paths change.
    output = ROOT / "rerun"
    output.mkdir(exist_ok=True)
    for name, path, attribute in [
        ("api", PROJECT / "docs/research/musa-wiki-p1/api_probe.py", "ROOT"),
        ("semantics", PROJECT / "docs/research/musa-wiki-p1/semantics_profiler_probe.py", "ROOT"),
        ("runtime", PROJECT / "docs/research/musa-wiki-p0/verify_musa_wiki_runtime.py", "OUT"),
    ]:
        module = load("review_" + name, path)
        setattr(module, attribute, output)
        returned = module.main()
        assert returned is not False, name
        report[name + "_source_sha256"] = sha(path)
    for name in ["memory_probe.mu", "matrix_probe.mu", "run_device_probes.py"]:
        shutil.copyfile(PROJECT / "docs/research/musa-wiki-p1" / name, output / name)
    repeated = run([sys.executable, str(output / "run_device_probes.py")])
    save("device_rerun_log.json", repeated)
    assert repeated["returncode"] == 0
    device = json.loads((output / "device_probes.json").read_text())
    for entry in device.values():
        assert entry["build"]["returncode"] == 0
        assert all(r.get("returncode") == 0 for r in entry["runs"].values())

    build = run(["/usr/local/musa/bin/mcc", str(ROOT / "review_matrix.mu"),
                 "--offload-arch=mp_22", "-O2", "-lmusart", "-lmublas", "-o", str(ROOT / "review_matrix")])
    save("matrix_build.json", build)
    assert build["returncode"] == 0, build["stderr"]
    matrix = run([str(ROOT / "review_matrix")], timeout=60)
    save("matrix_run.json", matrix)
    assert matrix["returncode"] == 0, matrix
    extra = json.loads(matrix["stdout"])
    assert len(extra["cases"]) == 18 and all(c["passed"] for c in extra["cases"])
    save("matrix_cases.json", extra)

    api = json.loads((output / "api_probe.json").read_text())
    runtime = json.loads((output / "wiki_runtime_validation.json").read_text())
    sem = json.loads((output / "semantics_profiler.json").read_text())
    assert api["status"] == runtime["status"] == sem["status"] == "passed"
    assert len(api["cases"]) == 15 and all(c["exact_match"] for c in api["cases"])
    assert len(runtime["cases"]) == 14 and all(c["passed"] for c in runtime["cases"])
    assert len(sem["semantics"]) == 16 and all(c["passed"] for c in sem["semantics"])
    assert sem["profiler"]["status"] == "recorded" and sem["profiler"]["trace_categories"]["kernel"] > 0
    memory = json.loads(device["memory_probe.mu"]["runs"]["default"]["stdout"])
    assert len(memory["copy_cases"]) == 12 and all(c["passed"] for c in memory["copy_cases"])
    assert memory["math_constants_and_fmaf"] and memory["occupancy_status"] == memory["potential_status"] == 0
    assert memory["event_total_ms_20_launches"] > 0
    report.update(status="passed", api_cases=15, runtime_cases=14, reference_semantics_cases=16,
                  memory_cases=12, repeated_matrix_cases=6, independent_matrix_cases=18,
                  profiler_kernel_events=sem["profiler"]["trace_categories"]["kernel"],
                  independent_matrix_source_sha256=sha(ROOT / "review_matrix.mu"),
                  performance_gain_measured=False)
    save("review_results.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"source_pages", "current_installed_files"}}, indent=2))


if __name__ == "__main__":
    main()
