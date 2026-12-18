import json
import multiprocessing
from types import SimpleNamespace

import pytest

from src.core.long_term_memory import TaskExperienceJournal


def task(name="sum", backend="musa"):
    return SimpleNamespace(name=name, description="sum", backend=backend, tags=[], semantic_profile=None)


def result(strategy="test", correct=False):
    node = SimpleNamespace(plan_strategy_name=strategy, correct=correct, speedup=1.1 if correct else None,
                           latest_failure_stage=None if correct else "compile", failure_type="compile_error",
                           logs=["specific error"])
    return SimpleNamespace(nodes={"root": node, "child": node})


def write_worker(path, index, start):
    journal = TaskExperienceJournal(path)
    start.wait()
    journal.record(task(str(index)), result(str(index)))


def test_journal_records_success_and_failure_and_retrieves_across_tasks(tmp_path):
    path = tmp_path / "journal.json"
    journal = TaskExperienceJournal(path)
    journal.record(task("sum one"), result("failed"))
    journal.record(task("sum two"), result("passed", True))
    entries = TaskExperienceJournal(path).retrieve(task("sum three"))
    assert {entry["outcome"] for entry in entries} == {"correct", "failed"}
    failed = next(e for e in entries if e["outcome"] == "failed")
    assert "specific error" in failed["lesson"]
    assert "CUDA" not in failed["lesson"]
    assert all(entry["backend"] == "musa" for entry in entries)


def test_backend_specific_experience_isolated_generic_is_allowed(tmp_path):
    path = tmp_path / "journal.json"
    path.write_text(json.dumps({"version": 1, "entries": [
        {"task_name": "sum", "backend": "cuda", "memory_scope": "backend_specific"},
        {"task_name": "sum", "backend": "cuda", "memory_scope": "generic"},
        {"task_name": "sum", "backend": "musa", "memory_scope": "backend_specific"},
    ]}))
    entries = TaskExperienceJournal(path).retrieve(task())
    assert len(entries) == 2
    assert not any(e["backend"] == "cuda" and e["memory_scope"] == "backend_specific" for e in entries)


def test_parallel_writers_preserve_both_updates(tmp_path):
    path = str(tmp_path / "journal.json")
    context = multiprocessing.get_context("fork")
    start = context.Event()
    workers = [context.Process(target=write_worker, args=(path, i, start)) for i in range(8)]
    for worker in workers: worker.start()
    start.set()
    for worker in workers:
        worker.join(15)
        assert worker.exitcode == 0
    assert len(TaskExperienceJournal(path).entries) == 8


def test_invalid_journal_is_not_overwritten(tmp_path):
    path = tmp_path / "journal.json"
    path.write_text("not-json")
    with pytest.raises(ValueError): TaskExperienceJournal(path)
    assert path.read_text() == "not-json"
    path.write_text("[]")
    with pytest.raises(ValueError): TaskExperienceJournal(path)
    assert path.read_text() == "[]"
