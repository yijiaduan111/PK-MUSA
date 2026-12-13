"""Content pins for benchmark exports that do not yet have a Git commit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SOURCE_PIN_PREFIX = "sha256:"


def benchmark_source_sha256(root: Path) -> str:
    """Hash relative paths and bytes of all task and evaluator Python sources.

    Cache files, results and absolute checkout paths do not affect the pin.
    Adding/removing Python modules or editing any pinned file changes it.
    """
    root = Path(root).resolve()
    files = [root / "docs/task_manifest.json",
             root / "scripts/evaluate_musa_candidate.py"]
    for directory in (root / "src/kernelbench", root / "KernelBench"):
        if not directory.is_dir():
            raise ValueError(f"Benchmark source directory is missing: {directory}")
        files.extend(directory.rglob("*.py"))
    entries = []
    for path in sorted(set(files)):
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Benchmark source escapes its root: {path}")
        entries.append((path.relative_to(root).as_posix(),
                        hashlib.sha256(path.read_bytes()).hexdigest()))
    raw = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_source_pin(root: Path, revision: str) -> str:
    expected = revision.removeprefix(SOURCE_PIN_PREFIX)
    if (not revision.startswith(SOURCE_PIN_PREFIX) or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)):
        raise ValueError("Benchmark source pin must be sha256:<64 lowercase hex characters>")
    actual = benchmark_source_sha256(root)
    if actual != expected:
        raise ValueError(f"Benchmark source SHA-256 mismatch: expected={expected}, actual={actual}")
    return revision
