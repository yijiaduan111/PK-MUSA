# KernelWeaver to KernelBench-MUSA bridge validation

Date: 2026-12-04. Workspace: `/root/autodl-tmp/dyj-musa/KernelWeaver-MUSA`.

## Existing architecture and responsibilities

| Component | Role |
| --- | --- |
| `src/cli.py`, `run-kb-musa` | Direct candidate or KernelWeaver workflow entry point |
| `src/evaluation/kb_musa_source.py` | Bind official source inventory and reference audit; reject unsupported tasks |
| `src/evaluation/kb_musa_candidate.py` | Build an initial placeholder scaffold from the official model |
| `src/evaluation/kb_musa_workflow.py` | Adapt evaluations and preserve candidate files, run.json, and judge_attempts.jsonl |
| `src/evaluation/kb_musa_judge.py` | Invoke the sibling benchmark CLI, validate fresh reports, convert milliseconds to seconds once |
| `src/providers/openai_provider.py` | Model requests and per-node evaluation feedback |
| Sibling `KernelBench-MUSA` | Submission parser, compiler/cache, isolated correctness workers, Event measurements |

The 77-package MUSA evaluator remains a different protocol. It is not used by
this bridge. The benchmark was not modified, and no existing source checkout
or PyramidKernel directory was edited.

## Changes in this workspace

1. Add `kb_musa_revision.py`: content-address a benchmark export even when it
   has no Git commit. The snapshot pins all official task Python files, all
   evaluator Python modules, the public runner, and task manifest using relative
   paths and SHA-256. New/removed source files change the pin. The pin is checked
   at inventory binding and again before each benchmark invocation.
2. Add mutually exclusive `--expected-kb-source-sha256` and
   `--expected-kb-commit` modes. Git mode preserves its original HEAD checks.
   The legacy internal/run-JSON field `kb_commit` stores the tagged
   `sha256:<digest>` revision in snapshot mode; it is not a fabricated commit.
3. Scrub API keys, tokens, base URLs, passwords and env-file pointers from the
   environment before starting the benchmark subprocess.
4. Provide plan/code/debug/search with the current node's bounded `failure_logs`
   (latest 12 logs, 6000 characters total). Specific failure messages take
   priority over verbose compiler stdout/stderr. Existing fields remain intact.
5. Allow real-checkout tests to receive explicit expected pins from environment
   variables; original fixture defaults remain available. Add snapshot,
   environment-scrubbing and four-role payload regression checks.

## Hardware smoke (no LLM)

Existing handwritten candidates were submitted through KernelWeaver's public
`run-kb-musa --candidate ...` CLI, not directly to the benchmark.

| Task | Compile/load/correct | Boundary cases | Reference ms | Candidate ms | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| L1/P19 | pass | 4 passed, including NaN/Inf | 18.027 | 28.417 | 0.634x |
| L2/P12 | pass | 1 passed | 11.861 | 11.805 | 1.005x |

P19: one official input trial, one warmup, three Event samples. P12: two
input trials, two warmups, three Event samples per trial. Full output comparison
passed with zero error. P12 uses vendor addmm plus a custom pointwise MUSA
kernel; it does not demonstrate a handwritten GEMM implementation or LLM skill.
These latency observations are smoke measurements, not ranking claims.

A third candidate deliberately omitted MUSA_FUNCTIONS. The official parser
returned candidate_static_rejection and the exact message
`Missing candidate declarations: MUSA_FUNCTIONS`. KernelWeaver retained it in
the failed node and the provider feedback input. The negative control has no
speedup. CLI exit 0 means the framework saved a run, not that its candidate
passed; callers must inspect node correctness and benchmark reports.

## Verification and artifacts

- KB-MUSA adapter, source, CLI, workflow and payload tests: 179 passed.
- Provider/routing tests: 17 passed.
- Selected framework flow tests: 8 passed.
- Sibling benchmark tests: 49 passed.
- A broader flow test requires the uninitialized upstream CUDA KernelBench
  submodule (`kernelbench.eval`); it failed with ModuleNotFoundError. It is
  recorded as an environment limitation, not claimed as a passing regression.
- Real inventory binding: 250 sources, 241 eligible, 9 excluded, no Torch import.
- `git diff --check` passes. No model API calls, dependency installs, commits or
  pushes were performed.

Artifacts: `/root/autodl-tmp/dyj-musa/results/kernelweaver-bridge-20261204`. `summary.json` records metrics and limitations,
`feedback-replay.json` records the real negative control feedback. Each direct
run preserves benchmark result/build/worker artifacts and KernelWeaver run.json.

The inherited metadata uses hardware_pending and device_identity=not_recorded
because no external device-identity attestation was supplied; these labels were
not silently promoted. The hardware observations above were directly verified
on the visible S4000 and remain separate from unit-test evidence.

Benchmark content pin: `24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f`.

## Next optimization experiment

The existing model workflow is still anchor constrained. The KB-MUSA prompt
requires preserving markers and signatures, and scaffold normalization restricts
changes outside anchor bodies. The initial scaffold deliberately raises until
replaced, so it is not a correct root baseline. These are framework constraints,
not requirements imposed by the benchmark, whose ModelNew submission accepts
whole candidate files.

Before adding memory, multi-model discussion, or tree-search policies, use a
small explicit full-candidate generation/feedback experiment to establish the
model's baseline compilation and correctness rates. Compare independent attempts
with serial feedback under the same task set, budget and prompt contract. Do not
infer that feedback improves outcomes from the transport checks performed here.

## Reproduce a direct evaluation without a model API

Run from this framework checkout. Choose a new output directory for each run.
The following pins describe the benchmark snapshot tested in this report;
source edits must be reviewed and repinned explicitly.

```bash
python -B stark_cli.py run-kb-musa \
  --kb-root /root/autodl-tmp/dyj-musa/KernelBench-MUSA \
  --reference-audit-manifest /root/autodl-tmp/dyj-musa/results/reference_full_20261129_210642/manifest.json \
  --expected-kb-source-sha256 24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f \
  --expected-audit-sha256 6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b \
  --expected-runner-sha256 b9921d0c01b0ee10d1b08dc6303eabf45d6f6092e7ef706fc58af50291caf927 \
  --expected-candidate-eval-sha256 0892f453d521d5be15c8612782b2d0c4ae29ef36941fa5ecd0eac8e9fb4d104e \
  --judge-python /root/miniconda3/bin/python \
  --level 2 --problem-id 12 \
  --candidate /root/autodl-tmp/dyj-musa/KernelBench-MUSA/examples/candidates/l2_p12_gemm_mul_leaky_relu.py \
  --cache-root /root/autodl-tmp/dyj-musa/cache/phase3_extensions \
  --output-dir /root/autodl-tmp/dyj-musa/results/kernelweaver-next-direct \
  --input-trials 2 --warmup 2 --repeats 3 --seed 11 --boundary-cases
```

## Source checkout activity observed at final verification

The source `/root/KernelWeaver-rw` changed after the initial copy: four files
(`scripts/musa_budget_ledger.py`, `src/cli.py`, `src/models.py`, and
`src/providers/openai_provider.py`) have modification time 2026-12-04 18:44:21
server time and differ from the copy manifest. The independent copy and source
have different filesystems/inodes with link counts of one. This task only wrote
inside the independent copy. Source updates were neither overwritten nor
silently imported. Review them separately before a future merge.
