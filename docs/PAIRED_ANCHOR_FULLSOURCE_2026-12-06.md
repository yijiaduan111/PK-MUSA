# Paired anchor vs full-source experiment (2026-12-06)

## Question
For four additional supported L1/L2 tasks, does allowing the model to rewrite the
complete candidate change compilation, correctness, or best correct speedup compared
with the current anchor-constrained workflow?

## Fixed task sample

| Level/task | Operation pattern | Estimated main input size | Reason for inclusion |
|---|---|---:|---|
| L1/P40 | LayerNorm | 268 MiB | Normalization over a multidimensional normalized shape |
| L1/P88 | minGPT GELU | 268 MiB | Pointwise nonlinear formula with explicit math |
| L2/P37 | Matmul + Swish + bias + GroupNorm | 134 MiB input; about 536 MiB output | Matrix-library path plus multi-stage fused epilogue |
| L2/P76 | Gemm + bias + ReLU | 32 MiB input; about 128 MiB output plus 256 MiB weight | Simpler fused GEMM reference point |

All four were checked as `supported` in the frozen MUSA reference audit and built
through the real source inventory. P19 and P12 remain historical context, yielding
six tasks in the combined descriptive view. They are not rerun in this campaign.
L3 remains out of scope.

## Paired protocol

- Each new task runs in both `anchors` and `full_source` modes, up to five framework
  iterations per mode, with a separately recorded failing root scaffold.
- Modes are paired per task; run order is counterbalanced across the sample.
- Model: gpt-6-sol for all roles; same API endpoint for all eight runs.
- Search: STARK quick profile; memory, Wiki, and local tuning disabled.
- Judge: official KernelBench-MUSA CLI; two input trials, two warmups, three Event
  repeats, seed 7, atol/rtol 1e-3, task boundary cases enabled.
- One idle MTT S4000; eight task/mode runs are sequential and isolated by output/cache.
- The benchmark content hash and audit manifest are verified before provider use.

The benchmark contract, reference semantics, scaffold and search algorithm are the
same across modes. Only the candidate edit policy differs. `anchors` retains the
normalization/frozen-scaffold path; `full_source` passes the complete model response
to the benchmark unchanged.

## Analysis

Primary comparison uses the four newly paired tasks: task-level compile/correct and
Success@5/Fast1@5, candidate-level compile/correct rates, best correct speedups,
first correct attempt and per-task trajectories. P19/P12 are shown separately as
historical context; their earlier anchor and full-source runs used different dates
and API hostnames and are not mixed into the primary paired estimate.

A correct candidate is only credited when the official evaluator reports compiled,
loaded, correct, and called the declared custom operation. Speedup below 1.0 is slower
than Torch-MUSA. Missing run records or provider errors are reported separately.

## Status

The task sample and source/audit pins were validated. The paired runner and report
scripts passed syntax checks, and the 192-test KernelBench-MUSA adapter/evaluator
suite passed. The S4000 was idle at the launch check. The paired hardware campaign started after a successful API preflight. The
current run is L1/P40 in anchor mode. Status and outputs are under
`../results/paired-anchor-fullsource-20261206/`.
