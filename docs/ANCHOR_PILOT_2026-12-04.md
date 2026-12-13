# Anchor-constrained KernelWeaver MUSA pilot

Date: 2026-12-04 (server local time). Framework: KernelWeaver-MUSA branch
`musa-framework-development`; the current anchor scaffold and normalization
policy were left unchanged. Benchmark: independent KernelBench-MUSA source
snapshot `24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f`. Hardware: one MTT S4000; post-run GPU
process check was empty.

## Question and scope

This pilot asked whether the existing anchor-restricted STARK workflow can
produce executable, correct candidates for representative elementwise and GEMM
fused tasks, and what its speedup trajectory looks like. It did not compare
against an unconstrained full-file workflow, so it cannot establish a causal
performance loss from anchors.

All model roles used `gpt-6-sol`, reasoning effort low, max_tokens 16384,
plan/code/debug temperatures 0.7/0.2/0.1. The selected quick profile disabled
memory, Wiki and local tuning. Each task had up to five existing framework
iterations, two official input trials, two warmups, three Event repeats per
trial, seed 7, atol/rtol 1e-3, and task boundary cases. The fail-closed initial
scaffold was evaluated as the root baseline and is excluded from candidate
success-rate denominators. A provider failure can consume one framework
iteration without returning a candidate.

The endpoint connectivity probe returned a successful gpt-6-sol response. The
longer generation calls were intermittent: 27 HTTP attempts produced 19
responses and 8 transport errors, followed by the provider's configured retries.
Successful responses reported 84,537 input and 26,700 output tokens; failed
requests supplied no usage, so those token/cost amounts are unknown. The API
key was read from a mode-0600 temporary file and that file was unlinked before
the probe/run. Authorization headers were never copied to request artifacts,
and the benchmark child environment strips credential-like variables. No key
is included in this report.

## Candidate results

| Task | Framework attempts | Candidate files | Compile/correct | Candidate speedups | Best | Faster than reference |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| L1/P19 ReLU | 5 | 4 | 4/4 | 0.746, 0.760, 0.934, 0.938x | 0.938x | 0/4 |
| L2/P12 Gemm + Multiply + LeakyReLU | 5 | 5 | 5/5 | 0.106, 0.110, 0.118, 0.203, 0.285x | 0.285x | 0/5 |

At the task level, compile rate was 2/2, correct rate and Success@5 were 2/2,
and Fast1@5 was 0/2. Across the nine generated candidates, compile and
correctness were both 9/9. Geomean of per-task best correct speedup was
0.517x. This is a two-task pilot, not a
population estimate.

The P19 reference median across candidate runs was 18.074 ms; the best
candidate median was 19.307 ms. P12 reference median was 11.861 ms; the best
candidate median was 41.494 ms. Every candidate selected for correctness passed
its boundary profile. Root scaffold placeholder failures are reported in the
run tree but are excluded from the nine generated-candidate denominator.

## What the anchor policy did in this run

The public signatures and outer class structure remained fixed. KernelWeaver's
full-source normalization accepts the model response but keeps changes only in
the marked region bodies. This left the models substantial implementation
freedom:

- P19's first candidate changed `musa_cpp` and `musa_device`; later candidates
  rewrote `musa_device` while retaining the host/binding interface.
- P12 candidates changed `musa_cpp`, `musa_device`, `forward_body` and, in an
  early candidate, `musa_functions` together. Later iterations concentrated on
  the device kernel.
- All nine emitted candidates compiled and passed correctness. The anchors
  therefore did not block basic ABI construction or the P12 multi-region edits
  in this sample.
- No candidate exceeded its Torch-MUSA reference. P12 kernels used shared-memory
  scalar multiply-accumulate tiling and synchronization; source inspection found
  no MUSA matrix/MMA intrinsic. The large GEMM gap is evidence that selecting a
  correct scalar tiled kernel is not enough to approach the vendor GEMM path.

This does not prove the anchor policy is harmless. It freezes code outside the
regions, constrains the planning agent to named edit targets, and provides no
unconstrained control. The measured bottleneck is currently performance,
especially L2/P12, rather than initial compile or correctness for these two
tasks. The next causal test should compare the same tasks and budget under a
full-file-generation condition while keeping model, prompt content, benchmark,
correctness policy, and runtime settings fixed.

## API behavior and artifacts

P19 had 15 transport attempts (9 responses, 6 errors); P12 had 12 (10 responses,
2 errors). Some retries took several minutes, accounting for most of the
approximately 59-minute total runtime. Missing usage on failed calls prevents an
exact API cost calculation.

Full prompts/responses (without auth headers), generated candidate files,
per-attempt judge results and logs, `run.json`, token events, API probe, and
source snapshot are under `/root/autodl-tmp/dyj-musa/results/anchor-pilot-20261204/`.
Machine-readable aggregate: `analysis.json`. Framework source archive SHA-256:
`55de54c4826aebb0ceca51c04b719affdc620db3104f190cfe96c7e633deb895`. The benchmark remains untouched. No commit/push was made.
