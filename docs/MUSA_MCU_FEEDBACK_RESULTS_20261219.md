# MCU Hardware Feedback Pilot Results

## Summary

This pilot tested whether MCU measurements from a validated MUSA candidate could reach the next planning request and provide useful optimization evidence. It used two tasks from the earlier Wiki experiment, L1/P18 and L2/P54. Each search generated five candidates in a three-attempt first phase and a two-attempt second phase. The Wiki-only arm disabled profiling. The treatment arm kept the same Wiki and deliberation inputs and enabled MCU profiling.

The migrated S4000 ran the full candidate path. Candidates were built, loaded, checked for correctness, and timed by the benchmark using MUSA Event. MCU output was sent through the existing hardware-feedback field in later planning requests. A frozen follow-up completed after the initial pilot, because parser changes had reached the live snapshot while the pilot was already running.

The follow-up provides positive but preliminary evidence. Both tasks were solved in both arms. Wiki+MCU had a higher best Event speedup on both selected tasks. The sample is too small to attribute that difference to profiling with confidence. The trajectory shows that measured bottlenecks affected later plans, including one useful epilogue optimization and one unsuccessful layout-conversion hypothesis.

## Experiment design

| Setting | Value |
|---|---|
| Device | One MTT S4000, 48 GB, `mp_22` |
| Driver and SDK | 5.2.0-server and MUSA SDK 5.2.0 |
| PyTorch and torch_musa | 2.11.0.post1 |
| Profiler | Moore Perf Compute 1.3.1, local unpack only |
| Tasks | L1/P18 and L2/P54 |
| Model | `gpt-6-astra` |
| Candidate editing | Full source |
| Search budget | Five generated candidates per task, split 3+2 |
| Other shared inputs | Wiki enabled, prior task deliberation portfolio reused, long-term memory disabled |
| Official judge | Two input trials, two warmups, five timing repeats, `atol=rtol=1e-3` |
| Execution | Sequential on one device, after checking that it was idle |

The initial pilot used four searches, or 20 generated candidate attempts. A second, frozen Wiki+MCU follow-up added two searches and ten further candidate attempts. These follow-up attempts are reported separately from the pilot budget.

## Task-level results

Best speedups use official benchmark Event timing. MCU duration never replaces the benchmark score.

| Arm | L1/P18 | L2/P54 | Compile rate | Correct rate | Fast1@5 | Geometric mean speedup |
|---|---:|---:|---:|---:|---:|---:|
| Wiki-only control | 0.999× | 1.076× | 2/2 | 2/2 | 1/2 | 1.037× |
| Wiki+MCU initial pilot | 0.995× | 1.210× | 2/2 | 2/2 | 1/2 | 1.097× |
| Wiki+MCU frozen follow-up | 1.158× | 1.206× | 2/2 | 2/2 | 2/2 | 1.182× |

Candidate-level counts were 10 compiled and 10 correct in the Wiki-only control, 10 compiled and 9 correct in the initial pilot, and 10 compiled and 10 correct in the frozen follow-up. P18's initial treatment search had one runtime-failing candidate, while still finding four correct candidates.

Against this one Wiki-only search per task, the frozen follow-up's geometric mean was about 14% higher. Per-task best speedup was about 16% higher on P18 and 12% higher on P54. These are descriptive differences from single searches. They do not establish a causal or statistically reliable gain.

The earlier Wiki experiment reported 1.248× for P18 and 1.236× for P54. Those runs used another server and software state. They are useful context only and are not a matched control.

## Did hardware evidence reach the model?

Yes. The frozen-run request records contain `hardware_feedback`, including the observed candidate hash, profiler scope, launch list, and counters. The plan replies then refer to measurements from those requests.

### L1/P18

The matching-code MCU profile contained one vendor GEMM launch. It measured about 9.18 ms, 95.3% reported compute throughput, and 8.2% memory-pipe throughput. The next plan explicitly treated the GEMM as already compute-heavy and focused its proposal on GEMM orientation. The search briefly generated a much slower custom GEMM, then returned to a vendor GEMM path. Its best candidate reached 1.158× the official reference in the frozen follow-up.

This trace confirms delivery and interpretation of the feedback. It does not show that MCU alone caused the final improvement. Some proposals were slower, so candidate evaluation remained essential.

### L2/P54

The first usable profile covered five launches. A custom epilogue accounted for about 121 ms, or 83.3% of the approximately 145 ms profiled forward. The plan proposed removing the expensive general-broadcast indexing and extra output pass. A later specialized epilogue candidate reduced measured Event time from about 145 ms to 76.9 ms within that search. It remained slower than the reference.

A later profile of a faster candidate measured about 27.5 ms across five launches. It attributed roughly 40.1% to convolution, 36.7% to a library output transpose, and 11.8% to the custom epilogue. A subsequent plan proposed a channels-last path to remove the transpose. That candidate regressed to about 77.5 ms. The feedback exposed a plausible target, while the resulting hypothesis still required benchmarking and was rejected by the score.

## Migration and validation findings

- The new server could build and load candidate extensions, execute them through the official evaluator, check correctness, and report Event timings.
- MCU replay ran the exact hash-checked candidate build in a separate process. It checked replay correctness and custom-op invocation before creating feedback.
- A Torch-MUSA update had removed the private `_get_musa_arch` helper used by the benchmark builder. The builder was adapted to the public `torch.musa.get_device_capability(0)` API. The new server then rebuilt and evaluated a historical P18 candidate successfully.
- MCU's default 1 MiB trace buffer overflowed on a longer forward. The working command uses a 16 MiB buffer and a 1000 sampling interval. MCU could return exit code zero while reporting errors, so the adapter validates the report and error text.
- Some S4000 L1 hit-rate values were negative. The final parser rejects invalid core counters while omitting invalid optional percentage counters. A core counter or replay failure still makes the profile unavailable.
- On P54's phase-two root, MCU exceeded its 240-second limit. The search continued and successfully profiled a validated child instead.
- Two new-server task audits passed. The loader also requires a full 250-task inventory, so the experiment retained historical audit entries for other tasks and labeled their provenance. This is not a new-server full-benchmark audit.
- The evaluator's run footer still says `hardware_pending=true` and `device_identity=not_recorded`. Server-side device snapshots show the S4000 and candidate workers, but evaluator metadata should be improved before treating run provenance as complete.

## Pilot integrity note

The initial pilot's framework snapshot was edited while searches were in progress. In particular, the live snapshot's `src/core/workflow.py` and `src/evaluation/musa_profile.py` no longer matched their initial hashes. A running Python process can keep earlier imports in memory, so the initial pilot is not a fully frozen ablation. Its raw results and original manifest remain preserved. P54 pilot profiles were rejected by the earlier parser and were not sent to the model. Offline parsing of those reports is diagnostic evidence only.

The follow-up ran from a separate snapshot with an unchanged file manifest. It tested the corrected parser and failed-root retry behavior. The added unit test and MUSA-specific tests passed. The framework regression run completed with 412 passed, 2 skipped, and 2 deselected. The CUDA-dependent `test_safe_compare.py` file was excluded because its dependency was unavailable in the independent MUSA benchmark environment. Two existing tests were deselected because they require the absent old KernelBench evaluation module and internal CUDA references.

## Conclusion

The new-server MUSA build/evaluation path works, and MCU measurements can reach the planning model with enough context to produce evidence-based proposals. P54 demonstrates both sides of hardware feedback. A measured epilogue bottleneck led to a faster candidate, while a layout hypothesis based on a later profile regressed. P18 shows the planner recognizing a compute-heavy vendor kernel, although the resulting search did not establish a repeatable feedback gain.

The observed speedups are promising for a pilot but are not enough to claim that MCU feedback improves search outcomes in general. The next evaluation should use several matched tasks, multiple independent searches per arm, frozen source snapshots, randomized arm order, and repeated final measurements of the best candidates. Evaluator metadata should also record device identity directly.

## Artifacts

The full server-side records are stored under `/root/autodl-tmp/experiments/mcu-wiki-20261219` and `/root/autodl-tmp/experiments/mcu-wiki-20261219-frozen`. These include candidate sources, judge invocations, full MCU logs and reports, requests and responses, run JSON, snapshot manifests, and the comparison report. The request records used for this analysis contain no authentication headers.
