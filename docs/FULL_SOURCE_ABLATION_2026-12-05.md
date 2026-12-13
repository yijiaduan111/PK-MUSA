# Full-source editing ablation ? 2026-12-05

## Question
Does removing framework region-edit restrictions improve MUSA candidate compilation,
correctness or performance compared with the 2026-12-04 anchor pilot?

## Controlled configuration

- Tasks: L1/P19 ReLU; L2/P12 GEMM + Multiply + LeakyReLU.
- Five framework iterations per task; separately evaluated failing scaffold root is excluded.
- All roles: gpt-6-sol, https://www.hejuapi.com/v1, reasoning_effort=low, max_tokens=16384.
- Temperatures: plan 0.7, code 0.2, debug 0.1.
- Same STARK tree selection, plan/code/debug roles, initial scaffold, semantics and hardware stack.
- Memory, Wiki, local tuning: disabled, as in the historical quick profile.
- Judge: two input trials, two warmups, three MUSA Event repeats per trial, seed 7,
  atol=rtol=0.001, task boundary cases enabled; one idle S4000, tasks sequential.
- Same benchmark content pin:
  24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f.

## Intervention

Use `run-kb-musa --candidate-edit-mode full_source`.
The planner describes a whole-module strategy rather than anchor edits. Code/debug
can rewrite the complete Python candidate, state representation, extension bindings,
host launch and device code. Anchor comments may be removed; no region validation,
scaffold restoration or source normalization is applied before the benchmark judge.
Region-edit hints are omitted from full-source request metadata.
The benchmark submission contract, source checks, isolated judge, precision,
custom-op checks and official semantics are unchanged. This does not bypass the judge.
The default edit mode remains `anchors`; other backend paths keep their prior policy.

## Evidence and interpretation

Historical control: ../results/anchor-pilot-20261204/.
New artifacts: ../results/full-source-ablation-20261205/.
Pre-change source backup: ../sources/full-source-ablation-before-20261205/.
Every request, response, candidate, judge report, run tree and framework source snapshot
is retained without authorization headers. Credentials are removed before launch.

Compare task-level compile/correct/Success@5/Fast1@5, per-task best correct speedup,
first-correct attempt, refine gain, failures and model usage. Exclude root scaffolds.
Candidate-level rates and raw-response-to-evaluated-source equality are diagnostics.
Report maximum correct speedup and the framework-selected candidate separately, because
the unchanged ranking uses runtime and tie handling, not maximum measured speedup.

This is a historical two-task pilot, not a simultaneous randomized A/B experiment;
model sampling, API behavior and hardware timing can vary. The runtime seed does not
make model responses deterministic. One run cannot establish broad causal benefit.

## Status: completed, verified 2026-12-06

The API preflight at https://ai.hejuapi.com/v1 succeeded. Both tasks finished all
five framework iterations, using gpt-6-sol. Earlier preflight failures at the
www endpoint did not generate candidates and are not part of the measured run.

All ten generated full-source responses removed the anchor markers and match
the evaluated source after fence/whitespace stripping. All ten passed candidate
static parsing; eight compiled and seven were correct. Both tasks were solved;
neither produced a candidate faster than its reference. P19 best correct speedup
was 0.967504x; P12 was 0.925521x. Per-task best-correct geomean was 0.946280x,
versus 0.517108x for the two-task historical anchor control.

P12 improved through at::mm plus a custom MUSA epilogue, not a handwritten MMA
kernel. This implementation could fit the old anchor regions, so its appearance
alone does not prove that the region gate blocked it. The comparison also changes
the API hostname and is a single historical sample rather than a repeated A/B test.

Detailed verified results, source checks, candidate trajectories and limitations:
`../results/full-source-ablation-20261205/verified-report.md` and
`../results/full-source-ablation-20261205/verified-comparison.json` (paths relative
to the dyj-musa workspace, not this docs directory).
