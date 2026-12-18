# MUSA multi-model deliberation and phase-two search

This change ports two opt-in orchestration features from the MUSA framework
branch onto the full-source KernelBench-MUSA path. It does not enable memory or
Wiki, and does not alter the benchmark contract or judge.

## Multi-model deliberation

Enable with `--deliberation`. Three distinct model IDs are required; the
default is `gpt-6-astra,claude-opus-5,deepseek-v4-pro` and can be overridden
with `--deliberation-models`. Models use the configured OpenAI-compatible plan provider. If
`CLAUDE_BASE_URL` is set, Claude models instead use the native Messages
transport at that endpoint and `CLAUDE_API_KEY` (or the plan-provider key).
For native `claude-opus-5`, the deprecated temperature field is omitted. Each model proposes strategies in
parallel, then reviews the merged portfolio in parallel. The resulting
portfolio and per-model events are saved in `run.json` metadata and are passed
to plan/code/search prompts as advisory context.

For `--candidate-edit-mode full_source`, proposals use `focus_areas` and omit
anchor-only fields. Those areas are hypotheses; the model may still rewrite the
whole candidate. Anchor-mode runs retain the original anchor proposal schema.
Each deliberation phase has a finite deadline derived from the provider
timeout/retry settings. Failed or timed-out models are recorded, and the
remaining portfolio is used if it contains strategies.

## Phase-two rerooting

Enable with `--phase-two-split-attempts N`; it requires
`1 <= N < --max-attempts`. Phase one receives `N` search attempts. If it
produces a non-root candidate that passed official correctness, phase two starts
from that exact candidate and receives the remaining search budget. Full-source
mode is preserved across the transition. The phase-one result is saved under
`<output-dir>/phase1/run.json`; the top-level run records `phase_transition`
and the phase-one path.

If phase one has no new validated candidate, the remaining budget starts a
correctness search from the original scaffold. It never treats a failed kernel
as a validated seed. This is recorded as `restarted_no_validated_seed`; both
search results are saved, and the full requested budget remains available.

The KB-MUSA evaluator remains the single official judge adapter and accumulates
candidate attempt evidence across both phases. Root revalidation calls are
recorded separately from search-attempt budgets by the existing evaluator
metadata.

## Validation

CPU-only tests cover strategy merging, full-source prompts without anchor
metadata, CLI opt-in wiring, validated rerooting, phase-one artifact saving,
the real provider text adapter, explicit native Claude routing,
and the no-seed/full-budget path. Real API and hardware evidence is recorded
separately in the dated experiment results. The default behavior remains unchanged when both options
are omitted.
