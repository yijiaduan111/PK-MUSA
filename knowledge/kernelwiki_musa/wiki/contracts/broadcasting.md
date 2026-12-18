---
id: musa-broadcasting
title: Broadcast from trailing dimensions, not channel-name guesses
type: contract
status: draft
knowledge_scope: version_scoped_vendor
origin: curated_vendor_sources
confidence: source-reported
reproducibility: bounded_device_check
architectures:
- mp22
backends:
- musa
sources:
- torch22-broadcast
tags:
- musa
- broadcast
- bias
- shape
- stride
- convolution
operator_families: []
priority: 60
applicability:
- 'Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.'
verification: source_verified_and_bounded_device_check
optimization_validation: not_measured
evidence_files:
- evidence/batch2/semantics_profiler_probe.py
- evidence/batch2/semantics_profiler.json
- evidence/review/review_results.json
advice: []
acceptance:
- Preserve reference semantics; validate the actual candidate.
review_date: '2026-12-13'
content_review: verified_within_documented_scope
verified_environment:
  device: MTT S4000
  architecture: mp22
  compiler_target: mp_22
  sdk: 3.1.0
  driver: 2.7.0
  torch: 2.2.0
  torch_musa: 1.3.0+81caf0a
---

Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.

Align dimensions from the right: each pair must be equal, one, or absent. A shape (C,) aligns with the last axis; it does not automatically mean the channel axis of NCHW data.

For x shaped (N,C,H,W), per-channel bias normally needs an explicitly compatible shape such as (1,C,1,1) or (C,1,1), according to the reference. A flat (C,) can fail when C != W, or silently affect the wrong axis when C == W.

Index broadcast inputs using their aligned sizes/strides, using coordinate zero for dimensions of size one. Equal numel is not sufficient to justify equal indexing or reshaping. Derive the operation's boundary from actual Model.forward and arguments.

CPU and MUSA checks confirmed (2,3,4,5)+(3,1,1), and rejection of (2,3,4,5)+(3,). These examples explain semantics; they do not impose a fixed NCHW layout on all tasks.
