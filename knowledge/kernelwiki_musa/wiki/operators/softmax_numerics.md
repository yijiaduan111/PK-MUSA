---
id: musa-softmax-numerics
title: Stable finite-input softmax and non-finite cases
type: kernel
status: draft
knowledge_scope: version_scoped_vendor
origin: curated_vendor_sources
confidence: inferred
reproducibility: bounded_device_check
architectures:
- mp22
backends:
- musa
sources:
- torch22-softmax
- torch22-numerics
- sdk31-math-constants
tags:
- musa
- softmax
- exp
- nan
- infinity
- reduction
operator_families:
- softmax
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

For finite inputs, a usual stable softmax computes m=max(x), e=exp(x-m), then e/sum(e) along the specified axis. Preserve the axis and output dtype. For low-precision storage, justify the accumulation type explicitly.

Subtracting the maximum avoids overflow for large finite values. It does not resolve every non-finite case: for a row of only -inf, x-max(x) contains NaN. The tested CPU and MUSA references return NaNs for [-inf,-inf]. Replacing these with zeros changes the reference behavior.

The attached checks compare reference outputs for [1000,1001,999] and the all-negative-infinity case on CPU/MUSA. They do not constitute a verified custom softmax implementation or cover every NaN/+inf combination. Validate masked, zero-length and extreme rows as required by the actual task.
