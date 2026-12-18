---
id: musa-reduction-contract
title: Reduction axes, output shape and dtype
type: kernel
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
- torch22-sum
- torch22-numerics
tags:
- musa
- reduction
- sum
- shape
- dtype
- keepdim
- tail
operator_families:
- reduction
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

Resolve all reduction axes and keepdim from the reference before writing a kernel. keepdim retains reduced axes with size one; otherwise those axes disappear. Do not assume the output has the input shape or dtype.

In the tested stack, torch.sum on int32 input without an explicit dtype returned int64. An explicit sum dtype casts the input before reduction. Match that contract separately from the internal accumulation type.

For tails, the identity depends on the operation: zero for sum, one for product, and appropriate extrema for min/max. NaN handling and tie/index rules require the reference's semantics. Never reuse sum's zero-filled tail blindly for another reduction.

CPU and MUSA tests reduced shape (2,3,4,5) over axes (1,3) with keepdim=True to (2,1,4,1), and checked int32 sum promotion. Floating accumulation order and long-reduction error still require candidate-level tests.
