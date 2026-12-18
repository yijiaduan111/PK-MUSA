---
id: musa-strides-views
title: Views, zero strides and contiguous-copy costs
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
- torch22-views
- torch22-expand
- torch22-dataptr
tags:
- musa
- stride
- view
- contiguous
- expand
- layout
- alignment
operator_families: []
priority: 60
applicability:
- 'Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.'
verification: source_verified_and_bounded_device_check
optimization_validation: not_measured
evidence_files:
- evidence/batch2/semantics_profiler_probe.py
- evidence/batch2/semantics_profiler.json
- evidence/batch2/memory_probe.mu
- evidence/batch2/device_probes.json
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

A tensor view can share storage without retaining contiguous layout. transpose/permute change index-to-address mapping; expand can use stride zero without copying repeated values. Tensor rank, sizes, strides and dtype together determine device addressing.

Use stride-aware indexing when views are supported, or explicitly materialize a contiguous tensor when the benchmark contract allows it. Include that copy in runtime measurements. Do not reinterpret a non-contiguous tensor as flat contiguous data just because numel matches.

A tensor's data_ptr points to its first logical element. Do not add storage_offset again when indexing from that pointer. Subviews may also change alignment even when they are contiguous.

CPU/MUSA tests checked a transpose with stride (60,1,5,20) and an expanded tensor with stride (0,1,0,0). The vector-copy probe separately checks an offset pointer. These are examples, not universal stride values.
