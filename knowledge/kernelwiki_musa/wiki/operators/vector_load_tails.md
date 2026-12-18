---
id: musa-vector-load-tails
title: Vector loads require pointer alignment and scalar tails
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
- torch22-views
- torch22-expand
tags:
- musa
- vectorization
- float4
- alignment
- tail
- memory
- elementwise
operator_families: []
priority: 60
applicability:
- 'Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.'
verification: source_verified_and_bounded_device_check
optimization_validation: not_measured
evidence_files:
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

A float4 access covers four float elements. Before using it, check actual pointer alignment and that all four elements are valid. Alignment of the underlying allocation alone is insufficient: a contiguous subview can start at an offset address.

The attached copy test chooses the vector path only when input and output addresses satisfy alignof(float4). It handles floor(n/4) complete packs and copies the remaining elements scalarly; an offset by one float selects the scalar path.

All 12 cases passed: lengths 1,3,4,5,257,1025 with aligned and one-float-offset pointers. This supports that bounded pattern, not arbitrary reinterpret casts or a speedup claim. Expanded zero-stride and non-contiguous tensors need different indexing.

Coalescing, wider accesses and fewer instructions are optimization hypotheses. Compare end-to-end timings after proving equal outputs; wider loads are not automatically faster.
