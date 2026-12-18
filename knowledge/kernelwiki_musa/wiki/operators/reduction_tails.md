---
id: musa-reduction-tails
title: Safe tails for a shared-memory sum reduction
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
- sdk43-block-sync
tags:
- musa
- sum
- reduction
- tail
- bounds
operator_families:
- reduction
priority: 60
applicability:
- MTT S4000 / mp22 with MUSA SDK 3.1.0 and torch_musa 1.3.0; recheck other stacks.
verification: derived_and_bounded_device_check_with_extension_smoke_check
optimization_validation: not_measured
advice: []
acceptance:
- Candidate compilation and correctness still require evaluator validation.
evidence_files:
- evidence/musa_wiki_probe.mu
- evidence/wiki_probe_result.json
- evidence/verify_musa_wiki_runtime.py
- evidence/wiki_runtime_validation.json
- evidence/wiki_runtime_build.log
- evidence/review/review_results.json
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

Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, torch_musa 1.3.0+81caf0a.

Derived implementation pattern for sum: threads without a valid input element load the additive identity zero into their shared-memory slot, while all block threads still participate in required barriers. Guard each global-memory access, not only the final store.

If a later block-wide barrier is required, an out-of-range thread must not independently skip that collective. The exact control flow must be reviewed; this is not a ban on all early returns.

A 256-thread integer sum was checked for lengths 1,31,32,33,127,128,129,255,256,257,513,1025 on S4000/SDK 3.1.0. A separate FP32 row-sum extension passed 14 small cases, including empty sizes and tails, on a nondefault PyTorch stream (atol=2e-5, rtol=1e-5). Other block sizes, long reductions and other dtypes were not tested. Zero is not a universal identity for max/min/product. This pattern does not require a fixed block size in generated kernels.
