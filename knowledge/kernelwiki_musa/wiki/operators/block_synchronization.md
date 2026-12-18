---
id: musa-block-synchronization
title: Block synchronization and shared-memory communication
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
- sdk43-block-sync
tags:
- musa
- sum
- reduction
- softmax
- shared memory
- synchronization
operator_families:
- reduction
- softmax
- layernorm
- groupnorm
- rmsnorm
- matmul
- convolution
- scan
priority: 60
applicability:
- MTT S4000 / mp22 with MUSA SDK 3.1.0 and torch_musa 1.3.0; recheck other stacks.
verification: source_verified_and_bounded_device_check_with_extension_smoke_check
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

__syncthreads() coordinates threads within a block and makes preceding global/shared-memory accesses visible as described by the vendor's block-synchronization documentation. If a barrier is inside conditional control flow, participation must be consistent across the block; divergent participation can hang or produce unintended behavior.

For shared-memory producer/consumer code, place synchronization according to the dependency: producers finish before consumers read, and consumers finish before storage is overwritten. A block barrier does not coordinate independent blocks.

Only these block-synchronization semantics are admitted from SDK 4.3.x documentation. No shuffle or warp-mask rule is inferred. Integer and FP32 reductions using full-block barriers were checked on SDK 3.1.0; this does not validate arbitrary barriers or kernels.
