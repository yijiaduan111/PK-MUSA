---
id: musa-launch-errors
title: Distinguish MUSA launch errors from asynchronous execution errors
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
- sdk31-runtime
tags:
- musa
- error
- launch
- runtime
- synchronize
operator_families: []
priority: 60
applicability:
- MTT S4000 / mp22 with MUSA SDK 3.1.0 and torch_musa 1.3.0; recheck other stacks.
verification: source_verified_with_extension_smoke_check
optimization_validation: not_measured
advice: []
acceptance:
- Candidate compilation and correctness still require evaluator validation.
evidence_files:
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

musaGetLastError reads the last runtime error on the calling host thread and resets it to musaSuccess. musaPeekAtLastError reads without resetting. Check errors instead of clearing them merely to continue.

Kernel execution is asynchronous. A successful launch-error check is not proof that the kernel finished correctly. musaStreamSynchronize waits for prior work on the specified stream and can report execution errors. Keep synchronization required for diagnostics/evaluation separate from unnecessary synchronization in the optimized operation.

Correctness requires checking computed outputs as well as runtime status. None of these calls validates numerical results.
