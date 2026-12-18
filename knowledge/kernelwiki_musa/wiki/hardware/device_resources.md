---
id: musa-device-resources
title: MUSA device and kernel resource limits
type: hardware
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
- sdk31-types
- sdk31-runtime
- s4000-runtime-observation
tags:
- musa
- hardware
- resource
- launch
- shared memory
operator_families: []
priority: 60
applicability:
- MTT S4000 / mp22 with MUSA SDK 3.1.0 and torch_musa 1.3.0; recheck other stacks.
verification: source_verified_and_runtime_observed
optimization_validation: not_measured
advice: []
acceptance:
- Candidate compilation and correctness still require evaluator validation.
evidence_files:
- evidence/musa_wiki_probe.mu
- evidence/wiki_probe_result.json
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

Read device limits using musaGetDeviceProperties and inspect per-kernel resource attributes before choosing launch geometry. A legal device-level thread count does not guarantee that a kernel's register/shared-memory requirements fit.

In the recorded S4000 / SDK 3.1.0 environment, the runtime reported maxThreadsPerBlock=1024 and sharedMemPerBlock=73728 bytes (72 KiB). These are version-scoped observations, not tuning targets or guarantees for other devices. A 256-thread shared-memory reduction compiled and ran in the accompanying check.

This corpus makes no recommendation based on warpSize, shuffle width, memory bus width, register-count interpretation, or maximum resident blocks. Those interpretations remain unresolved.
