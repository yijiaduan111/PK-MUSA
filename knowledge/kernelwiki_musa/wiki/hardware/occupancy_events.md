---
id: musa-occupancy-events
title: Query occupancy and measure with MUSA events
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
- sdk31-occupancy
- sdk31-events
- sdk31-types
tags:
- musa
- occupancy
- event
- timing
- profiling
- resource
- block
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

musaFuncGetAttributes reports per-kernel resource information. musaOccupancyMaxActiveBlocksPerMultiprocessor accepts the actual kernel, block size and dynamic shared bytes. musaOccupancyMaxPotentialBlockSize gives an occupancy-oriented suggestion, not a measured best launch configuration.

Both occupancy queries returned success for the attached copy kernel on S4000. Their returned values are specific to that compiled kernel and stack; do not store its suggested block size as a universal default.

For device elapsed time, record start and stop MUSA events on the stream containing the measured launches, synchronize the stop event, then call musaEventElapsedTime (milliseconds). Warm up first, repeat measurements, and decide explicitly whether allocation/copies belong to the benchmark scope.

The event test recorded 20 launches and obtained a positive interval. That interval is a timing API check, not a benchmark result or proof of optimal occupancy. Retain the official evaluator for reported speedup.
