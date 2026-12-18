---
id: musa-device-guard
title: Preserve device selection with MUSA guards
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
- torch13-guard
- torch13-stream
tags:
- musa
- device
- guard
- runtime
- is_musa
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

torch_musa/csrc/core/MUSAGuard.h provides c10::musa::MUSAGuard(DeviceIndex) and MUSAGuard(Device), plus optional and stream guard variants. Select the input tensor's device before allocating/launching device work and obtaining its current stream; do not silently assume device 0.

A device guard and a stream guard have distinct roles. MUSAStreamGuard manages both device and stream state and restores the previous state. Directly calling setCurrentMUSAStream changes the current stream of that stream's device, not the host thread's current device.

Do not infer that C++ x.is_musa() exists from Python's x.is_musa attribute. In this installed C++ Tensor API, the following device check compiled and rejected a CPU tensor in the accompanying test (kMUSA is exposed by the headers above):

TORCH_CHECK(x.device().type() == c10::musa::kMUSA, "expected MUSA tensor");

Multiple tensor inputs must satisfy the operation's device contract. Guards do not validate dtype, shape or indexing.
