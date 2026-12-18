---
id: musa-current-stream
title: Launch on the current PyTorch MUSA stream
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
- torch13-stream
tags:
- musa
- stream
- runtime
- launch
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

The torch_musa 1.3.0 interface is c10::musa::getCurrentMUSAStream(DeviceIndex device_index = -1), declared in torch_musa/csrc/core/MUSAStream.h. MUSAStream converts to musaStream_t or exposes stream().

The current stream can differ from getDefaultMUSAStream after a stream guard or stream change. For a custom operation, obtain the current stream for the input's device and pass it as the fourth launch-configuration argument. Omitting the stream selects default-stream behavior and does not automatically preserve the caller's current-stream dependencies.

This is an ordering requirement, not a request to synchronize the entire device after each launch. Additional streams require explicit dependency and allocation-lifetime management.
