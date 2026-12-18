---
id: musa-separate-compilation
title: Separate host binding, device launch and C++ linkage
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
- sdk31-compiler
- torch13-build
tags:
- musa
- compile
- link
- binding
- undefined symbol
- extension
operator_families: []
priority: 60
applicability:
- 'Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.'
verification: source_verified_and_bounded_device_check
optimization_validation: not_measured
evidence_files:
- evidence/batch2/api_probe.py
- evidence/batch2/api_probe.json
- evidence/batch2/api_build.log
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

With the benchmark's ordinary build, candidate_binding.cpp is compiled as host C++ and candidate_device.mu by MCC. Put __global__ definitions and <<<grid, block, shared_bytes, stream>>> launch expressions in the .mu translation unit. A host .cpp can call an ordinary wrapper declared there; ordinary g++ does not parse kernel-launch syntax.

The wrapper declaration and definition must agree on name, namespace, parameter types and linkage. Do not declare extern "C" on one side only; do not hide the cross-file definition with static or an anonymous namespace. Bind the exported wrapper with PYBIND11_MODULE(TORCH_EXTENSION_NAME, ...).

The attached test compiles the binding with c++ and the device implementation with MCC, links one extension, and executes it. force_mcc is a separate supported host-build option, not a reason to silently change the benchmark build contract. All candidate code remains editable.
