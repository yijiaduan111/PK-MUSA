---
id: musa-compiler
title: MUSA extension compilation and target selection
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
- torch13-utils
tags:
- musa
- compile
- extension
- mcc
- build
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

MCC 3.1.0 documents mp_22 as a target and accepts --offload-arch=mp_22. Follow the benchmark build/submission contract and use MUSA-supported compiler options.

For torch_musa 1.3.0 MUSAExtension, extra_compile_args uses cxx for host options and mcc for device compiler options; the matching BuildExtension comes from torch_musa.utils.musa_extension. The extension helper supplies include/library paths and target options.

MCC has an explicit CUDA-wrapper mode. Its existence is not evidence that arbitrary CUDA libraries, inline PTX, intrinsics, or architecture assumptions work on MUSA. No editing region is frozen by this page.
