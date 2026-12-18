---
id: musa-host-half
title: Host compilation of MUSA half types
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
- torch13-utils
- torch13-build
tags:
- musa
- half
- compile
- extension
- dtype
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

The torch_musa 1.3.0 extension documentation identifies a specific build issue: host .cpp code that includes MUSA half types from musa_fp16.h can fail with the ordinary C++ compiler because the required compiler macros differ from CUDA.

Its documented solution is the force_mcc sentinel in extra_compile_args['cxx']; BuildExtension removes that sentinel and compiles the host source using MCC. This is a torch_musa extension-helper option, not a generic g++ or MCC command-line flag.

Apply only when the build path uses that helper and the host source actually needs these types. It does not justify deleting half support, changing tensor dtype, or altering the benchmark build contract. Device arithmetic support must still be checked independently.
