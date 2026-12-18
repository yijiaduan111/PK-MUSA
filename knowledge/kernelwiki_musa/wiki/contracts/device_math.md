---
id: musa-device-math
title: Device constants, FMA types and precision boundaries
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
- sdk31-math-constants
- torch22-opmath
- torch22-numerics
tags:
- musa
- math
- infinity
- nan
- fmaf
- precision
- compile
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

For MUSA device code, <math_constants.h> defines MUSART_INF_F and MUSART_NAN_F. Do not assume the CUDA spelling CUDART_INF_F is available. These macros use device bit-conversion intrinsics; this page does not claim ordinary host C++ can evaluate them.

fmaf takes float operands. Convert Half/BFloat16 storage values to float before choosing the float math overload; use the operation's required type for double arithmetic. A suffix or overload change is a numerical decision, not only a compile fix.

Floating-point addition is not associative. Fusion, reassociation and reduced precision can change results, so preserve the benchmark tolerance and validate difficult inputs. Do not enable fast-math or cast FP32 input to FP16 merely because it makes a kernel faster.

The device probe verified signed infinity, NaN detection, fmaf(2,3,1)==7 and expf(0)==1. It is not a general accuracy characterization of transcendental functions.
