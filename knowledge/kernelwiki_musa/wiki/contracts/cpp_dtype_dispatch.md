---
id: musa-cpp-dtype-dispatch
title: C++ dtype dispatch and operation math aliases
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
- torch22-opmath
- torch22-accumulate
- torch22-dispatch
tags:
- musa
- dtype
- half
- bfloat16
- acc_type
- compile
- dispatch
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

Include <ATen/Dispatch.h> and <ATen/OpMathType.h>. AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "name", [&] { ... }) defines scalar_t inside the lambda. Choose only the dtypes the operation supports.

Inside a device template, use `using math_t = at::opmath_type<scalar_t>;` and explicit conversions into math_t before arithmetic. In these headers, Half and BFloat16 operation math types are float. Storage/output dtype still follows the reference.

at::acc_type<T, flag> is already a type alias, not a struct requiring ::type. Do not append ::type. In this exact header, false selects the CPU accumulation table and true selects the CUDA table; neither flag means MUSA. Do not infer MUSA numerical policy from that boolean. Prefer an explicitly justified accumulation type.

The attached separate-compilation extension passed 15 affine cases over FP32, FP16 and BF16, including empty tensors and tails. This does not validate every dtype, long reductions or arbitrary mixed-precision transformations.
