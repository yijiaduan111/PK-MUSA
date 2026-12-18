---
id: musa-mublas-gemm
title: muBLAS SGEMM with explicit layout and stream
type: kernel
status: draft
knowledge_scope: version_scoped_vendor
origin: curated_vendor_sources
confidence: inferred
reproducibility: bounded_device_check
architectures:
- mp22
backends:
- musa
sources:
- sdk31-mublas-gemm
- sdk31-mublas-handle
tags:
- musa
- gemm
- matmul
- mublas
- matrix
- stream
operator_families:
- matmul
priority: 60
applicability:
- 'Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.'
verification: source_verified_and_bounded_device_check
optimization_validation: not_measured
evidence_files:
- evidence/batch2/matrix_probe.mu
- evidence/batch2/device_probes.json
- evidence/review/review_matrix.mu
- evidence/review/matrix_cases.json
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

The installed muBLAS exposes mublasCreate, mublasSetStream, mublasSetPointerMode and mublasSgemm through <mublas.h>; link with -lmublas. Set the handle stream to the current operation stream and choose pointer mode consistently with alpha/beta storage. Check every return status.

For contiguous row-major A[M,K], B[K,N], C[M,N], this tested mapping computes C=A*B without materializing transposes:

`mublasSgemm(h,MUBLAS_OP_N,MUBLAS_OP_N,N,M,K,&alpha,B,N,A,K,&beta,C,N)`

It uses C^T=B^T*A^T and alpha=1,beta=0 in host pointer mode. Three tests, including rectangular shapes (3,5,7) and (31,17,33), matched the CPU calculation. Arbitrary strides, transposed inputs, batched GEMM, other precisions and handle sharing need separate treatment.

This is a reusable library route only when the benchmark permits it. Do not create/destroy a handle in every timed call without accounting for its cost. No speedup over the task baseline is claimed here.

Independent review added 15 SGEMM cases (5 shapes x 3 input patterns), using non-dyadic inputs and FP64 reference accumulation. All passed atol=2e-5, rtol=2e-4; maximum absolute error was approximately 5.02e-7. These are test tolerances, not permission to change benchmark tolerances.
