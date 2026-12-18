---
id: musa-wmma-mp22
title: A verified WMMA entry point on S4000 / mp_22
type: kernel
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
- sdk31-mma
- sdk31-sqmma-gate
tags:
- musa
- wmma
- mma
- matrix
- matmul
- half
- mp22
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
- evidence/batch2/matrix_device.s
- evidence/batch2/mma_assembly.json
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

Use the public <mma.h> header and namespace mtmusa::wmma in this SDK. The attached device test uses fragment<matrix_a,16,16,16,__half,row_major>, the analogous matrix_b fragment, and fragment<accumulator,16,16,16,float>.

The tested sequence is fill_fragment(acc,0), load_matrix_sync(a,A,16), load_matrix_sync(b,B,16), mma_sync(acc,a,b,acc), then store_matrix_sync(C,acc,16,mem_row_major). A single 32-thread block and device allocations from musaMalloc passed three finite-input 16x16 tile cases with FP16 inputs and FP32 outputs. MCC's generated device assembly contains MMA.161616.

This verifies that exact entry point and configuration; it does not establish a general warp-size rule, all layouts, arbitrary leading dimensions, edge tiles, sustained throughput or that FP32 references may be downcast. Full matrices require validated tiling and tail handling.

Do not substitute SQMMA based on its name: the installed crt/sqmma.h gates its device interface at architecture >=310, while this target is mp_22. A header's presence alone does not prove device support.

Independent review added 3 non-dyadic input patterns at the same tile/block configuration. Expected values used the actual quantized FP16 inputs and FP64 accumulation; maximum absolute error was approximately 5.96e-8. This does not preserve the semantics of an original FP32 matmul by itself.
