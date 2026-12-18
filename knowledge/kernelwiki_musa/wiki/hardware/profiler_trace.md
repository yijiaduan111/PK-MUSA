---
id: musa-profiler-trace
title: Capture MUSA kernel activity with torch_musa.profiler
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
- torch13-profiler
tags:
- musa
- profiling
- profiler
- trace
- kernel count
- timing
operator_families: []
priority: 60
applicability:
- 'Scope: MTT S4000 / mp_22, MUSA SDK 3.1.0, PyTorch 2.2.0, torch_musa 1.3.0+81caf0a.'
verification: source_verified_and_bounded_device_check
optimization_validation: not_measured
evidence_files:
- evidence/batch2/semantics_profiler_probe.py
- evidence/batch2/semantics_profiler.json
- evidence/batch2/profiler_trace.json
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

Use the installed MUSA profiler module explicitly:

```python
import torch
import torch_musa
from torch_musa.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA],
             record_shapes=True) as p:
    output = operation()
    torch.musa.synchronize()
p.export_chrome_trace("trace.json")
```

In the attached test, supported_activities() reported only CPU, but explicit MUSA activity still produced a kernel event, musa_runtime events and nonzero MUSA time for aten::add. Validate actual trace contents rather than inferring support only from that capability set.

Use the trace to inspect kernel count, copies, synchronization and expensive operators. Profiling perturbs timing, so benchmark without instrumentation. This test did not collect bandwidth, occupancy, cache-miss or instruction-level counters; do not pretend those metrics are available merely because a trace exists.
