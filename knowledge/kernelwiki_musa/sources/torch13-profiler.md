---
id: torch13-profiler
title: Installed torch_musa profiler activity configuration
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: torch_musa 1.3.0+81caf0a
url: null
snapshot: evidence/batch2/installed/torch_musa/profiler/profiler.py
sha256: 359c4da0b32928c00c0d1d8b6b9296619ca7519079bbaae915bfb252d3e2dc02
line_ranges:
- - 39
  - 51
- - 55
  - 63
- - 110
  - 120
- - 500
  - 513
---

Source revision: torch_musa 1.3.0+81caf0a. Origin: installed_vendor_source.

Lines 39-51:
```text
39: def supported_activities():
40:     """
41:     Returns a set of supported profiler tracing activities.
42: 
43:     Note: profiler uses MUPTI library to trace on-device MUSA kernels.
44:     In case when MUSA is enabled but MUPTI is not available, passing
45:     ``ProfilerActivity.MUSA`` to profiler results in using the legacy MUSA
46:     profiling code (same as in the legacy ``torch.autograd.profiler``).
47:     This, in turn, results in including MUSA time in the profiler table output,
48:     but not in the JSON trace.
49:     """
50:     return torch.autograd._supported_activities()
51: 
```

Lines 55-63:
```text
55: 
56:     Args: activities (iterable): list of activity groups (CPU, MUSA) to use in profiling,
57:     supported values: ``torch.profiler.ProfilerActivity.CPU``,
58:     ``torch.profiler.ProfilerActivity.MUSA``. Default value: ProfilerActivity.CPU and (when
59:     available) ProfilerActivity.MUSA. record_shapes (bool): save information about operator's
60:     input shapes. profile_memory (bool): track tensor memory allocation/deallocation. with_stack
61:     (bool): record source information (file and line number) for the ops. with_flops (bool): use
62:     formula to estimate the FLOPS of specific operators (matrix multiplication and 2D
63:     convolution). with_modules (bool): record module hierarchy (including function names)
```

Lines 110-120:
```text
110:         """Prepare trace"""
111:         self.profiler = prof.profile(
112:             use_musa=(ProfilerActivity.MUSA in self.activities),
113:             use_cpu=(ProfilerActivity.CPU in self.activities),
114:             record_shapes=self.record_shapes,
115:             with_flops=self.with_flops,
116:             profile_memory=self.profile_memory,
117:             with_stack=self.with_stack,
118:             with_modules=self.with_modules,
119:             use_kineto=True,
120:             experimental_config=self.experimental_config,
```

Lines 500-513:
```text
500:         experimental_config: Optional[_ExperimentalConfig] = None,
501:         # deprecated:
502:         use_musa: Optional[bool] = None,
503:     ):
504:         activities_set = set(activities) if activities else supported_activities()
505:         if use_musa is not None:
506:             warn("use_musa is deprecated, use activities argument instead")
507:             if use_musa:
508:                 activities_set.add(ProfilerActivity.MUSA)
509:             elif ProfilerActivity.MUSA in activities_set:
510:                 activities_set.remove(ProfilerActivity.MUSA)
511:         assert len(activities_set) > 0, "No valid profiler activities found"
512: 
513:         super().__init__(
```
