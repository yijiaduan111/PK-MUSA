---
id: torch22-dispatch
title: PyTorch 2.2 dtype dispatch macros
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: PyTorch 2.2.0
url: https://github.com/pytorch/pytorch/blob/v2.2.0/aten/src/ATen/Dispatch.h
snapshot: evidence/batch2/installed/torch/include/ATen/Dispatch.h
sha256: 1729f778cdcfad86a6bffaa36ac83e5eb6afd1ed02b76dd98faebbdfe332b519
line_ranges:
- - 271
  - 286
---

Source revision: PyTorch 2.2.0. Origin: installed_vendor_source.

Lines 271-286:
```text
271: #define AT_DISPATCH_FLOATING_TYPES_AND2(       \
272:     SCALARTYPE1, SCALARTYPE2, TYPE, NAME, ...) \
273:   AT_DISPATCH_SWITCH(                          \
274:       TYPE,                                    \
275:       NAME,                                    \
276:       AT_DISPATCH_CASE_FLOATING_TYPES_AND2(    \
277:           SCALARTYPE1, SCALARTYPE2, __VA_ARGS__))
278: 
279: #define AT_DISPATCH_CASE_FLOATING_TYPES_AND3(   \
280:     SCALARTYPE1, SCALARTYPE2, SCALARTYPE3, ...) \
281:   AT_DISPATCH_CASE_FLOATING_TYPES(__VA_ARGS__)  \
282:   AT_DISPATCH_CASE(SCALARTYPE1, __VA_ARGS__)    \
283:   AT_DISPATCH_CASE(SCALARTYPE2, __VA_ARGS__)    \
284:   AT_DISPATCH_CASE(SCALARTYPE3, __VA_ARGS__)
285: 
286: #define AT_DISPATCH_FLOATING_TYPES_AND3(                    \
```
