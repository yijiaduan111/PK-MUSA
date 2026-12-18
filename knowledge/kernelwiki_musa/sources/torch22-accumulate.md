---
id: torch22-accumulate
title: PyTorch 2.2 accumulation type aliases
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: PyTorch 2.2.0
url: https://github.com/pytorch/pytorch/blob/v2.2.0/aten/src/ATen/AccumulateType.h
snapshot: evidence/batch2/installed/torch/include/ATen/AccumulateType.h
sha256: c695b62d636f8d05d0cfa2998ce055ea14c4382c523caf2a59c7899cbdd132d3
line_ranges:
- - 58
  - 75
---

Source revision: PyTorch 2.2.0. Origin: installed_vendor_source.

Lines 58-75:
```text
58: template <typename T, bool>
59: struct AccumulateType {};
60: 
61: template <typename T>
62: struct AccumulateType<T, false> {
63:   using type = typename AccumulateTypeDevice<T, c10::DeviceType::CPU>::type;
64: };
65: 
66: template <typename T>
67: struct AccumulateType<T, true> {
68:   using type = typename AccumulateTypeDevice<T, c10::DeviceType::CUDA>::type;
69: };
70: 
71: template <typename T, c10::DeviceType device>
72: using acc_type_device = typename AccumulateTypeDevice<T, device>::type;
73: 
74: template <typename T, bool is_cuda>
75: using acc_type = typename AccumulateType<T, is_cuda>::type;
```
