---
id: torch22-opmath
title: PyTorch 2.2 operation math types
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: PyTorch 2.2.0
url: https://github.com/pytorch/pytorch/blob/v2.2.0/aten/src/ATen/OpMathType.h
snapshot: evidence/batch2/installed/torch/include/ATen/OpMathType.h
sha256: 2bb5414051c8396b08bc71947d9b141502a34a6c154bf8fb5c04155179ee48ee
line_ranges:
- - 10
  - 25
- - 37
  - 39
---

Source revision: PyTorch 2.2.0. Origin: installed_vendor_source.

Lines 10-25:
```text
10: namespace at {
11: 
12: // For FP16 or BFloat16 inputs, ops should perform internal math in FP32.
13: template <typename scalar_t>
14: struct OpMathType {
15:   using type = scalar_t;
16: };
17: template <>
18: struct OpMathType<at::Half> {
19:   using type = float;
20: };
21: template <>
22: struct OpMathType<at::BFloat16> {
23:   using type = float;
24: };
25: template <>
```

Lines 37-39:
```text
37: 
38: template <typename T>
39: using opmath_type = typename OpMathType<T>::type;
```
