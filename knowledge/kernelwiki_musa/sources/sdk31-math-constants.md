---
id: sdk31-math-constants
title: SDK 3.1.0 device math constants
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: SDK 3.1.0
url: null
snapshot: evidence/batch2/installed/sdk/include/math_constants.h
sha256: 95eadc9a7dc4368b1a76b2a4171d86063fb32bd68dc50103486caa40d4cde137
line_ranges:
- - 3
  - 13
---

Source revision: SDK 3.1.0. Origin: installed_vendor_source.

Lines 3-13:
```text
3: #if !defined(__MATH_CONSTANTS_H__)
4: #define __MATH_CONSTANTS_H__
5: 
6: /* single precision constants */
7: #define MUSART_INF_F            __int_as_float(0x7f800000U)
8: #define MUSART_NAN_F            __int_as_float(0x7fffffffU)
9: #define MUSART_MIN_DENORM_F     __int_as_float(0x00000001U)
10: #define MUSART_MAX_NORMAL_F     __int_as_float(0x7f7fffffU)
11: #define MUSART_NEG_ZERO_F       __int_as_float(0x80000000U)
12: #define MUSART_ZERO_F           0.0F
13: #define MUSART_ONE_F            1.0F
```
