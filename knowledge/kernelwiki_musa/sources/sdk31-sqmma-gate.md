---
id: sdk31-sqmma-gate
title: Installed SQMMA architecture guard
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: SDK 3.1.0
url: null
snapshot: evidence/batch2/installed/sdk/include/crt/sqmma.h
sha256: ff43d601bada3e34f720f5e1e322b3e80df1d04b25d4b6ad9e71c30f7837c318
line_ranges:
- - 13
  - 36
---

Source revision: SDK 3.1.0. Origin: installed_vendor_source.

Lines 13-36:
```text
13: #if !defined(__MUSA_SQMMA_H__)
14: #define __MUSA_SQMMA_H__
15: 
16: #include <musa_bf16.h>
17: #include <musa_fp16.h>
18: #include <musa_fp4.h>
19: #include <musa_fp6.h>
20: #include <musa_fp8.h>
21: #include <musa_int4.h>
22: #define __MUSA_SQMMA_DEVICE_DECL__ static __device__ __inline__
23: 
24: #if defined(__cplusplus) && defined(__MUSACC__)
25: 
26: #if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ >= 310
27: 
28: #ifndef __MUSA_ARCH__
29: #define __DEF_IF_HOST                                                          \
30:   {}
31: #else /* !__MUSA_ARCH__ */
32: #define __DEF_IF_HOST ;
33: #endif /* __MUSA_ARCH__ */
34: 
35: namespace mtmusa {
36: namespace sqmma {
```
