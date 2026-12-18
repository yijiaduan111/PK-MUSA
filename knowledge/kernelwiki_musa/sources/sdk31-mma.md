---
id: sdk31-mma
title: Installed WMMA namespace and fragments
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: SDK 3.1.0
url: null
snapshot: evidence/batch2/installed/sdk/include/crt/mma.h
sha256: 70d253c8eb409d67ab7595128c84dc5654db2528599089aa43c99ac27ce37721
line_ranges:
- - 23
  - 40
- - 50
  - 51
- - 455
  - 474
- - 500
  - 502
---

Source revision: SDK 3.1.0. Origin: installed_vendor_source.

Lines 23-40:
```text
23: #if defined(__cplusplus) && defined(__MUSACC__)
24: 
25: #if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ >= 100
26: 
27: #ifndef __MUSA_ARCH__
28: #define __DEF_IF_HOST                                                          \
29:   {}
30: #else /* !__MUSA_ARCH__ */
31: #define __DEF_IF_HOST ;
32: #endif /* __MUSA_ARCH__ */
33: 
34: #if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ >= 220
35: #define __MUSA_QY2_MMA__ 1
36: #endif /* !defined(__MUSA_ARCH__) || __MUSA_ARCH__ >= 220 */
37: 
38: #if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ >= 310
39: #define __MUSA_PH1_TCE__ 1
40: #endif /* !defined(__MUSA_ARCH__) || __MUSA_ARCH__ >= 310 */
```

Lines 50-51:
```text
50: namespace mtmusa {
51: namespace wmma {
```

Lines 455-474:
```text
455:     : public __frag_base<__mt_fp8_e5m2, 8> {};
456: 
457: //
458: // Fragments for 16x16x16
459: //
460: template <>
461: class fragment<matrix_a, 16, 16, 16, __half, row_major>
462:     : public __frag_base<__half, 16> {};
463: template <>
464: class fragment<matrix_a, 16, 16, 16, __half, col_major>
465:     : public __frag_base<__half, 16> {};
466: template <>
467: class fragment<matrix_b, 16, 16, 16, __half, row_major>
468:     : public __frag_base<__half, 16> {};
469: template <>
470: class fragment<matrix_b, 16, 16, 16, __half, col_major>
471:     : public __frag_base<__half, 16> {};
472: template <>
473: class fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major>
474:     : public __frag_base<__mt_bfloat16, 8> {};
```

Lines 500-502:
```text
500: template <>
501: class fragment<accumulator, 16, 16, 16, float> : public __frag_base<float, 8> {
502: };
```
