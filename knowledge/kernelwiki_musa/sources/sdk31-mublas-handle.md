---
id: sdk31-mublas-handle
title: Installed muBLAS stream and pointer-mode APIs
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: muBLAS 1.6.0 / SDK 3.1.0
url: null
snapshot: evidence/batch2/installed/sdk/include/internal/mublas-auxiliary.h
sha256: a2822fe08f0e4d622d1ee33eefd1b807f5a0251382be0d93ec0f6ae00eeae39e
line_ranges:
- - 18
  - 57
---

Source revision: muBLAS 1.6.0 / SDK 3.1.0. Origin: installed_vendor_source.

Lines 18-57:
```text
18: 
19: /*! \brief create handle
20:  */
21: MUBLAS_EXPORT mublasStatus mublasCreate(mublasHandle_t* handle);
22: 
23: /*! \brief destroy handle
24:  */
25: MUBLAS_EXPORT mublasStatus mublasDestroy(mublasHandle_t handle);
26: 
27: /*! \brief get the value of the requested property
28:  */
29: MUBLAS_EXPORT mublasStatus mublasGetProperty(libraryPropertyType_t type, int* value);
30: 
31: /*! \brief set stream for handle
32:  */
33: MUBLAS_EXPORT mublasStatus mublasSetStream(mublasHandle_t handle, MUstream stream);
34: 
35: /*! \brief set stream for handle
36:  */
37: MUBLAS_EXPORT mublasStatus mublasSetKernelStream(mublasHandle_t handle, MUstream stream);
38: 
39: /*! \brief get stream [0] from handle
40:  */
41: MUBLAS_EXPORT mublasStatus mublasGetStream(mublasHandle_t handle, MUstream* stream);
42: 
43: /*! \brief configures logging during runtime
44:  */
45: extern "C" mublasStatus
46:     mublasLoggerConfigure(int logIsOn, int logToStdOut, int logToStdErr, const char* logFileName);
47: 
48: /*! \brief set mublasPointerMode_t
49:  */
50: MUBLAS_EXPORT mublasStatus mublasSetPointerMode(mublasHandle_t      handle,
51:                                                 mublasPointerMode_t pointer_mode);
52: 
53: /*! \brief get mublasPointerMode_t
54:  */
55: MUBLAS_EXPORT mublasStatus mublasGetPointerMode(mublasHandle_t       handle,
56:                                                 mublasPointerMode_t* pointer_mode);
57: 
```
