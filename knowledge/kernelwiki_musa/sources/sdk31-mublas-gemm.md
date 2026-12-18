---
id: sdk31-mublas-gemm
title: Installed muBLAS SGEMM declaration
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: muBLAS 1.6.0 / SDK 3.1.0
url: null
snapshot: evidence/batch2/installed/sdk/include/internal/mublas-functions.h
sha256: 5237e5279ee17bec81be549f3718f45ca3690db88020ce90e6f3781f2529a4a8
line_ranges:
- - 14215
  - 14284
---

Source revision: muBLAS 1.6.0 / SDK 3.1.0. Origin: installed_vendor_source.

Lines 14215-14284:
```text
14215: /*! @{
14216:     \brief BLAS Level 3 API
14217: 
14218:     \details
14219:     gemm performs one of the matrix-matrix operations
14220: 
14221:         C = alpha*op( A )*op( B ) + beta*C,
14222: 
14223:     where op( X ) is one of
14224: 
14225:         op( X ) = X      or
14226:         op( X ) = X**T   or
14227:         op( X ) = X**H,
14228: 
14229:     alpha and beta are scalars, and A, B and C are matrices, with
14230:     op( A ) an m by k matrix, op( B ) a k by n matrix and C an m by n matrix.
14231: 
14232:     @param[in]
14233:     handle    [mublasHandle_t]
14234:               handle to the mublas library context queue.
14235:     @param[in]
14236:     transA    [mublasOperation_t]
14237:               specifies the form of op( A )
14238:     @param[in]
14239:     transB    [mublasOperation_t]
14240:               specifies the form of op( B )
14241:     @param[in]
14242:     m         [mublas_int]
14243:               number or rows of matrices op( A ) and C
14244:     @param[in]
14245:     n         [mublas_int]
14246:               number of columns of matrices op( B ) and C
14247:     @param[in]
14248:     k         [mublas_int]
14249:               number of columns of matrix op( A ) and number of rows of matrix op( B )
14250:     @param[in]
14251:     alpha     device pointer or host pointer specifying the scalar alpha.
14252:     @param[in]
14253:     A         device pointer storing matrix A.
14254:     @param[in]
14255:     lda       [mublas_int]
14256:               specifies the leading dimension of A.
14257:     @param[in]
14258:     B         device pointer storing matrix B.
14259:     @param[in]
14260:     ldb       [mublas_int]
14261:               specifies the leading dimension of B.
14262:     @param[in]
14263:     beta      device pointer or host pointer specifying the scalar beta.
14264:     @param[in, out]
14265:     C         device pointer storing matrix C on the GPU.
14266:     @param[in]
14267:     ldc       [mublas_int]
14268:               specifies the leading dimension of C.
14269: 
14270:     ********************************************************************/
14271: MUBLAS_EXPORT mublasStatus mublasSgemm(mublasHandle_t    handle,
14272:                                        mublasOperation_t transA,
14273:                                        mublasOperation_t transB,
14274:                                        mublas_int        m,
14275:                                        mublas_int        n,
14276:                                        mublas_int        k,
14277:                                        const float*      alpha,
14278:                                        const float*      A,
14279:                                        mublas_int        lda,
14280:                                        const float*      B,
14281:                                        mublas_int        ldb,
14282:                                        const float*      beta,
14283:                                        float*            C,
14284:                                        mublas_int        ldc);
```
