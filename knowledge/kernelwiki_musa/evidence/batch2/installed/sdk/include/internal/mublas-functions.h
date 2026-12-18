/* ************************************************************************
 * Copyright @2020-2023 Moore Threads Technology Co., Ltd("Moore Threads").
 * All rights reserved.
 * ************************************************************************ */

#ifndef _MUBLAS_FUNCTIONS_H_
#define _MUBLAS_FUNCTIONS_H_
#include "mublas-export.h"
#include "mublas-types.h"

/*!\file
 * \brief mublas_functions.h provides Basic Linear Algebra Subprograms of Level 1, 2 and 3,
 *  using HIP optimized for AMD HCC-based GPU hardware. This library can also run on CUDA-based
 * NVIDIA GPUs.
 *  This file exposes C99 BLAS interface
 */

/*
 * ===========================================================================
 *   README: Please follow the naming convention
 *   Big case for matrix, e.g. matrix A, B, C   GEMM (C = A*B)
 *   Lower case for vector, e.g. vector x, y    GEMV (y = A*x)
 * ===========================================================================
 */

/*
   MUBLAS_VA_OPT_PRAGMA(pragma, ...) creates a _Pragma with stringized pragma
   if the trailing argument list is non-empty.

   __VA_OPT__ support is automatically detected if it's available; otherwise,
   the GCC/Clang ##__VA_ARGS__ extension is used to emulate it.
    ********************************************************************/
#define MUBLAS_VA_OPT_3RD_ARG(_1, _2, _3, ...) _3
#define MUBLAS_VA_OPT_SUPPORTED(...) MUBLAS_VA_OPT_3RD_ARG(__VA_OPT__(, ), 1, 0, )

#if MUBLAS_VA_OPT_SUPPORTED(?)
#define MUBLAS_VA_OPT_PRAGMA(pragma, ...) __VA_OPT__(_Pragma(#pragma))

#else // MUBLAS_VA_OPT_SUPPORTED

#define MUBLAS_VA_OPT_COUNT_IMPL(X, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, N, ...) N
#define MUBLAS_VA_OPT_COUNT(...) \
    MUBLAS_VA_OPT_COUNT_IMPL(, ##__VA_ARGS__, N, N, N, N, N, N, N, N, N, N, 0)
#define MUBLAS_VA_OPT_PRAGMA_SELECT0(...)
#define MUBLAS_VA_OPT_PRAGMA_SELECTN(pragma, ...) _Pragma(#pragma)
#define MUBLAS_VA_OPT_PRAGMA_IMPL2(pragma, count) MUBLAS_VA_OPT_PRAGMA_SELECT##count(pragma)
#define MUBLAS_VA_OPT_PRAGMA_IMPL(pragma, count) MUBLAS_VA_OPT_PRAGMA_IMPL2(pragma, count)
#define MUBLAS_VA_OPT_PRAGMA(pragma, ...) \
    MUBLAS_VA_OPT_PRAGMA_IMPL(pragma, MUBLAS_VA_OPT_COUNT(__VA_ARGS__))

#endif // MUBLAS_VA_OPT_SUPPORTED

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ===========================================================================
 *    level 1 BLAS
 * ===========================================================================
 */

/*! @{
    \brief BLAS Level 1 API

    \details
    scal  scales each element of vector x with scalar alpha.

        x := alpha * x

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    alpha     device pointer or host pointer for the scalar alpha.
    @param[inout]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.


    ********************************************************************/
MUBLAS_EXPORT mublasStatus
    mublasSscal(mublasHandle_t handle, mublas_int n, const float* alpha, float* x, mublas_int incx);

MUBLAS_EXPORT mublasStatus mublasDscal(
    mublasHandle_t handle, mublas_int n, const double* alpha, double* x, mublas_int incx);

MUBLAS_EXPORT mublasStatus mublasCscal(
    mublasHandle_t handle, mublas_int n, const muComplex* alpha, muComplex* x, mublas_int incx);

MUBLAS_EXPORT mublasStatus mublasZscal(mublasHandle_t         handle,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       muDoubleComplex*       x,
                                       mublas_int             incx);

MUBLAS_EXPORT mublasStatus mublasCsscal(
    mublasHandle_t handle, mublas_int n, const float* alpha, muComplex* x, mublas_int incx);

MUBLAS_EXPORT mublasStatus mublasZdscal(
    mublasHandle_t handle, mublas_int n, const double* alpha, muDoubleComplex* x, mublas_int incx);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    scal_batched  scales each element of vector x_i with scalar alpha, for i = 1, ... , batch_count.

         x_i := alpha * x_i

     where (x_i) is the i-th instance of the batch.
    @param[in]
    handle      [mublasHandle_t]
                handle to the mublas library context queue.
    @param[in]
    n           [mublas_int]
                the number of elements in each x_i.
    @param[in]
    alpha       host pointer or device pointer for the scalar alpha.
    @param[inout]
    x           device array of device pointers storing each vector x_i.
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of each x_i.
    @param[in]
    batch_count [mublas_int]
                specifies the number of batches in x.
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSscalBatched(mublasHandle_t handle,
                                              mublas_int     n,
                                              const float*   alpha,
                                              float* const   x[],
                                              mublas_int     incx,
                                              mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDscalBatched(mublasHandle_t handle,
                                              mublas_int     n,
                                              const double*  alpha,
                                              double* const  x[],
                                              mublas_int     incx,
                                              mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCscalBatched(mublasHandle_t   handle,
                                              mublas_int       n,
                                              const muComplex* alpha,
                                              muComplex* const x[],
                                              mublas_int       incx,
                                              mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZscalBatched(mublasHandle_t         handle,
                                              mublas_int             n,
                                              const muDoubleComplex* alpha,
                                              muDoubleComplex* const x[],
                                              mublas_int             incx,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasCsscalBatched(mublasHandle_t   handle,
                                               mublas_int       n,
                                               const float*     alpha,
                                               muComplex* const x[],
                                               mublas_int       incx,
                                               mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZdscalBatched(mublasHandle_t         handle,
                                               mublas_int             n,
                                               const double*          alpha,
                                               muDoubleComplex* const x[],
                                               mublas_int             incx,
                                               mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    scal_strided_batched  scales each element of vector x_i with scalar alpha, for i = 1, ... , batch_count.

         x_i := alpha * x_i ,

     where (x_i) is the i-th instance of the batch.
     @param[in]
    handle      [mublasHandle_t]
                handle to the mublas library context queue.
    @param[in]
    n           [mublas_int]
                the number of elements in each x_i.
    @param[in]
    alpha       host pointer or device pointer for the scalar alpha.
    @param[inout]
    x           device pointer to the first vector (x_1) in the batch.
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of x.
    @param[in]
    stride_x    [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1).
                There are no restrictions placed on stride_x, however the user should
                take care to ensure that stride_x is of appropriate size, for a typical
                case this means stride_x >= n * incx.
    @param[in]
    batch_count [mublas_int]
                specifies the number of batches in x.
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSscalStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const float*   alpha,
                                                     float*         x,
                                                     mublas_int     incx,
                                                     mublas_stride  stride_x,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDscalStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const double*  alpha,
                                                     double*        x,
                                                     mublas_int     incx,
                                                     mublas_stride  stride_x,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCscalStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     muComplex*       x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZscalStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     muDoubleComplex*       x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasCsscalStridedBatched(mublasHandle_t handle,
                                                      mublas_int     n,
                                                      const float*   alpha,
                                                      muComplex*     x,
                                                      mublas_int     incx,
                                                      mublas_stride  stride_x,
                                                      mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasZdscalStridedBatched(mublasHandle_t   handle,
                                                      mublas_int       n,
                                                      const double*    alpha,
                                                      muDoubleComplex* x,
                                                      mublas_int       incx,
                                                      mublas_stride    stride_x,
                                                      mublas_int       batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    copy  copies each element x[i] into y[i], for  i = 1 , ... , n

        y := x,

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x to be copied to y.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[out]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasScopy(mublasHandle_t handle,
                                       mublas_int     n,
                                       const float*   x,
                                       mublas_int     incx,
                                       float*         y,
                                       mublas_int     incy);

MUBLAS_EXPORT mublasStatus mublasDcopy(mublasHandle_t handle,
                                       mublas_int     n,
                                       const double*  x,
                                       mublas_int     incx,
                                       double*        y,
                                       mublas_int     incy);

MUBLAS_EXPORT mublasStatus mublasCcopy(mublasHandle_t   handle,
                                       mublas_int       n,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       muComplex*       y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasZcopy(mublasHandle_t         handle,
                                       mublas_int             n,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    copy_batched copies each element x_i[j] into y_i[j], for  j = 1 , ... , n; i = 1 , ... , batch_count

        y_i := x_i,

    where (x_i, y_i) is the i-th instance of the batch.
    x_i and y_i are vectors.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i to be copied to y_i.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i.
    @param[out]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasScopyBatched(mublasHandle_t     handle,
                                              mublas_int         n,
                                              const float* const x[],
                                              mublas_int         incx,
                                              float* const       y[],
                                              mublas_int         incy,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDcopyBatched(mublasHandle_t      handle,
                                              mublas_int          n,
                                              const double* const x[],
                                              mublas_int          incx,
                                              double* const       y[],
                                              mublas_int          incy,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCcopyBatched(mublasHandle_t         handle,
                                              mublas_int             n,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZcopyBatched(mublasHandle_t               handle,
                                              mublas_int                   n,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    copy_strided_batched copies each element x_i[j] into y_i[j], for  j = 1 , ... , n; i = 1 , ... , batch_count

        y_i := x_i,

    where (x_i, y_i) is the i-th instance of the batch.
    x_i and y_i are vectors.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i to be copied to y_i.
    @param[in]
    x         device pointer to the first vector (x_1) in the batch.
    @param[in]
    incx      [mublas_int]
              specifies the increments for the elements of vectors x_i.
    @param[in]
    stridex     [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1).
                There are no restrictions placed on stride_x, however the user should
                take care to ensure that stride_x is of appropriate size, for a typical
                case this means stride_x >= n * incx.
    @param[out]
    y         device pointer to the first vector (y_1) in the batch.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of vectors y_i.
    @param[in]
    stridey     [mublas_stride]
                stride from the start of one vector (y_i) and the next one (y_i+1).
                There are no restrictions placed on stride_y, however the user should
                take care to ensure that stride_y is of appropriate size, for a typical
                case this means stride_y >= n * incy. stridey should be non zero.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasScopyStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const float*   x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     float*         y,
                                                     mublas_int     incy,
                                                     mublas_stride  stridey,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDcopyStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const double*  x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     double*        y,
                                                     mublas_int     incy,
                                                     mublas_stride  stridey,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCcopyStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       n,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     muComplex*       y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZcopyStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             n,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    dot(u)  performs the dot product of vectors x and y

        result = x * y;

    dotc  performs the dot product of the conjugate of complex vector x and complex vector y

        result = conjugate (x) * y;

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x and y.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    result
              device pointer or host pointer to store the dot product.
              return is 0.0 if n <= 0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSdot(mublasHandle_t handle,
                                      mublas_int     n,
                                      const float*   x,
                                      mublas_int     incx,
                                      const float*   y,
                                      mublas_int     incy,
                                      float*         result);

MUBLAS_EXPORT mublasStatus mublasDdot(mublasHandle_t handle,
                                      mublas_int     n,
                                      const double*  x,
                                      mublas_int     incx,
                                      const double*  y,
                                      mublas_int     incy,
                                      double*        result);

MUBLAS_EXPORT mublasStatus mublasHdot(mublasHandle_t     handle,
                                      mublas_int         n,
                                      const mublas_half* x,
                                      mublas_int         incx,
                                      const mublas_half* y,
                                      mublas_int         incy,
                                      mublas_half*       result);

MUBLAS_EXPORT mublasStatus mublasBfdot(mublasHandle_t         handle,
                                       mublas_int             n,
                                       const mublas_bfloat16* x,
                                       mublas_int             incx,
                                       const mublas_bfloat16* y,
                                       mublas_int             incy,
                                       mublas_bfloat16*       result);

MUBLAS_EXPORT mublasStatus mublasCdotu(mublasHandle_t   handle,
                                       mublas_int       n,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* y,
                                       mublas_int       incy,
                                       muComplex*       result);

MUBLAS_EXPORT mublasStatus mublasZdotu(mublasHandle_t         handle,
                                       mublas_int             n,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* y,
                                       mublas_int             incy,
                                       muDoubleComplex*       result);

MUBLAS_EXPORT mublasStatus mublasCdotc(mublasHandle_t   handle,
                                       mublas_int       n,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* y,
                                       mublas_int       incy,
                                       muComplex*       result);

MUBLAS_EXPORT mublasStatus mublasZdotc(mublasHandle_t         handle,
                                       mublas_int             n,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* y,
                                       mublas_int             incy,
                                       muDoubleComplex*       result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    dot_batched(u) performs a batch of dot products of vectors x and y

        result_i = x_i * y_i;

    dotc_batched  performs a batch of dot products of the conjugate of complex vector x and complex vector y

        result_i = conjugate (x_i) * y_i;

    where (x_i, y_i) is the i-th instance of the batch.
    x_i and y_i are vectors, for i = 1, ..., batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch
    @param[inout]
    result
              device array or host array of batch_count size to store the dot products of each batch.
              return 0.0 for each element if n <= 0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSdotBatched(mublasHandle_t     handle,
                                             mublas_int         n,
                                             const float* const x[],
                                             mublas_int         incx,
                                             const float* const y[],
                                             mublas_int         incy,
                                             mublas_int         batch_count,
                                             float*             result);

MUBLAS_EXPORT mublasStatus mublasDdotBatched(mublasHandle_t      handle,
                                             mublas_int          n,
                                             const double* const x[],
                                             mublas_int          incx,
                                             const double* const y[],
                                             mublas_int          incy,
                                             mublas_int          batch_count,
                                             double*             result);

MUBLAS_EXPORT mublasStatus mublasHdotBatched(mublasHandle_t           handle,
                                             mublas_int               n,
                                             const mublas_half* const x[],
                                             mublas_int               incx,
                                             const mublas_half* const y[],
                                             mublas_int               incy,
                                             mublas_int               batch_count,
                                             mublas_half*             result);

MUBLAS_EXPORT mublasStatus mublasBfdotBatched(mublasHandle_t               handle,
                                              mublas_int                   n,
                                              const mublas_bfloat16* const x[],
                                              mublas_int                   incx,
                                              const mublas_bfloat16* const y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count,
                                              mublas_bfloat16*             result);

MUBLAS_EXPORT mublasStatus mublasCdotuBatched(mublasHandle_t         handle,
                                              mublas_int             n,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex* const y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count,
                                              muComplex*             result);

MUBLAS_EXPORT mublasStatus mublasZdotuBatched(mublasHandle_t               handle,
                                              mublas_int                   n,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex* const y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count,
                                              muDoubleComplex*             result);

MUBLAS_EXPORT mublasStatus mublasCdotcBatched(mublasHandle_t         handle,
                                              mublas_int             n,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex* const y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count,
                                              muComplex*             result);

MUBLAS_EXPORT mublasStatus mublasZdotcBatched(mublasHandle_t               handle,
                                              mublas_int                   n,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex* const y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count,
                                              muDoubleComplex*             result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    dot_strided_batched(u)  performs a batch of dot products of vectors x and y

        result_i = x_i * y_i;

    dotc_strided_batched  performs a batch of dot products of the conjugate of complex vector x and complex vector y

        result_i = conjugate (x_i) * y_i;

    where (x_i, y_i) is the i-th instance of the batch.
    x_i and y_i are vectors, for i = 1, ..., batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[in]
    x         device pointer to the first vector (x_1) in the batch.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stridex     [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1)
    @param[in]
    y         device pointer to the first vector (y_1) in the batch.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    stridey     [mublas_stride]
                stride from the start of one vector (y_i) and the next one (y_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch
    @param[inout]
    result
              device array or host array of batch_count size to store the dot products of each batch.
              return 0.0 for each element if n <= 0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSdotStridedBatched(mublasHandle_t handle,
                                                    mublas_int     n,
                                                    const float*   x,
                                                    mublas_int     incx,
                                                    mublas_stride  stridex,
                                                    const float*   y,
                                                    mublas_int     incy,
                                                    mublas_stride  stridey,
                                                    mublas_int     batch_count,
                                                    float*         result);

MUBLAS_EXPORT mublasStatus mublasDdotStridedBatched(mublasHandle_t handle,
                                                    mublas_int     n,
                                                    const double*  x,
                                                    mublas_int     incx,
                                                    mublas_stride  stridex,
                                                    const double*  y,
                                                    mublas_int     incy,
                                                    mublas_stride  stridey,
                                                    mublas_int     batch_count,
                                                    double*        result);

MUBLAS_EXPORT mublasStatus mublasHdotStridedBatched(mublasHandle_t     handle,
                                                    mublas_int         n,
                                                    const mublas_half* x,
                                                    mublas_int         incx,
                                                    mublas_stride      stridex,
                                                    const mublas_half* y,
                                                    mublas_int         incy,
                                                    mublas_stride      stridey,
                                                    mublas_int         batch_count,
                                                    mublas_half*       result);

MUBLAS_EXPORT mublasStatus mublasBfdotStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             n,
                                                     const mublas_bfloat16* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const mublas_bfloat16* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     mublas_int             batch_count,
                                                     mublas_bfloat16*       result);

MUBLAS_EXPORT mublasStatus mublasCdotuStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       n,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const muComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count,
                                                     muComplex*       result);

MUBLAS_EXPORT mublasStatus mublasZdotuStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             n,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const muDoubleComplex* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     mublas_int             batch_count,
                                                     muDoubleComplex*       result);

MUBLAS_EXPORT mublasStatus mublasCdotcStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       n,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const muComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count,
                                                     muComplex*       result);

MUBLAS_EXPORT mublasStatus mublasZdotcStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             n,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const muDoubleComplex* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     mublas_int             batch_count,
                                                     muDoubleComplex*       result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    swap  interchanges vectors x and y.

        y := x; x := y

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x and y.
    @param[inout]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[inout]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSswap(
    mublasHandle_t handle, mublas_int n, float* x, mublas_int incx, float* y, mublas_int incy);

MUBLAS_EXPORT mublasStatus mublasDswap(
    mublasHandle_t handle, mublas_int n, double* x, mublas_int incx, double* y, mublas_int incy);

MUBLAS_EXPORT mublasStatus mublasCswap(mublasHandle_t handle,
                                       mublas_int     n,
                                       muComplex*     x,
                                       mublas_int     incx,
                                       muComplex*     y,
                                       mublas_int     incy);

MUBLAS_EXPORT mublasStatus mublasZswap(mublasHandle_t   handle,
                                       mublas_int       n,
                                       muDoubleComplex* x,
                                       mublas_int       incx,
                                       muDoubleComplex* y,
                                       mublas_int       incy);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    swap_batched interchanges vectors x_i and y_i, for i = 1 , ... , batch_count

        y_i := x_i; x_i := y_i

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[inout]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[inout]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSswapBatched(mublasHandle_t handle,
                                              mublas_int     n,
                                              float* const   x[],
                                              mublas_int     incx,
                                              float* const   y[],
                                              mublas_int     incy,
                                              mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDswapBatched(mublasHandle_t handle,
                                              mublas_int     n,
                                              double* const  x[],
                                              mublas_int     incx,
                                              double* const  y[],
                                              mublas_int     incy,
                                              mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCswapBatched(mublasHandle_t   handle,
                                              mublas_int       n,
                                              muComplex* const x[],
                                              mublas_int       incx,
                                              muComplex* const y[],
                                              mublas_int       incy,
                                              mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZswapBatched(mublasHandle_t         handle,
                                              mublas_int             n,
                                              muDoubleComplex* const x[],
                                              mublas_int             incx,
                                              muDoubleComplex* const y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    swap_strided_batched interchanges vectors x_i and y_i, for i = 1 , ... , batch_count

        y_i := x_i; x_i := y_i

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[inout]
    x         device pointer to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    stridex   [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
              There are no restrictions placed on stride_x, however the user should
              take care to ensure that stride_x is of appropriate size, for a typical
              case this means stride_x >= n * incx.
    @param[inout]
    y         device pointer to the first vector y_1.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    stridey   [mublas_stride]
              stride from the start of one vector (y_i) and the next one (y_i+1).
              There are no restrictions placed on stride_x, however the user should
              take care to ensure that stride_y is of appropriate size, for a typical
              case this means stride_y >= n * incy. stridey should be non zero.
     @param[in]
     batch_count [mublas_int]
                 number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSswapStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     float*         x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     float*         y,
                                                     mublas_int     incy,
                                                     mublas_stride  stridey,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDswapStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     double*        x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     double*        y,
                                                     mublas_int     incy,
                                                     mublas_stride  stridey,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCswapStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     muComplex*     x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     muComplex*     y,
                                                     mublas_int     incy,
                                                     mublas_stride  stridey,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasZswapStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       n,
                                                     muDoubleComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     muDoubleComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    axpy   computes constant alpha multiplied by vector x, plus vector y

        y := alpha * x + y

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x and y.
    @param[in]
    alpha     device pointer or host pointer to specify the scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[out]
    y         device pointer storing vector y.
    @param[inout]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSaxpy(mublasHandle_t handle,
                                       mublas_int     n,
                                       const float*   alpha,
                                       const float*   x,
                                       mublas_int     incx,
                                       float*         y,
                                       mublas_int     incy);

MUBLAS_EXPORT mublasStatus mublasDaxpy(mublasHandle_t handle,
                                       mublas_int     n,
                                       const double*  alpha,
                                       const double*  x,
                                       mublas_int     incx,
                                       double*        y,
                                       mublas_int     incy);

MUBLAS_EXPORT mublasStatus mublas_haxpy(mublasHandle_t     handle,
                                        mublas_int         n,
                                        const mublas_half* alpha,
                                        const mublas_half* x,
                                        mublas_int         incx,
                                        mublas_half*       y,
                                        mublas_int         incy);

MUBLAS_EXPORT mublasStatus mublasCaxpy(mublasHandle_t   handle,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       muComplex*       y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasZaxpy(mublasHandle_t         handle,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    axpy_batched   compute y := alpha * x + y over a set of batched vectors.

    @param[in]
    handle    mublasHandle_t
              handle to the mublas library context queue.
    @param[in]
    n         mublas_int
    @param[in]
    alpha     specifies the scalar alpha.
    @param[in]
    x         pointer storing vector x on the GPU.
    @param[in]
    incx      mublas_int
              specifies the increment for the elements of x.
    @param[out]
    y         pointer storing vector y on the GPU.
    @param[inout]
    incy      mublas_int
              specifies the increment for the elements of y.

    @param[in]
    batch_count mublas_int
              number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasHaxpyBatched(mublasHandle_t           handle,
                                              mublas_int               n,
                                              const mublas_half*       alpha,
                                              const mublas_half* const x[],
                                              mublas_int               incx,
                                              mublas_half* const       y[],
                                              mublas_int               incy,
                                              mublas_int               batch_count);

MUBLAS_EXPORT mublasStatus mublasSaxpyBatched(mublasHandle_t     handle,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const x[],
                                              mublas_int         incx,
                                              float* const       y[],
                                              mublas_int         incy,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDaxpyBatched(mublasHandle_t      handle,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const x[],
                                              mublas_int          incx,
                                              double* const       y[],
                                              mublas_int          incy,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCaxpyBatched(mublasHandle_t         handle,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZaxpyBatched(mublasHandle_t               handle,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    axpy_strided_batched   compute y := alpha * x + y over a set of strided batched vectors.

    @param[in]
    handle    mublasHandle_t
              handle to the mublas library context queue.
    @param[in]
    n         mublas_int
    @param[in]
    alpha     specifies the scalar alpha.
    @param[in]
    x         pointer storing vector x on the GPU.
    @param[in]
    incx      mublas_int
              specifies the increment for the elements of x.
    @param[in]
    stridex   mublas_stride
              specifies the increment between vectors of x.
    @param[out]
    y         pointer storing vector y on the GPU.
    @param[inout]
    incy      mublas_int
              specifies the increment for the elements of y.
    @param[in]
    stridey   mublas_stride
              specifies the increment between vectors of y.

    @param[in]
    batch_count mublas_int
              number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasHaxpyStridedBatched(mublasHandle_t     handle,
                                                     mublas_int         n,
                                                     const mublas_half* alpha,
                                                     const mublas_half* x,
                                                     mublas_int         incx,
                                                     mublas_stride      stridex,
                                                     mublas_half*       y,
                                                     mublas_int         incy,
                                                     mublas_stride      stridey,
                                                     mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasSaxpyStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const float*   alpha,
                                                     const float*   x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     float*         y,
                                                     mublas_int     incy,
                                                     mublas_stride  stridey,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDaxpyStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const double*  alpha,
                                                     const double*  x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     double*        y,
                                                     mublas_int     incy,
                                                     mublas_stride  stridey,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCaxpyStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     muComplex*       y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZaxpyStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    asum computes the sum of the magnitudes of elements of a real vector x,
         or the sum of magnitudes of the real and imaginary parts of elements if x is a complex
   vector

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x and y.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x. incx must be > 0.
    @param[inout]
    result
              device pointer or host pointer to store the asum product.
              return is 0.0 if n <= 0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSasum(
    mublasHandle_t handle, mublas_int n, const float* x, mublas_int incx, float* result);

MUBLAS_EXPORT mublasStatus mublasDasum(
    mublasHandle_t handle, mublas_int n, const double* x, mublas_int incx, double* result);

MUBLAS_EXPORT mublasStatus mublasScasum(
    mublasHandle_t handle, mublas_int n, const muComplex* x, mublas_int incx, float* result);

MUBLAS_EXPORT mublasStatus mublasDzasum(
    mublasHandle_t handle, mublas_int n, const muDoubleComplex* x, mublas_int incx, double* result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    asum_batched computes the sum of the magnitudes of the elements in a batch of real vectors x_i,
        or the sum of magnitudes of the real and imaginary parts of elements if x_i is a complex
        vector, for i = 1, ..., batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each vector x_i
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[out]
    results
              device array or host array of batch_count size for results.
              return is 0.0 if n, incx<=0.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSasumBatched(mublasHandle_t     handle,
                                              mublas_int         n,
                                              const float* const x[],
                                              mublas_int         incx,
                                              mublas_int         batch_count,
                                              float*             results);

MUBLAS_EXPORT mublasStatus mublasDasumBatched(mublasHandle_t      handle,
                                              mublas_int          n,
                                              const double* const x[],
                                              mublas_int          incx,
                                              mublas_int          batch_count,
                                              double*             results);

MUBLAS_EXPORT mublasStatus mublasScasumBatched(mublasHandle_t         handle,
                                               mublas_int             n,
                                               const muComplex* const x[],
                                               mublas_int             incx,
                                               mublas_int             batch_count,
                                               float*                 results);

MUBLAS_EXPORT mublasStatus mublasDzasumBatched(mublasHandle_t               handle,
                                               mublas_int                   n,
                                               const muDoubleComplex* const x[],
                                               mublas_int                   incx,
                                               mublas_int                   batch_count,
                                               double*                      results);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    asum_strided_batched computes the sum of the magnitudes of elements of a real vectors x_i,
        or the sum of magnitudes of the real and imaginary parts of elements if x_i is a complex
        vector, for i = 1, ..., batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each vector x_i
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    stridex   [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
              There are no restrictions placed on stride_x, however the user should
              take care to ensure that stride_x is of appropriate size, for a typical
              case this means stride_x >= n * incx.
    @param[out]
    results
              device pointer or host pointer to array for storing contiguous batch_count results.
              return is 0.0 if n, incx<=0.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSasumStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const float*   x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     mublas_int     batch_count,
                                                     float*         results);

MUBLAS_EXPORT mublasStatus mublasDasumStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const double*  x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     mublas_int     batch_count,
                                                     double*        results);

MUBLAS_EXPORT mublasStatus mublasScasumStridedBatched(mublasHandle_t   handle,
                                                      mublas_int       n,
                                                      const muComplex* x,
                                                      mublas_int       incx,
                                                      mublas_stride    stridex,
                                                      mublas_int       batch_count,
                                                      float*           results);

MUBLAS_EXPORT mublasStatus mublasDzasumStridedBatched(mublasHandle_t         handle,
                                                      mublas_int             n,
                                                      const muDoubleComplex* x,
                                                      mublas_int             incx,
                                                      mublas_stride          stridex,
                                                      mublas_int             batch_count,
                                                      double*                results);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    nrm2 computes the euclidean norm of a real or complex vector

              result := sqrt( x'*x ) for real vectors
              result := sqrt( x**H*x ) for complex vectors

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    result
              device pointer or host pointer to store the nrm2 product.
              return is 0.0 if n, incx<=0.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSnrm2(
    mublasHandle_t handle, mublas_int n, const float* x, mublas_int incx, float* result);

MUBLAS_EXPORT mublasStatus mublasDnrm2(
    mublasHandle_t handle, mublas_int n, const double* x, mublas_int incx, double* result);

MUBLAS_EXPORT mublasStatus mublasScnrm2(
    mublasHandle_t handle, mublas_int n, const muComplex* x, mublas_int incx, float* result);

MUBLAS_EXPORT mublasStatus mublasDznrm2(
    mublasHandle_t handle, mublas_int n, const muDoubleComplex* x, mublas_int incx, double* result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    nrm2_batched computes the euclidean norm over a batch of real or complex vectors

              result := sqrt( x_i'*x_i ) for real vectors x, for i = 1, ..., batch_count
              result := sqrt( x_i**H*x_i ) for complex vectors x, for i = 1, ..., batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each x_i.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch
    @param[out]
    results
              device pointer or host pointer to array of batch_count size for nrm2 results.
              return is 0.0 for each element if n <= 0, incx<=0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSnrm2Batched(mublasHandle_t     handle,
                                              mublas_int         n,
                                              const float* const x[],
                                              mublas_int         incx,
                                              mublas_int         batch_count,
                                              float*             results);

MUBLAS_EXPORT mublasStatus mublasDnrm2Batched(mublasHandle_t      handle,
                                              mublas_int          n,
                                              const double* const x[],
                                              mublas_int          incx,
                                              mublas_int          batch_count,
                                              double*             results);

MUBLAS_EXPORT mublasStatus mublasScnrm2Batched(mublasHandle_t         handle,
                                               mublas_int             n,
                                               const muComplex* const x[],
                                               mublas_int             incx,
                                               mublas_int             batch_count,
                                               float*                 results);

MUBLAS_EXPORT mublasStatus mublasDznrm2Batched(mublasHandle_t               handle,
                                               mublas_int                   n,
                                               const muDoubleComplex* const x[],
                                               mublas_int                   incx,
                                               mublas_int                   batch_count,
                                               double*                      results);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    nrm2_strided_batched computes the euclidean norm over a batch of real or complex vectors

              := sqrt( x_i'*x_i ) for real vectors x, for i = 1, ..., batch_count
              := sqrt( x_i**H*x_i ) for complex vectors, for i = 1, ..., batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each x_i.
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    stridex   [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
              There are no restrictions placed on stride_x, however the user should
              take care to ensure that stride_x is of appropriate size, for a typical
              case this means stride_x >= n * incx.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch
    @param[out]
    results
              device pointer or host pointer to array for storing contiguous batch_count results.
              return is 0.0 for each element if n <= 0, incx<=0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSnrm2StridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const float*   x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     mublas_int     batch_count,
                                                     float*         results);

MUBLAS_EXPORT mublasStatus mublasDnrm2StridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     const double*  x,
                                                     mublas_int     incx,
                                                     mublas_stride  stridex,
                                                     mublas_int     batch_count,
                                                     double*        results);

MUBLAS_EXPORT mublasStatus mublasScnrm2StridedBatched(mublasHandle_t   handle,
                                                      mublas_int       n,
                                                      const muComplex* x,
                                                      mublas_int       incx,
                                                      mublas_stride    stridex,
                                                      mublas_int       batch_count,
                                                      float*           results);

MUBLAS_EXPORT mublasStatus mublasDznrm2StridedBatched(mublasHandle_t         handle,
                                                      mublas_int             n,
                                                      const muDoubleComplex* x,
                                                      mublas_int             incx,
                                                      mublas_stride          stridex,
                                                      mublas_int             batch_count,
                                                      double*                results);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    amax finds the first index of the element of maximum magnitude of a vector x.
   vector

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    result
              device pointer or host pointer to store the amax index.
              return is 0.0 if n, incx<=0.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasIsamax(
    mublasHandle_t handle, mublas_int n, const float* x, mublas_int incx, mublas_int* result);

MUBLAS_EXPORT mublasStatus mublasIdamax(
    mublasHandle_t handle, mublas_int n, const double* x, mublas_int incx, mublas_int* result);

MUBLAS_EXPORT mublasStatus mublasIcamax(
    mublasHandle_t handle, mublas_int n, const muComplex* x, mublas_int incx, mublas_int* result);

MUBLAS_EXPORT mublasStatus mublasIzamax(mublasHandle_t         handle,
                                        mublas_int             n,
                                        const muDoubleComplex* x,
                                        mublas_int             incx,
                                        mublas_int*            result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
     amax_batched finds the first index of the element of maximum magnitude of each vector x_i in a batch, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each vector x_i
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch, must be > 0.
    @param[out]
    result
              device or host array of pointers of batch_count size for results.
              return is 0 if n, incx<=0.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasIsamaxBatched(mublasHandle_t     handle,
                                               mublas_int         n,
                                               const float* const x[],
                                               mublas_int         incx,
                                               mublas_int         batch_count,
                                               mublas_int*        result);
MUBLAS_EXPORT mublasStatus mublasIdamaxBatched(mublasHandle_t      handle,
                                               mublas_int          n,
                                               const double* const x[],
                                               mublas_int          incx,
                                               mublas_int          batch_count,
                                               mublas_int*         result);
MUBLAS_EXPORT mublasStatus mublasIcamaxBatched(mublasHandle_t         handle,
                                               mublas_int             n,
                                               const muComplex* const x[],
                                               mublas_int             incx,
                                               mublas_int             batch_count,
                                               mublas_int*            result);
MUBLAS_EXPORT mublasStatus mublasIzamaxBatched(mublasHandle_t               handle,
                                               mublas_int                   n,
                                               const muDoubleComplex* const x[],
                                               mublas_int                   incx,
                                               mublas_int                   batch_count,
                                               mublas_int*                  result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
     amax_strided_batched finds the first index of the element of maximum magnitude of each vector x_i in a batch, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each vector x_i
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    stridex   [mublas_stride]
              specifies the pointer increment between one x_i and the next x_(i + 1).
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch
    @param[out]
    result
              device or host pointer for storing contiguous batch_count results.
              return is 0 if n <= 0, incx<=0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasIsamaxStridedBatched(mublasHandle_t handle,
                                                      mublas_int     n,
                                                      const float*   x,
                                                      mublas_int     incx,
                                                      mublas_stride  stridex,
                                                      mublas_int     batch_count,
                                                      mublas_int*    result);

MUBLAS_EXPORT mublasStatus mublasIdamaxStridedBatched(mublasHandle_t handle,
                                                      mublas_int     n,
                                                      const double*  x,
                                                      mublas_int     incx,
                                                      mublas_stride  stridex,
                                                      mublas_int     batch_count,
                                                      mublas_int*    result);

MUBLAS_EXPORT mublasStatus mublasIcamaxStridedBatched(mublasHandle_t   handle,
                                                      mublas_int       n,
                                                      const muComplex* x,
                                                      mublas_int       incx,
                                                      mublas_stride    stridex,
                                                      mublas_int       batch_count,
                                                      mublas_int*      result);

MUBLAS_EXPORT mublasStatus mublasIzamaxStridedBatched(mublasHandle_t         handle,
                                                      mublas_int             n,
                                                      const muDoubleComplex* x,
                                                      mublas_int             incx,
                                                      mublas_stride          stridex,
                                                      mublas_int             batch_count,
                                                      mublas_int*            result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    amin finds the first index of the element of minimum magnitude of a vector x.

   vector

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    result
              device pointer or host pointer to store the amin index.
              return is 0.0 if n, incx<=0.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasIsamin(
    mublasHandle_t handle, mublas_int n, const float* x, mublas_int incx, mublas_int* result);

MUBLAS_EXPORT mublasStatus mublasIdamin(
    mublasHandle_t handle, mublas_int n, const double* x, mublas_int incx, mublas_int* result);

MUBLAS_EXPORT mublasStatus mublasIcamin(
    mublasHandle_t handle, mublas_int n, const muComplex* x, mublas_int incx, mublas_int* result);

MUBLAS_EXPORT mublasStatus mublasIzamin(mublasHandle_t         handle,
                                        mublas_int             n,
                                        const muDoubleComplex* x,
                                        mublas_int             incx,
                                        mublas_int*            result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    amin_batched finds the first index of the element of minimum magnitude of each vector x_i in a batch, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each vector x_i
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch, must be > 0.
    @param[out]
    result
              device or host pointers to array of batch_count size for results.
              return is 0 if n, incx<=0.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasIsaminBatched(mublasHandle_t     handle,
                                               mublas_int         n,
                                               const float* const x[],
                                               mublas_int         incx,
                                               mublas_int         batch_count,
                                               mublas_int*        result);

MUBLAS_EXPORT mublasStatus mublasIdaminBatched(mublasHandle_t      handle,
                                               mublas_int          n,
                                               const double* const x[],
                                               mublas_int          incx,
                                               mublas_int          batch_count,
                                               mublas_int*         result);

MUBLAS_EXPORT mublasStatus mublasIcaminBatched(mublasHandle_t         handle,
                                               mublas_int             n,
                                               const muComplex* const x[],
                                               mublas_int             incx,
                                               mublas_int             batch_count,
                                               mublas_int*            result);

MUBLAS_EXPORT mublasStatus mublasIzaminBatched(mublasHandle_t               handle,
                                               mublas_int                   n,
                                               const muDoubleComplex* const x[],
                                               mublas_int                   incx,
                                               mublas_int                   batch_count,
                                               mublas_int*                  result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
     amin_strided_batched finds the first index of the element of minimum magnitude of each vector x_i in a batch, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each vector x_i
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    stridex   [mublas_stride]
              specifies the pointer increment between one x_i and the next x_(i + 1)
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch
    @param[out]
    result
              device or host pointer to array for storing contiguous batch_count results.
              return is 0 if n <= 0, incx<=0.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasIsaminStridedBatched(mublasHandle_t handle,
                                                      mublas_int     n,
                                                      const float*   x,
                                                      mublas_int     incx,
                                                      mublas_stride  stridex,
                                                      mublas_int     batch_count,
                                                      mublas_int*    result);

MUBLAS_EXPORT mublasStatus mublasIdaminStridedBatched(mublasHandle_t handle,
                                                      mublas_int     n,
                                                      const double*  x,
                                                      mublas_int     incx,
                                                      mublas_stride  stridex,
                                                      mublas_int     batch_count,
                                                      mublas_int*    result);

MUBLAS_EXPORT mublasStatus mublasIcaminStridedBatched(mublasHandle_t   handle,
                                                      mublas_int       n,
                                                      const muComplex* x,
                                                      mublas_int       incx,
                                                      mublas_stride    stridex,
                                                      mublas_int       batch_count,
                                                      mublas_int*      result);

MUBLAS_EXPORT mublasStatus mublasIzaminStridedBatched(mublasHandle_t         handle,
                                                      mublas_int             n,
                                                      const muDoubleComplex* x,
                                                      mublas_int             incx,
                                                      mublas_stride          stridex,
                                                      mublas_int             batch_count,
                                                      mublas_int*            result);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rot applies the Givens rotation matrix defined by c=cos(alpha) and s=sin(alpha) to vectors x and y.
        Scalars c and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in the x and y vectors.
    @param[inout]
    x       device pointer storing vector x.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of x.
    @param[inout]
    y       device pointer storing vector y.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of y.
    @param[in]
    c       device pointer or host pointer storing scalar cosine component of the rotation matrix.
    @param[in]
    s       device pointer or host pointer storing scalar sine component of the rotation matrix.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrot(mublasHandle_t handle,
                                      mublas_int     n,
                                      float*         x,
                                      mublas_int     incx,
                                      float*         y,
                                      mublas_int     incy,
                                      const float*   c,
                                      const float*   s);

MUBLAS_EXPORT mublasStatus mublasDrot(mublasHandle_t handle,
                                      mublas_int     n,
                                      double*        x,
                                      mublas_int     incx,
                                      double*        y,
                                      mublas_int     incy,
                                      const double*  c,
                                      const double*  s);

MUBLAS_EXPORT mublasStatus mublasCrot(mublasHandle_t   handle,
                                      mublas_int       n,
                                      muComplex*       x,
                                      mublas_int       incx,
                                      muComplex*       y,
                                      mublas_int       incy,
                                      const float*     c,
                                      const muComplex* s);

MUBLAS_EXPORT mublasStatus mublasCsrot(mublasHandle_t handle,
                                       mublas_int     n,
                                       muComplex*     x,
                                       mublas_int     incx,
                                       muComplex*     y,
                                       mublas_int     incy,
                                       const float*   c,
                                       const float*   s);

MUBLAS_EXPORT mublasStatus mublasZrot(mublasHandle_t         handle,
                                      mublas_int             n,
                                      muDoubleComplex*       x,
                                      mublas_int             incx,
                                      muDoubleComplex*       y,
                                      mublas_int             incy,
                                      const double*          c,
                                      const muDoubleComplex* s);

MUBLAS_EXPORT mublasStatus mublasZdrot(mublasHandle_t   handle,
                                       mublas_int       n,
                                       muDoubleComplex* x,
                                       mublas_int       incx,
                                       muDoubleComplex* y,
                                       mublas_int       incy,
                                       const double*    c,
                                       const double*    s);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rot_batched applies the Givens rotation matrix defined by c=cos(alpha) and s=sin(alpha) to batched vectors x_i and y_i, for i = 1, ..., batch_count.
        Scalars c and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in each x_i and y_i vectors.
    @param[inout]
    x       device array of deivce pointers storing each vector x_i.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of each x_i.
    @param[inout]
    y       device array of device pointers storing each vector y_i.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of each y_i.
    @param[in]
    c       device pointer or host pointer to scalar cosine component of the rotation matrix.
    @param[in]
    s       device pointer or host pointer to scalar sine component of the rotation matrix.
    @param[in]
    batch_count [mublas_int]
                the number of x and y arrays, i.e. the number of batches.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotBatched(mublasHandle_t handle,
                                             mublas_int     n,
                                             float* const   x[],
                                             mublas_int     incx,
                                             float* const   y[],
                                             mublas_int     incy,
                                             const float*   c,
                                             const float*   s,
                                             mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotBatched(mublasHandle_t handle,
                                             mublas_int     n,
                                             double* const  x[],
                                             mublas_int     incx,
                                             double* const  y[],
                                             mublas_int     incy,
                                             const double*  c,
                                             const double*  s,
                                             mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCrotBatched(mublasHandle_t   handle,
                                             mublas_int       n,
                                             muComplex* const x[],
                                             mublas_int       incx,
                                             muComplex* const y[],
                                             mublas_int       incy,
                                             const float*     c,
                                             const muComplex* s,
                                             mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCsrotBatched(mublasHandle_t   handle,
                                              mublas_int       n,
                                              muComplex* const x[],
                                              mublas_int       incx,
                                              muComplex* const y[],
                                              mublas_int       incy,
                                              const float*     c,
                                              const float*     s,
                                              mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZrotBatched(mublasHandle_t         handle,
                                             mublas_int             n,
                                             muDoubleComplex* const x[],
                                             mublas_int             incx,
                                             muDoubleComplex* const y[],
                                             mublas_int             incy,
                                             const double*          c,
                                             const muDoubleComplex* s,
                                             mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZdrotBatched(mublasHandle_t         handle,
                                              mublas_int             n,
                                              muDoubleComplex* const x[],
                                              mublas_int             incx,
                                              muDoubleComplex* const y[],
                                              mublas_int             incy,
                                              const double*          c,
                                              const double*          s,
                                              mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rot_strided_batched applies the Givens rotation matrix defined by c=cos(alpha) and s=sin(alpha) to strided batched vectors x_i and y_i, for i = 1, ..., batch_count.
        Scalars c and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in each x_i and y_i vectors.
    @param[inout]
    x       device pointer to the first vector x_1.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of each x_i.
    @param[in]
    stride_x [mublas_stride]
             specifies the increment from the beginning of x_i to the beginning of x_(i+1)
    @param[inout]
    y       device pointer to the first vector y_1.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of each y_i.
    @param[in]
    stride_y [mublas_stride]
             specifies the increment from the beginning of y_i to the beginning of y_(i+1)
    @param[in]
    c       device pointer or host pointer to scalar cosine component of the rotation matrix.
    @param[in]
    s       device pointer or host pointer to scalar sine component of the rotation matrix.
    @param[in]
    batch_count [mublas_int]
            the number of x and y arrays, i.e. the number of batches.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotStridedBatched(mublasHandle_t handle,
                                                    mublas_int     n,
                                                    float*         x,
                                                    mublas_int     incx,
                                                    mublas_stride  stride_x,
                                                    float*         y,
                                                    mublas_int     incy,
                                                    mublas_stride  stride_y,
                                                    const float*   c,
                                                    const float*   s,
                                                    mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotStridedBatched(mublasHandle_t handle,
                                                    mublas_int     n,
                                                    double*        x,
                                                    mublas_int     incx,
                                                    mublas_stride  stride_x,
                                                    double*        y,
                                                    mublas_int     incy,
                                                    mublas_stride  stride_y,
                                                    const double*  c,
                                                    const double*  s,
                                                    mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCrotStridedBatched(mublasHandle_t   handle,
                                                    mublas_int       n,
                                                    muComplex*       x,
                                                    mublas_int       incx,
                                                    mublas_stride    stride_x,
                                                    muComplex*       y,
                                                    mublas_int       incy,
                                                    mublas_stride    stride_y,
                                                    const float*     c,
                                                    const muComplex* s,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCsrotStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     muComplex*     x,
                                                     mublas_int     incx,
                                                     mublas_stride  stride_x,
                                                     muComplex*     y,
                                                     mublas_int     incy,
                                                     mublas_stride  stride_y,
                                                     const float*   c,
                                                     const float*   s,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasZrotStridedBatched(mublasHandle_t         handle,
                                                    mublas_int             n,
                                                    muDoubleComplex*       x,
                                                    mublas_int             incx,
                                                    mublas_stride          stride_x,
                                                    muDoubleComplex*       y,
                                                    mublas_int             incy,
                                                    mublas_stride          stride_y,
                                                    const double*          c,
                                                    const muDoubleComplex* s,
                                                    mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZdrotStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       n,
                                                     muDoubleComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     muDoubleComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     const double*    c,
                                                     const double*    s,
                                                     mublas_int       batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotg creates the Givens rotation matrix for the vector (a b).
         Scalars c and s and arrays a and b may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
         If the pointer mode is set to MUBLAS_POINTER_MODE_HOST, this function blocks the CPU until the GPU has finished and the results are available in host memory.
         If the pointer mode is set to MUBLAS_POINTER_MODE_DEVICE, this function returns immediately and synchronization is required to read the results.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[inout]
    a       device pointer or host pointer to input vector element, overwritten with r.
    @param[inout]
    b       device pointer or host pointer to input vector element, overwritten with z.
    @param[inout]
    c       device pointer or host pointer to cosine element of Givens rotation.
    @param[inout]
    s       device pointer or host pointer sine element of Givens rotation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus
    mublasSrotg(mublasHandle_t handle, float* a, float* b, float* c, float* s);

MUBLAS_EXPORT mublasStatus
    mublasDrotg(mublasHandle_t handle, double* a, double* b, double* c, double* s);

MUBLAS_EXPORT mublasStatus
    mublasCrotg(mublasHandle_t handle, muComplex* a, muComplex* b, float* c, muComplex* s);

MUBLAS_EXPORT mublasStatus mublasZrotg(
    mublasHandle_t handle, muDoubleComplex* a, muDoubleComplex* b, double* c, muDoubleComplex* s);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotg_batched creates the Givens rotation matrix for the batched vectors (a_i b_i), for i = 1, ..., batch_count.
         a, b, c, and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
         If the pointer mode is set to MUBLAS_POINTER_MODE_HOST, this function blocks the CPU until the GPU has finished and the results are available in host memory.
         If the pointer mode is set to MUBLAS_POINTER_MODE_DEVICE, this function returns immediately and synchronization is required to read the results.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[inout]
    a       device array of device pointers storing each single input vector element a_i, overwritten with r_i.
    @param[inout]
    b       device array of device pointers storing each single input vector element b_i, overwritten with z_i.
    @param[inout]
    c       device array of device pointers storing each cosine element of Givens rotation for the batch.
    @param[inout]
    s       device array of device pointers storing each sine element of Givens rotation for the batch.
    @param[in]
    batch_count [mublas_int]
                number of batches (length of arrays a, b, c, and s).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotgBatched(mublasHandle_t handle,
                                              float* const   a[],
                                              float* const   b[],
                                              float* const   c[],
                                              float* const   s[],
                                              mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotgBatched(mublasHandle_t handle,
                                              double* const  a[],
                                              double* const  b[],
                                              double* const  c[],
                                              double* const  s[],
                                              mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCrotgBatched(mublasHandle_t   handle,
                                              muComplex* const a[],
                                              muComplex* const b[],
                                              float* const     c[],
                                              muComplex* const s[],
                                              mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZrotgBatched(mublasHandle_t         handle,
                                              muDoubleComplex* const a[],
                                              muDoubleComplex* const b[],
                                              double* const          c[],
                                              muDoubleComplex* const s[],
                                              mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotg_strided_batched creates the Givens rotation matrix for the strided batched vectors (a_i b_i), for i = 1, ..., batch_count.
         a, b, c, and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
         If the pointer mode is set to MUBLAS_POINTER_MODE_HOST, this function blocks the CPU until the GPU has finished and the results are available in host memory.
         If the pointer mode is set to MUBLAS_POINTER_MODE_DEVICE, this function returns immediately and synchronization is required to read the results.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[inout]
    a       device strided_batched pointer or host strided_batched pointer to first single input vector element a_1, overwritten with r.
    @param[in]
    stride_a [mublas_stride]
             distance between elements of a in batch (distance between a_i and a_(i + 1))
    @param[inout]
    b       device strided_batched pointer or host strided_batched pointer to first single input vector element b_1, overwritten with z.
    @param[in]
    stride_b [mublas_stride]
             distance between elements of b in batch (distance between b_i and b_(i + 1))
    @param[inout]
    c       device strided_batched pointer or host strided_batched pointer to first cosine element of Givens rotations c_1.
    @param[in]
    stride_c [mublas_stride]
             distance between elements of c in batch (distance between c_i and c_(i + 1))
    @param[inout]
    s       device strided_batched pointer or host strided_batched pointer to sine element of Givens rotations s_1.
    @param[in]
    stride_s [mublas_stride]
             distance between elements of s in batch (distance between s_i and s_(i + 1))
    @param[in]
    batch_count [mublas_int]
                number of batches (length of arrays a, b, c, and s).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotgStridedBatched(mublasHandle_t handle,
                                                     float*         a,
                                                     mublas_stride  stride_a,
                                                     float*         b,
                                                     mublas_stride  stride_b,
                                                     float*         c,
                                                     mublas_stride  stride_c,
                                                     float*         s,
                                                     mublas_stride  stride_s,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotgStridedBatched(mublasHandle_t handle,
                                                     double*        a,
                                                     mublas_stride  stride_a,
                                                     double*        b,
                                                     mublas_stride  stride_b,
                                                     double*        c,
                                                     mublas_stride  stride_c,
                                                     double*        s,
                                                     mublas_stride  stride_s,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCrotgStridedBatched(mublasHandle_t handle,
                                                     muComplex*     a,
                                                     mublas_stride  stride_a,
                                                     muComplex*     b,
                                                     mublas_stride  stride_b,
                                                     float*         c,
                                                     mublas_stride  stride_c,
                                                     muComplex*     s,
                                                     mublas_stride  stride_s,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasZrotgStridedBatched(mublasHandle_t   handle,
                                                     muDoubleComplex* a,
                                                     mublas_stride    stride_a,
                                                     muDoubleComplex* b,
                                                     mublas_stride    stride_b,
                                                     double*          c,
                                                     mublas_stride    stride_c,
                                                     muDoubleComplex* s,
                                                     mublas_stride    stride_s,
                                                     mublas_int       batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotm applies the modified Givens rotation matrix defined by param to vectors x and y.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in the x and y vectors.
    @param[inout]
    x       device pointer storing vector x.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of x.
    @param[inout]
    y       device pointer storing vector y.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of y.
    @param[in]
    param   device vector or host vector of 5 elements defining the rotation.
            param[0] = flag
            param[1] = H11
            param[2] = H21
            param[3] = H12
            param[4] = H22
            The flag parameter defines the form of H:
            flag = -1 => H = ( H11 H12 H21 H22 )
            flag =  0 => H = ( 1.0 H12 H21 1.0 )
            flag =  1 => H = ( H11 1.0 -1.0 H22 )
            flag = -2 => H = ( 1.0 0.0 0.0 1.0 )
            param may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotm(mublasHandle_t handle,
                                       mublas_int     n,
                                       float*         x,
                                       mublas_int     incx,
                                       float*         y,
                                       mublas_int     incy,
                                       const float*   param);

MUBLAS_EXPORT mublasStatus mublasDrotm(mublasHandle_t handle,
                                       mublas_int     n,
                                       double*        x,
                                       mublas_int     incx,
                                       double*        y,
                                       mublas_int     incy,
                                       const double*  param);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotm_batched applies the modified Givens rotation matrix defined by param_i to batched vectors x_i and y_i, for i = 1, ..., batch_count.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in the x and y vectors.
    @param[inout]
    x       device array of device pointers storing each vector x_i.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of each x_i.
    @param[inout]
    y       device array of device pointers storing each vector y_1.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of each y_i.
    @param[in]
    param   device array of device vectors of 5 elements defining the rotation.
            param[0] = flag
            param[1] = H11
            param[2] = H21
            param[3] = H12
            param[4] = H22
            The flag parameter defines the form of H:
            flag = -1 => H = ( H11 H12 H21 H22 )
            flag =  0 => H = ( 1.0 H12 H21 1.0 )
            flag =  1 => H = ( H11 1.0 -1.0 H22 )
            flag = -2 => H = ( 1.0 0.0 0.0 1.0 )
            param may ONLY be stored on the device for the batched version of this function.
    @param[in]
    batch_count [mublas_int]
                the number of x and y arrays, i.e. the number of batches.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotmBatched(mublasHandle_t     handle,
                                              mublas_int         n,
                                              float* const       x[],
                                              mublas_int         incx,
                                              float* const       y[],
                                              mublas_int         incy,
                                              const float* const param[],
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotmBatched(mublasHandle_t      handle,
                                              mublas_int          n,
                                              double* const       x[],
                                              mublas_int          incx,
                                              double* const       y[],
                                              mublas_int          incy,
                                              const double* const param[],
                                              mublas_int          batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotm_strided_batched applies the modified Givens rotation matrix defined by param_i to strided batched vectors x_i and y_i, for i = 1, ..., batch_count

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in the x and y vectors.
    @param[inout]
    x       device pointer pointing to first strided batched vector x_1.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of each x_i.
    @param[in]
    stride_x [mublas_stride]
             specifies the increment between the beginning of x_i and x_(i + 1)
    @param[inout]
    y       device pointer pointing to first strided batched vector y_1.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of each y_i.
    @param[in]
    stride_y [mublas_stride]
             specifies the increment between the beginning of y_i and y_(i + 1)
    @param[in]
    param   device pointer pointing to first array of 5 elements defining the rotation (param_1).
            param[0] = flag
            param[1] = H11
            param[2] = H21
            param[3] = H12
            param[4] = H22
            The flag parameter defines the form of H:
            flag = -1 => H = ( H11 H12 H21 H22 )
            flag =  0 => H = ( 1.0 H12 H21 1.0 )
            flag =  1 => H = ( H11 1.0 -1.0 H22 )
            flag = -2 => H = ( 1.0 0.0 0.0 1.0 )
            param may ONLY be stored on the device for the strided_batched version of this function.
    @param[in]
    stride_param [mublas_stride]
                 specifies the increment between the beginning of param_i and param_(i + 1)
    @param[in]
    batch_count [mublas_int]
                the number of x and y arrays, i.e. the number of batches.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotmStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     float*         x,
                                                     mublas_int     incx,
                                                     mublas_stride  stride_x,
                                                     float*         y,
                                                     mublas_int     incy,
                                                     mublas_stride  stride_y,
                                                     const float*   param,
                                                     mublas_stride  stride_param,
                                                     mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotmStridedBatched(mublasHandle_t handle,
                                                     mublas_int     n,
                                                     double*        x,
                                                     mublas_int     incx,
                                                     mublas_stride  stride_x,
                                                     double*        y,
                                                     mublas_int     incy,
                                                     mublas_stride  stride_y,
                                                     const double*  param,
                                                     mublas_stride  stride_param,
                                                     mublas_int     batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotmg creates the modified Givens rotation matrix for the vector (d1 * x1, d2 * y1).
          Parameters may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
          If the pointer mode is set to MUBLAS_POINTER_MODE_HOST, this function blocks the CPU until the GPU has finished and the results are available in host memory.
          If the pointer mode is set to MUBLAS_POINTER_MODE_DEVICE, this function returns immediately and synchronization is required to read the results.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[inout]
    d1      device pointer or host pointer to input scalar that is overwritten.
    @param[inout]
    d2      device pointer or host pointer to input scalar that is overwritten.
    @param[inout]
    x1      device pointer or host pointer to input scalar that is overwritten.
    @param[in]
    y1      device pointer or host pointer to input scalar.
    @param[out]
    param   device vector or host vector of 5 elements defining the rotation.
            param[0] = flag
            param[1] = H11
            param[2] = H21
            param[3] = H12
            param[4] = H22
            The flag parameter defines the form of H:
            flag = -1 => H = ( H11 H12 H21 H22 )
            flag =  0 => H = ( 1.0 H12 H21 1.0 )
            flag =  1 => H = ( H11 1.0 -1.0 H22 )
            flag = -2 => H = ( 1.0 0.0 0.0 1.0 )
            param may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotmg(
    mublasHandle_t handle, float* d1, float* d2, float* x1, const float* y1, float* param);

MUBLAS_EXPORT mublasStatus mublasDrotmg(
    mublasHandle_t handle, double* d1, double* d2, double* x1, const double* y1, double* param);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotmg_batched creates the modified Givens rotation matrix for the batched vectors (d1_i * x1_i, d2_i * y1_i), for i = 1, ..., batch_count.
          Parameters may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
          If the pointer mode is set to MUBLAS_POINTER_MODE_HOST, this function blocks the CPU until the GPU has finished and the results are available in host memory.
          If the pointer mode is set to MUBLAS_POINTER_MODE_DEVICE, this function returns immediately and synchronization is required to read the results.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[inout]
    d1      device batched array or host batched array of input scalars that is overwritten.
    @param[inout]
    d2      device batched array or host batched array of input scalars that is overwritten.
    @param[inout]
    x1      device batched array or host batched array of input scalars that is overwritten.
    @param[in]
    y1      device batched array or host batched array of input scalars.
    @param[out]
    param   device batched array or host batched array of vectors of 5 elements defining the rotation.
            param[0] = flag
            param[1] = H11
            param[2] = H21
            param[3] = H12
            param[4] = H22
            The flag parameter defines the form of H:
            flag = -1 => H = ( H11 H12 H21 H22 )
            flag =  0 => H = ( 1.0 H12 H21 1.0 )
            flag =  1 => H = ( H11 1.0 -1.0 H22 )
            flag = -2 => H = ( 1.0 0.0 0.0 1.0 )
            param may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
    @param[in]
    batch_count [mublas_int]
                the number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotmgBatched(mublasHandle_t     handle,
                                               float* const       d1[],
                                               float* const       d2[],
                                               float* const       x1[],
                                               const float* const y1[],
                                               float* const       param[],
                                               mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotmgBatched(mublasHandle_t      handle,
                                               double* const       d1[],
                                               double* const       d2[],
                                               double* const       x1[],
                                               const double* const y1[],
                                               double* const       param[],
                                               mublas_int          batch_count);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rotmg_strided_batched creates the modified Givens rotation matrix for the strided batched vectors (d1_i * x1_i, d2_i * y1_i), for i = 1, ..., batch_count.
          Parameters may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
          If the pointer mode is set to MUBLAS_POINTER_MODE_HOST, this function blocks the CPU until the GPU has finished and the results are available in host memory.
          If the pointer mode is set to MUBLAS_POINTER_MODE_DEVICE, this function returns immediately and synchronization is required to read the results.

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[inout]
    d1      device strided_batched array or host strided_batched array of input scalars that is overwritten.
    @param[in]
    stride_d1 [mublas_stride]
              specifies the increment between the beginning of d1_i and d1_(i+1)
    @param[inout]
    d2      device strided_batched array or host strided_batched array of input scalars that is overwritten.
    @param[in]
    stride_d2 [mublas_stride]
              specifies the increment between the beginning of d2_i and d2_(i+1)
    @param[inout]
    x1      device strided_batched array or host strided_batched array of input scalars that is overwritten.
    @param[in]
    stride_x1 [mublas_stride]
              specifies the increment between the beginning of x1_i and x1_(i+1)
    @param[in]
    y1      device strided_batched array or host strided_batched array of input scalars.
    @param[in]
    stride_y1 [mublas_stride]
              specifies the increment between the beginning of y1_i and y1_(i+1)
    @param[out]
    param   device strided_batched array or host strided_batched array of vectors of 5 elements defining the rotation.
            param[0] = flag
            param[1] = H11
            param[2] = H21
            param[3] = H12
            param[4] = H22
            The flag parameter defines the form of H:
            flag = -1 => H = ( H11 H12 H21 H22 )
            flag =  0 => H = ( 1.0 H12 H21 1.0 )
            flag =  1 => H = ( H11 1.0 -1.0 H22 )
            flag = -2 => H = ( 1.0 0.0 0.0 1.0 )
            param may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.
    @param[in]
    stride_param [mublas_stride]
                 specifies the increment between the beginning of param_i and param_(i + 1)
    @param[in]
    batch_count [mublas_int]
                the number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSrotmgStridedBatched(mublasHandle_t handle,
                                                      float*         d1,
                                                      mublas_stride  stride_d1,
                                                      float*         d2,
                                                      mublas_stride  stride_d2,
                                                      float*         x1,
                                                      mublas_stride  stride_x1,
                                                      const float*   y1,
                                                      mublas_stride  stride_y1,
                                                      float*         param,
                                                      mublas_stride  stride_param,
                                                      mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDrotmgStridedBatched(mublasHandle_t handle,
                                                      double*        d1,
                                                      mublas_stride  stride_d1,
                                                      double*        d2,
                                                      mublas_stride  stride_d2,
                                                      double*        x1,
                                                      mublas_stride  stride_x1,
                                                      const double*  y1,
                                                      mublas_stride  stride_y1,
                                                      double*        param,
                                                      mublas_stride  stride_param,
                                                      mublas_int     batch_count);
//! @}

/*
 * ===========================================================================
 *    level 2 BLAS
 * ===========================================================================
 */

/*! @{
    \brief BLAS Level 2 API

    \details
    gbmv performs one of the matrix-vector operations

        y := alpha*A*x    + beta*y,   or
        y := alpha*A**T*x + beta*y,   or
        y := alpha*A**H*x + beta*y,

    where alpha and beta are scalars, x and y are vectors and A is an
    m by n banded matrix with kl sub-diagonals and ku super-diagonals.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    trans     [mublasOperation_t]
              indicates whether matrix A is tranposed (conjugated) or not
    @param[in]
    m         [mublas_int]
              number of rows of matrix A
    @param[in]
    n         [mublas_int]
              number of columns of matrix A
    @param[in]
    kl        [mublas_int]
              number of sub-diagonals of A
    @param[in]
    ku        [mublas_int]
              number of super-diagonals of A
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
        A     device pointer storing banded matrix A.
              Leading (kl + ku + 1) by n part of the matrix contains the coefficients
              of the banded matrix. The leading diagonal resides in row (ku + 1) with
              the first super-diagonal above on the RHS of row ku. The first sub-diagonal
              resides below on the LHS of row ku + 2. This propogates up and down across
              sub/super-diagonals.
                Ex: (m = n = 7; ku = 2, kl = 2)
                1 2 3 0 0 0 0             0 0 3 3 3 3 3
                4 1 2 3 0 0 0             0 2 2 2 2 2 2
                5 4 1 2 3 0 0    ---->    1 1 1 1 1 1 1
                0 5 4 1 2 3 0             4 4 4 4 4 4 0
                0 0 5 4 1 2 0             5 5 5 5 5 0 0
                0 0 0 5 4 1 2             0 0 0 0 0 0 0
                0 0 0 0 5 4 1             0 0 0 0 0 0 0
              Note that the empty elements which don't correspond to data will not
              be referenced.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A. Must be >= (kl + ku + 1)
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgbmv(mublasHandle_t    handle,
                                       mublasOperation_t trans,
                                       mublas_int        m,
                                       mublas_int        n,
                                       mublas_int        kl,
                                       mublas_int        ku,
                                       const float*      alpha,
                                       const float*      A,
                                       mublas_int        lda,
                                       const float*      x,
                                       mublas_int        incx,
                                       const float*      beta,
                                       float*            y,
                                       mublas_int        incy);

MUBLAS_EXPORT mublasStatus mublasDgbmv(mublasHandle_t    handle,
                                       mublasOperation_t trans,
                                       mublas_int        m,
                                       mublas_int        n,
                                       mublas_int        kl,
                                       mublas_int        ku,
                                       const double*     alpha,
                                       const double*     A,
                                       mublas_int        lda,
                                       const double*     x,
                                       mublas_int        incx,
                                       const double*     beta,
                                       double*           y,
                                       mublas_int        incy);

MUBLAS_EXPORT mublasStatus mublasCgbmv(mublasHandle_t    handle,
                                       mublasOperation_t trans,
                                       mublas_int        m,
                                       mublas_int        n,
                                       mublas_int        kl,
                                       mublas_int        ku,
                                       const muComplex*  alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       const muComplex*  x,
                                       mublas_int        incx,
                                       const muComplex*  beta,
                                       muComplex*        y,
                                       mublas_int        incy);

MUBLAS_EXPORT mublasStatus mublasZgbmv(mublasHandle_t         handle,
                                       mublasOperation_t      trans,
                                       mublas_int             m,
                                       mublas_int             n,
                                       mublas_int             kl,
                                       mublas_int             ku,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    gbmv_batched performs one of the matrix-vector operations

        y_i := alpha*A_i*x_i    + beta*y_i,   or
        y_i := alpha*A_i**T*x_i + beta*y_i,   or
        y_i := alpha*A_i**H*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    m by n banded matrix with kl sub-diagonals and ku super-diagonals,
    for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    trans     [mublasOperation_t]
              indicates whether matrix A is tranposed (conjugated) or not
    @param[in]
    m         [mublas_int]
              number of rows of each matrix A_i
    @param[in]
    n         [mublas_int]
              number of columns of each matrix A_i
    @param[in]
    kl        [mublas_int]
              number of sub-diagonals of each A_i
    @param[in]
    ku        [mublas_int]
              number of super-diagonals of each A_i
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
        A     device array of device pointers storing each banded matrix A_i.
              Leading (kl + ku + 1) by n part of the matrix contains the coefficients
              of the banded matrix. The leading diagonal resides in row (ku + 1) with
              the first super-diagonal above on the RHS of row ku. The first sub-diagonal
              resides below on the LHS of row ku + 2. This propogates up and down across
              sub/super-diagonals.
                Ex: (m = n = 7; ku = 2, kl = 2)
                1 2 3 0 0 0 0             0 0 3 3 3 3 3
                4 1 2 3 0 0 0             0 2 2 2 2 2 2
                5 4 1 2 3 0 0    ---->    1 1 1 1 1 1 1
                0 5 4 1 2 3 0             4 4 4 4 4 4 0
                0 0 5 4 1 2 0             5 5 5 5 5 0 0
                0 0 0 5 4 1 2             0 0 0 0 0 0 0
                0 0 0 0 5 4 1             0 0 0 0 0 0 0
              Note that the empty elements which don't correspond to data will not
              be referenced.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. Must be >= (kl + ku + 1)
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    batch_count [mublas_int]
                specifies the number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgbmvBatched(mublasHandle_t     handle,
                                              mublasOperation_t  trans,
                                              mublas_int         m,
                                              mublas_int         n,
                                              mublas_int         kl,
                                              mublas_int         ku,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float* const x[],
                                              mublas_int         incx,
                                              const float*       beta,
                                              float* const       y[],
                                              mublas_int         incy,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDgbmvBatched(mublasHandle_t      handle,
                                              mublasOperation_t   trans,
                                              mublas_int          m,
                                              mublas_int          n,
                                              mublas_int          kl,
                                              mublas_int          ku,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double* const x[],
                                              mublas_int          incx,
                                              const double*       beta,
                                              double* const       y[],
                                              mublas_int          incy,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCgbmvBatched(mublasHandle_t         handle,
                                              mublasOperation_t      trans,
                                              mublas_int             m,
                                              mublas_int             n,
                                              mublas_int             kl,
                                              mublas_int             ku,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex*       beta,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZgbmvBatched(mublasHandle_t               handle,
                                              mublasOperation_t            trans,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              mublas_int                   kl,
                                              mublas_int                   ku,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    gbmv_strided_batched performs one of the matrix-vector operations

        y_i := alpha*A_i*x_i    + beta*y_i,   or
        y_i := alpha*A_i**T*x_i + beta*y_i,   or
        y_i := alpha*A_i**H*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    m by n banded matrix with kl sub-diagonals and ku super-diagonals,
    for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    trans     [mublasOperation_t]
              indicates whether matrix A is tranposed (conjugated) or not
    @param[in]
    m         [mublas_int]
              number of rows of matrix A
    @param[in]
    n         [mublas_int]
              number of columns of matrix A
    @param[in]
    kl        [mublas_int]
              number of sub-diagonals of A
    @param[in]
    ku        [mublas_int]
              number of super-diagonals of A
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
        A     device pointer to first banded matrix (A_1).
              Leading (kl + ku + 1) by n part of the matrix contains the coefficients
              of the banded matrix. The leading diagonal resides in row (ku + 1) with
              the first super-diagonal above on the RHS of row ku. The first sub-diagonal
              resides below on the LHS of row ku + 2. This propogates up and down across
              sub/super-diagonals.
                Ex: (m = n = 7; ku = 2, kl = 2)
                1 2 3 0 0 0 0             0 0 3 3 3 3 3
                4 1 2 3 0 0 0             0 2 2 2 2 2 2
                5 4 1 2 3 0 0    ---->    1 1 1 1 1 1 1
                0 5 4 1 2 3 0             4 4 4 4 4 4 0
                0 0 5 4 1 2 0             5 5 5 5 5 0 0
                0 0 0 5 4 1 2             0 0 0 0 0 0 0
                0 0 0 0 5 4 1             0 0 0 0 0 0 0
              Note that the empty elements which don't correspond to data will not
              be referenced.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A. Must be >= (kl + ku + 1)
    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    x         device pointer to first vector (x_1).
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1)
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device pointer to first vector (y_1).
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    stride_y  [mublas_stride]
              stride from the start of one vector (y_i) and the next one (x_i+1)
    @param[in]
    batch_count [mublas_int]
                specifies the number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgbmvStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t trans,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     mublas_int        kl,
                                                     mublas_int        ku,
                                                     const float*      alpha,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const float*      x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     const float*      beta,
                                                     float*            y,
                                                     mublas_int        incy,
                                                     mublas_stride     stride_y,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDgbmvStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t trans,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     mublas_int        kl,
                                                     mublas_int        ku,
                                                     const double*     alpha,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const double*     x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     const double*     beta,
                                                     double*           y,
                                                     mublas_int        incy,
                                                     mublas_stride     stride_y,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCgbmvStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t trans,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     mublas_int        kl,
                                                     mublas_int        ku,
                                                     const muComplex*  alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const muComplex*  x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     const muComplex*  beta,
                                                     muComplex*        y,
                                                     mublas_int        incy,
                                                     mublas_stride     stride_y,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZgbmvStridedBatched(mublasHandle_t         handle,
                                                     mublasOperation_t      trans,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     mublas_int             kl,
                                                     mublas_int             ku,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stride_y,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    gemv performs one of the matrix-vector operations

        y := alpha*A*x    + beta*y,   or
        y := alpha*A**T*x + beta*y,   or
        y := alpha*A**H*x + beta*y,

    where alpha and beta are scalars, x and y are vectors and A is an
    m by n matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    trans     [mublasOperation_t]
              indicates whether matrix A is tranposed (conjugated) or not
    @param[in]
    m         [mublas_int]
              number of rows of matrix A
    @param[in]
    n         [mublas_int]
              number of columns of matrix A
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgemv(mublasHandle_t    handle,
                                       mublasOperation_t trans,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const float*      alpha,
                                       const float*      A,
                                       mublas_int        lda,
                                       const float*      x,
                                       mublas_int        incx,
                                       const float*      beta,
                                       float*            y,
                                       mublas_int        incy);

MUBLAS_EXPORT mublasStatus mublasDgemv(mublasHandle_t    handle,
                                       mublasOperation_t trans,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const double*     alpha,
                                       const double*     A,
                                       mublas_int        lda,
                                       const double*     x,
                                       mublas_int        incx,
                                       const double*     beta,
                                       double*           y,
                                       mublas_int        incy);

MUBLAS_EXPORT mublasStatus mublasCgemv(mublasHandle_t    handle,
                                       mublasOperation_t trans,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const muComplex*  alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       const muComplex*  x,
                                       mublas_int        incx,
                                       const muComplex*  beta,
                                       muComplex*        y,
                                       mublas_int        incy);

MUBLAS_EXPORT mublasStatus mublasZgemv(mublasHandle_t         handle,
                                       mublasOperation_t      trans,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    gemv_batched performs a batch of matrix-vector operations

        y_i := alpha*A_i*x_i    + beta*y_i,   or
        y_i := alpha*A_i**T*x_i + beta*y_i,   or
        y_i := alpha*A_i**H*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    m by n matrix, for i = 1, ..., batch_count.

    @param[in]
    handle      [mublasHandle_t]
                handle to the mublas library context queue.
    @param[in]
    trans       [mublasOperation_t]
                indicates whether matrices A_i are tranposed (conjugated) or not
    @param[in]
    m           [mublas_int]
                number of rows of each matrix A_i
    @param[in]
    n           [mublas_int]
                number of columns of each matrix A_i
    @param[in]
    alpha       device pointer or host pointer to scalar alpha.
    @param[in]
    A           device array of device pointers storing each matrix A_i.
    @param[in]
    lda         [mublas_int]
                specifies the leading dimension of each matrix A_i.
    @param[in]
    x           device array of device pointers storing each vector x_i.
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of each vector x_i.
    @param[in]
    beta        device pointer or host pointer to scalar beta.
    @param[inout]
    y           device array of device pointers storing each vector y_i.
    @param[in]
    incy        [mublas_int]
                specifies the increment for the elements of each vector y_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgemvBatched(mublasHandle_t     handle,
                                              mublasOperation_t  trans,
                                              mublas_int         m,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float* const x[],
                                              mublas_int         incx,
                                              const float*       beta,
                                              float* const       y[],
                                              mublas_int         incy,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDgemvBatched(mublasHandle_t      handle,
                                              mublasOperation_t   trans,
                                              mublas_int          m,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double* const x[],
                                              mublas_int          incx,
                                              const double*       beta,
                                              double* const       y[],
                                              mublas_int          incy,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCgemvBatched(mublasHandle_t         handle,
                                              mublasOperation_t      trans,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex*       beta,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZgemvBatched(mublasHandle_t               handle,
                                              mublasOperation_t            trans,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    gemv_strided_batched performs a batch of matrix-vector operations

        y_i := alpha*A_i*x_i    + beta*y_i,   or
        y_i := alpha*A_i**T*x_i + beta*y_i,   or
        y_i := alpha*A_i**H*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    m by n matrix, for i = 1, ..., batch_count.

    @param[in]
    handle      [mublasHandle_t]
                handle to the mublas library context queue.
    @param[in]
    transA      [mublasOperation_t]
                indicates whether matrices A_i are tranposed (conjugated) or not
    @param[in]
    m           [mublas_int]
                number of rows of matrices A_i
    @param[in]
    n           [mublas_int]
                number of columns of matrices A_i
    @param[in]
    alpha       device pointer or host pointer to scalar alpha.
    @param[in]
    A           device pointer to the first matrix (A_1) in the batch.
    @param[in]
    lda         [mublas_int]
                specifies the leading dimension of matrices A_i.
    @param[in]
    strideA     [mublas_stride]
                stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    x           device pointer to the first vector (x_1) in the batch.
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of vectors x_i.
    @param[in]
    stridex     [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1).
                There are no restrictions placed on stride_x, however the user should
                take care to ensure that stride_x is of appropriate size. When trans equals MUBLAS_OP_N
                this typically means stride_x >= n * incx, otherwise stride_x >= m * incx.
    @param[in]
    beta        device pointer or host pointer to scalar beta.
    @param[inout]
    y           device pointer to the first vector (y_1) in the batch.
    @param[in]
    incy        [mublas_int]
                specifies the increment for the elements of vectors y_i.
    @param[in]
    stridey     [mublas_stride]
                stride from the start of one vector (y_i) and the next one (y_i+1).
                There are no restrictions placed on stride_y, however the user should
                take care to ensure that stride_y is of appropriate size. When trans equals MUBLAS_OP_N
                this typically means stride_y >= m * incy, otherwise stride_y >= n * incy. stridey should be non zero.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgemvStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const float*      alpha,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     strideA,
                                                     const float*      x,
                                                     mublas_int        incx,
                                                     mublas_stride     stridex,
                                                     const float*      beta,
                                                     float*            y,
                                                     mublas_int        incy,
                                                     mublas_stride     stridey,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDgemvStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const double*     alpha,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     strideA,
                                                     const double*     x,
                                                     mublas_int        incx,
                                                     mublas_stride     stridex,
                                                     const double*     beta,
                                                     double*           y,
                                                     mublas_int        incy,
                                                     mublas_stride     stridey,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCgemvStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const muComplex*  alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     strideA,
                                                     const muComplex*  x,
                                                     mublas_int        incx,
                                                     mublas_stride     stridex,
                                                     const muComplex*  beta,
                                                     muComplex*        y,
                                                     mublas_int        incy,
                                                     mublas_stride     stridey,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZgemvStridedBatched(mublasHandle_t         handle,
                                                     mublasOperation_t      transA,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          strideA,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hbmv performs the matrix-vector operations

        y := alpha*A*x + beta*y

    where alpha and beta are scalars, x and y are n element vectors and A is an
    n by n Hermitian band matrix, with k super-diagonals.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of A is being supplied.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of A is being supplied.
    @param[in]
    n         [mublas_int]
              the order of the matrix A.
    @param[in]
    k         [mublas_int]
              the number of super-diagonals of the matrix A. Must be >= 0.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    A         device pointer storing matrix A. Of dimension (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The leading (k + 1) by n part of A must contain the upper
                triangular band part of the Hermitian matrix, with the leading
                diagonal in row (k + 1), the first super-diagonal on the RHS
                of row k, etc.
                The top left k by x triangle of A will not be referenced.
                    Ex (upper, lda = n = 4, k = 1):
                    A                             Represented matrix
                    (0,0) (5,9) (6,8) (7,7)       (1, 0) (5, 9) (0, 0) (0, 0)
                    (1,0) (2,0) (3,0) (4,0)       (5,-9) (2, 0) (6, 8) (0, 0)
                    (0,0) (0,0) (0,0) (0,0)       (0, 0) (6,-8) (3, 0) (7, 7)
                    (0,0) (0,0) (0,0) (0,0)       (0, 0) (0, 0) (7,-7) (4, 0)

              if uplo == MUBLAS_FILL_MODE_LOWER:
                The leading (k + 1) by n part of A must contain the lower
                triangular band part of the Hermitian matrix, with the leading
                diagonal in row (1), the first sub-diagonal on the LHS of
                row 2, etc.
                The bottom right k by k triangle of A will not be referenced.
                    Ex (lower, lda = 2, n = 4, k = 1):
                    A                               Represented matrix
                    (1,0) (2,0) (3,0) (4,0)         (1, 0) (5,-9) (0, 0) (0, 0)
                    (5,9) (6,8) (7,7) (0,0)         (5, 9) (2, 0) (6,-8) (0, 0)
                                                    (0, 0) (6, 8) (3, 0) (7,-7)
                                                    (0, 0) (0, 0) (7, 7) (4, 0)

              As a Hermitian matrix, the imaginary part of the main diagonal
              of A will not be referenced and is assumed to be == 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A. must be >= k + 1
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChbmv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       mublas_int       k,
                                       const muComplex* alpha,
                                       const muComplex* A,
                                       mublas_int       lda,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* beta,
                                       muComplex*       y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasZhbmv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublas_int             n,
                                       mublas_int             k,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hbmv_batched performs one of the matrix-vector operations

        y_i := alpha*A_i*x_i + beta*y_i

    where alpha and beta are scalars, x_i and y_i are n element vectors and A_i is an
    n by n Hermitian band matrix with k super-diagonals, for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is being supplied.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is being supplied.
    @param[in]
    n         [mublas_int]
              the order of each matrix A_i.
    @param[in]
    k         [mublas_int]
              the number of super-diagonals of each matrix A_i. Must be >= 0.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    A         device array of device pointers storing each matrix_i A of dimension (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The leading (k + 1) by n part of each A_i must contain the upper
                triangular band part of the Hermitian matrix, with the leading
                diagonal in row (k + 1), the first super-diagonal on the RHS
                of row k, etc.
                The top left k by x triangle of each A_i will not be referenced.
                    Ex (upper, lda = n = 4, k = 1):
                    A                             Represented matrix
                    (0,0) (5,9) (6,8) (7,7)       (1, 0) (5, 9) (0, 0) (0, 0)
                    (1,0) (2,0) (3,0) (4,0)       (5,-9) (2, 0) (6, 8) (0, 0)
                    (0,0) (0,0) (0,0) (0,0)       (0, 0) (6,-8) (3, 0) (7, 7)
                    (0,0) (0,0) (0,0) (0,0)       (0, 0) (0, 0) (7,-7) (4, 0)

              if uplo == MUBLAS_FILL_MODE_LOWER:
                The leading (k + 1) by n part of each A_i must contain the lower
                triangular band part of the Hermitian matrix, with the leading
                diagonal in row (1), the first sub-diagonal on the LHS of
                row 2, etc.
                The bottom right k by k triangle of each A_i will not be referenced.
                    Ex (lower, lda = 2, n = 4, k = 1):
                    A                               Represented matrix
                    (1,0) (2,0) (3,0) (4,0)         (1, 0) (5,-9) (0, 0) (0, 0)
                    (5,9) (6,8) (7,7) (0,0)         (5, 9) (2, 0) (6,-8) (0, 0)
                                                    (0, 0) (6, 8) (3, 0) (7,-7)
                                                    (0, 0) (0, 0) (7, 7) (4, 0)

              As a Hermitian matrix, the imaginary part of the main diagonal
              of each A_i will not be referenced and is assumed to be == 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. must be >= max(1, n)
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChbmvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublas_int             n,
                                              mublas_int             k,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex*       beta,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZhbmvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   n,
                                              mublas_int                   k,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hbmv_strided_batched performs one of the matrix-vector operations

        y_i := alpha*A_i*x_i + beta*y_i

    where alpha and beta are scalars, x_i and y_i are n element vectors and A_i is an
    n by n Hermitian band matrix with k super-diagonals, for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is being supplied.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is being supplied.
    @param[in]
    n         [mublas_int]
              the order of each matrix A_i.
    @param[in]
    k         [mublas_int]
              the number of super-diagonals of each matrix A_i. Must be >= 0.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    A         device array pointing to the first matrix A_1. Each A_i is of dimension (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The leading (k + 1) by n part of each A_i must contain the upper
                triangular band part of the Hermitian matrix, with the leading
                diagonal in row (k + 1), the first super-diagonal on the RHS
                of row k, etc.
                The top left k by x triangle of each A_i will not be referenced.
                    Ex (upper, lda = n = 4, k = 1):
                    A                             Represented matrix
                    (0,0) (5,9) (6,8) (7,7)       (1, 0) (5, 9) (0, 0) (0, 0)
                    (1,0) (2,0) (3,0) (4,0)       (5,-9) (2, 0) (6, 8) (0, 0)
                    (0,0) (0,0) (0,0) (0,0)       (0, 0) (6,-8) (3, 0) (7, 7)
                    (0,0) (0,0) (0,0) (0,0)       (0, 0) (0, 0) (7,-7) (4, 0)

              if uplo == MUBLAS_FILL_MODE_LOWER:
                The leading (k + 1) by n part of each A_i must contain the lower
                triangular band part of the Hermitian matrix, with the leading
                diagonal in row (1), the first sub-diagonal on the LHS of
                row 2, etc.
                The bottom right k by k triangle of each A_i will not be referenced.
                    Ex (lower, lda = 2, n = 4, k = 1):
                    A                               Represented matrix
                    (1,0) (2,0) (3,0) (4,0)         (1, 0) (5,-9) (0, 0) (0, 0)
                    (5,9) (6,8) (7,7) (0,0)         (5, 9) (2, 0) (6,-8) (0, 0)
                                                    (0, 0) (6, 8) (3, 0) (7,-7)
                                                    (0, 0) (0, 0) (7, 7) (4, 0)

              As a Hermitian matrix, the imaginary part of the main diagonal
              of each A_i will not be referenced and is assumed to be == 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. must be >= max(1, n)
    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    x         device array pointing to the first vector y_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1)
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device array pointing to the first vector y_1.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    stride_y  [mublas_stride]
              stride from the start of one vector (y_i) and the next one (y_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChbmvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     mublas_int       k,
                                                     const muComplex* alpha,
                                                     const muComplex* A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     const muComplex* beta,
                                                     muComplex*       y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZhbmvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             n,
                                                     mublas_int             k,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stride_y,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hemv performs one of the matrix-vector operations

        y := alpha*A*x + beta*y

    where alpha and beta are scalars, x and y are n element vectors and A is an
    n by n Hermitian matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: the upper triangular part of the Hermitian matrix A is supplied.
              MUBLAS_FILL_MODE_LOWER: the lower triangular part of the Hermitian matrix A is supplied.
    @param[in]
    n         [mublas_int]
              the order of the matrix A.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    A         device pointer storing matrix A. Of dimension (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular part of A must contain
                the upper triangular part of a Hermitian matrix. The lower
                triangular part of A will not be referenced.
              if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular part of A must contain
                the lower triangular part of a Hermitian matrix. The upper
                triangular part of A will not be referenced.
              As a Hermitian matrix, the imaginary part of the main diagonal
              of A will not be referenced and is assumed to be == 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A. must be >= max(1, n)
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChemv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* A,
                                       mublas_int       lda,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* beta,
                                       muComplex*       y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasZhemv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hemv_batched performs one of the matrix-vector operations

        y_i := alpha*A_i*x_i + beta*y_i

    where alpha and beta are scalars, x_i and y_i are n element vectors and A_i is an
    n by n Hermitian matrix, for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: the upper triangular part of the Hermitian matrix A is supplied.
              MUBLAS_FILL_MODE_LOWER: the lower triangular part of the Hermitian matrix A is supplied.
    @param[in]
    n         [mublas_int]
              the order of each matrix A_i.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    A         device array of device pointers storing each matrix A_i of dimension (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular part of each A_i must contain
                the upper triangular part of a Hermitian matrix. The lower
                triangular part of each A_i will not be referenced.
              if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular part of each A_i must contain
                the lower triangular part of a Hermitian matrix. The upper
                triangular part of each A_i will not be referenced.
              As a Hermitian matrix, the imaginary part of the main diagonal
              of each A_i will not be referenced and is assumed to be == 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. must be >= max(1, n)
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChemvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex*       beta,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZhemvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hemv_strided_batched performs one of the matrix-vector operations

        y_i := alpha*A_i*x_i + beta*y_i

    where alpha and beta are scalars, x_i and y_i are n element vectors and A_i is an
    n by n Hermitian matrix, for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: the upper triangular part of the Hermitian matrix A is supplied.
              MUBLAS_FILL_MODE_LOWER: the lower triangular part of the Hermitian matrix A is supplied.
    @param[in]
    n         [mublas_int]
              the order of each matrix A_i.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    A         device array of device pointers storing each matrix A_i of dimension (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular part of each A_i must contain
                the upper triangular part of a Hermitian matrix. The lower
                triangular part of each A_i will not be referenced.
              if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular part of each A_i must contain
                the lower triangular part of a Hermitian matrix. The upper
                triangular part of each A_i will not be referenced.
              As a Hermitian matrix, the imaginary part of the main diagonal
              of each A_i will not be referenced and is assumed to be == 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. must be >= max(1, n)
    @param[in]
    stride_A    [mublas_stride]
                stride from the start of one (A_i) to the next (A_i+1)
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    stride_y  [mublas_stride]
              stride from the start of one vector (y_i) and the next one (y_i+1).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChemvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     const muComplex* beta,
                                                     muComplex*       y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZhemvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stride_y,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    her performs the matrix-vector operations

        A := A + alpha*x*x**H

    where alpha is a real scalar, x is a vector, and A is an
    n by n Hermitian matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of A is supplied in A.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of A is supplied in A.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[inout]
    A         device pointer storing the specified triangular portion of
              the Hermitian matrix A. Of size (lda * n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of the Hermitian matrix A is supplied. The lower
                triangluar portion will not be touched.
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of the Hermitian matrix A is supplied. The upper
                triangular portion will not be touched.
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A. Must be at least max(1, n).
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCher(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const float*     alpha,
                                      const muComplex* x,
                                      mublas_int       incx,
                                      muComplex*       A,
                                      mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasZher(mublasHandle_t         handle,
                                      mublasFillMode_t       uplo,
                                      mublas_int             n,
                                      const double*          alpha,
                                      const muDoubleComplex* x,
                                      mublas_int             incx,
                                      muDoubleComplex*       A,
                                      mublas_int             lda);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    her_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*x_i**H

    where alpha is a real scalar, x_i is a vector, and A_i is an
    n by n symmetric matrix, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in A.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in A.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[inout]
    A         device array of device pointers storing the specified triangular portion of
              each Hermitian matrix A_i of at least size ((n * (n + 1)) / 2). Array is of at least size batch_count.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied. The lower triangular portion
                of each A_i will not be touched.
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied. The upper triangular portion
                of each A_i will not be touched.
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. Must be at least max(1, n).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherBatched(mublasHandle_t         handle,
                                             mublasFillMode_t       uplo,
                                             mublas_int             n,
                                             const float*           alpha,
                                             const muComplex* const x[],
                                             mublas_int             incx,
                                             muComplex* const       A[],
                                             mublas_int             lda,
                                             mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZherBatched(mublasHandle_t               handle,
                                             mublasFillMode_t             uplo,
                                             mublas_int                   n,
                                             const double*                alpha,
                                             const muDoubleComplex* const x[],
                                             mublas_int                   incx,
                                             muDoubleComplex* const       A[],
                                             mublas_int                   lda,
                                             mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    her_strided_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*x_i**H

    where alpha is a real scalar, x_i is a vector, and A_i is an
    n by n Hermitian matrix, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in A.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in A.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer pointing to the first vector (x_1).
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
    @param[inout]
    A         device array of device pointers storing the specified triangular portion of
              each Hermitian matrix A_i. Points to the first matrix (A_1).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied. The lower triangular
                portion of each A_i will not be touched.
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied. The upper triangular
                portion of each A_i will not be touched.
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    stride_A    [mublas_stride]
                stride from the start of one (A_i) and the next (A_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const float*     alpha,
                                                    const muComplex* x,
                                                    mublas_int       incx,
                                                    mublas_stride    stride_x,
                                                    muComplex*       A,
                                                    mublas_int       lda,
                                                    mublas_stride    stride_A,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZherStridedBatched(mublasHandle_t         handle,
                                                    mublasFillMode_t       uplo,
                                                    mublas_int             n,
                                                    const double*          alpha,
                                                    const muDoubleComplex* x,
                                                    mublas_int             incx,
                                                    mublas_stride          stride_x,
                                                    muDoubleComplex*       A,
                                                    mublas_int             lda,
                                                    mublas_stride          stride_A,
                                                    mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    her2 performs the matrix-vector operations

        A := A + alpha*x*y**H + conj(alpha)*y*x**H

    where alpha is a complex scalar, x and y are vectors, and A is an
    n by n Hermitian matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of A is supplied.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of A is supplied.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    A         device pointer storing the specified triangular portion of
              the Hermitian matrix A. Of size (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of the Hermitian matrix A is supplied. The lower triangular
                portion of A will not be touched.
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of the Hermitian matrix A is supplied. The upper triangular
                portion of A will not be touched.
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A. Must be at least max(lda, 1).
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCher2(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* y,
                                       mublas_int       incy,
                                       muComplex*       A,
                                       mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasZher2(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* y,
                                       mublas_int             incy,
                                       muDoubleComplex*       A,
                                       mublas_int             lda);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    her2_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*y_i**H + conj(alpha)*y_i*x_i**H

    where alpha is a complex scalar, x_i and y_i are vectors, and A_i is an
    n by n Hermitian matrix for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[inout]
    A         device array of device pointers storing the specified triangular portion of
              each Hermitian matrix A_i of size (lda, n).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied. The lower triangular
                portion of each A_i will not be touched.
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied. The upper triangular
                portion of each A_i will not be touched.
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. Must be at least max(lda, 1).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCher2Batched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex* const y[],
                                              mublas_int             incy,
                                              muComplex* const       A[],
                                              mublas_int             lda,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZher2Batched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex* const y[],
                                              mublas_int                   incy,
                                              muDoubleComplex* const       A[],
                                              mublas_int                   lda,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    her2_strided_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*y_i**H + conj(alpha)*y_i*x_i**H

    where alpha is a complex scalar, x_i and y_i are vectors, and A_i is an
    n by n Hermitian matrix for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer pointing to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              specifies the stride between the beginning of one vector (x_i) and the next (x_i+1).
    @param[in]
    y         device pointer pointing to the first vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    stride_y  [mublas_stride]
              specifies the stride between the beginning of one vector (y_i) and the next (y_i+1).
    @param[inout]
    A         device pointer pointing to the first matrix (A_1). Stores the specified triangular portion of
              each Hermitian matrix A_i.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied. The lower triangular
                portion of each A_i will not be touched.
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied. The upper triangular
                portion of each A_i will not be touched.
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. Must be at least max(lda, 1).
    @param[in]
    stride_A  [mublas_stride]
              specifies the stride between the beginning of one matrix (A_i) and the next (A_i+1).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCher2StridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     const muComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     muComplex*       A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZher2StridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     const muDoubleComplex* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stride_y,
                                                     muDoubleComplex*       A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpmv performs the matrix-vector operation

        y := alpha*A*x + beta*y

    where alpha and beta are scalars, x and y are n element vectors and A is an
    n by n Hermitian matrix, supplied in packed form (see description below).

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: the upper triangular part of the Hermitian matrix A is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: the lower triangular part of the Hermitian matrix A is supplied in AP.
    @param[in]
    n         [mublas_int]
              the order of the matrix A, must be >= 0.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    AP        device pointer storing the packed version of the specified triangular portion of
              the Hermitian matrix A. Of at least size ((n * (n + 1)) / 2).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of the Hermitian matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (3, 2)
                        (2,-1) (4, 0) (5,-1)    -----> [(1,0), (2,1), (4,0), (3,2), (5,-1), (6,0)]
                        (3,-2) (5, 1) (6, 0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of the Hermitian matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (3, 2)
                        (2,-1) (4, 0) (5,-1)    -----> [(1,0), (2,-1), (3,-2), (4,0), (5,1), (6,0)]
                        (3,-2) (5, 1) (6, 0)
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChpmv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* AP,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* beta,
                                       muComplex*       y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasZhpmv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* AP,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpmv_batched performs the matrix-vector operation

        y_i := alpha*A_i*x_i + beta*y_i

    where alpha and beta are scalars, x_i and y_i are n element vectors and A_i is an
    n by n Hermitian matrix, supplied in packed form (see description below),
    for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: the upper triangular part of each Hermitian matrix A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: the lower triangular part of each Hermitian matrix A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the order of each matrix A_i.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    AP      device pointer of device pointers storing the packed version of the specified triangular
            portion of each Hermitian matrix A_i. Each A_i is of at least size ((n * (n + 1)) / 2).
            if uplo == MUBLAS_FILL_MODE_UPPER:
            The upper triangular portion of each Hermitian matrix A_i is supplied.
            The matrix is compacted so that each AP_i contains the triangular portion column-by-column
            so that:
            AP(0) = A(0,0)
            AP(1) = A(0,1)
            AP(2) = A(1,1), etc.
                Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                    (1, 0) (2, 1) (3, 2)
                    (2,-1) (4, 0) (5,-1)    -----> [(1,0), (2,1), (4,0), (3,2), (5,-1), (6,0)]
                    (3,-2) (5, 1) (6, 0)
        if uplo == MUBLAS_FILL_MODE_LOWER:
            The lower triangular portion of each Hermitian matrix A_i is supplied.
            The matrix is compacted so that each AP_i contains the triangular portion column-by-column
            so that:
            AP(0) = A(0,0)
            AP(1) = A(1,0)
            AP(2) = A(2,1), etc.
                Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                    (1, 0) (2, 1) (3, 2)
                    (2,-1) (4, 0) (5,-1)    -----> [(1,0), (2,-1), (3,-2), (4,0), (5,1), (6,0)]
                    (3,-2) (5, 1) (6, 0)
        Note that the imaginary part of the diagonal elements are not accessed and are assumed
        to be 0.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChpmvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const AP[],
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex*       beta,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZhpmvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const AP[],
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpmv_strided_batched performs the matrix-vector operation

        y_i := alpha*A_i*x_i + beta*y_i

    where alpha and beta are scalars, x_i and y_i are n element vectors and A_i is an
    n by n Hermitian matrix, supplied in packed form (see description below),
    for each batch in i = [1, batch_count].

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: the upper triangular part of each Hermitian matrix A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: the lower triangular part of each Hermitian matrix A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the order of each matrix A_i.
    @param[in]
    alpha     device pointer or host pointer to scalar alpha.
    @param[in]
    AP        device pointer pointing to the beginning of the first matrix (AP_1). Stores the packed
              version of the specified triangular portion of each Hermitian matrix AP_i of size ((n * (n + 1)) / 2).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that each AP_i contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (3, 2)
                        (2,-1) (4, 0) (5,-1)    -----> [(1,0), (2,1), (4,0), (3,2), (5,-1), (6,0)]
                        (3,-2) (5, 1) (6, 0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that each AP_i contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (3, 2)
                        (2,-1) (4, 0) (5,-1)    -----> [(1,0), (2,-1), (3,-2), (4,0), (5,1), (6,0)]
                        (3,-2) (5, 1) (6, 0)
        Note that the imaginary part of the diagonal elements are not accessed and are assumed
        to be 0.
    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (AP_i) and the next one (AP_i+1).
    @param[in]
    x         device array pointing to the beginning of the first vector (x_1).
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
    @param[in]
    beta      device pointer or host pointer to scalar beta.
    @param[inout]
    y         device array pointing to the beginning of the first vector (y_1).
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    stride_y  [mublas_stride]
              stride from the start of one vector (y_i) and the next one (y_i+1).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChpmvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* AP,
                                                     mublas_stride    stride_A,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     const muComplex* beta,
                                                     muComplex*       y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZhpmvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* AP,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stride_y,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpr performs the matrix-vector operations

        A := A + alpha*x*x**H

    where alpha is a real scalar, x is a vector, and A is an
    n by n Hermitian matrix, supplied in packed form.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of A is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of A is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[inout]
    AP        device pointer storing the packed version of the specified triangular portion of
              the Hermitian matrix A. Of at least size ((n * (n + 1)) / 2).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of the Hermitian matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,1), (3,0), (4,9), (5,3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of the Hermitian matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,-1), (4,-9), (3,0), (5,-3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChpr(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const float*     alpha,
                                      const muComplex* x,
                                      mublas_int       incx,
                                      muComplex*       AP);

MUBLAS_EXPORT mublasStatus mublasZhpr(mublasHandle_t         handle,
                                      mublasFillMode_t       uplo,
                                      mublas_int             n,
                                      const double*          alpha,
                                      const muDoubleComplex* x,
                                      mublas_int             incx,
                                      muDoubleComplex*       AP);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpr_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*x_i**H

    where alpha is a real scalar, x_i is a vector, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[inout]
    AP        device array of device pointers storing the packed version of the specified triangular portion of
              each Hermitian matrix A_i of at least size ((n * (n + 1)) / 2). Array is of at least size batch_count.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,1), (3,0), (4,9), (5,3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,-1), (4,-9), (3,0), (5,-3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChprBatched(mublasHandle_t         handle,
                                             mublasFillMode_t       uplo,
                                             mublas_int             n,
                                             const float*           alpha,
                                             const muComplex* const x[],
                                             mublas_int             incx,
                                             muComplex* const       AP[],
                                             mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZhprBatched(mublasHandle_t               handle,
                                             mublasFillMode_t             uplo,
                                             mublas_int                   n,
                                             const double*                alpha,
                                             const muDoubleComplex* const x[],
                                             mublas_int                   incx,
                                             muDoubleComplex* const       AP[],
                                             mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpr_strided_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*x_i**H

    where alpha is a real scalar, x_i is a vector, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer pointing to the first vector (x_1).
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
    @param[inout]
    AP        device array of device pointers storing the packed version of the specified triangular portion of
              each Hermitian matrix A_i. Points to the first matrix (A_1).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,1), (3,0), (4,9), (5,3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,-1), (4,-9), (3,0), (5,-3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    stride_A    [mublas_stride]
                stride from the start of one (A_i) and the next (A_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChprStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const float*     alpha,
                                                    const muComplex* x,
                                                    mublas_int       incx,
                                                    mublas_stride    stride_x,
                                                    muComplex*       AP,
                                                    mublas_stride    stride_A,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZhprStridedBatched(mublasHandle_t         handle,
                                                    mublasFillMode_t       uplo,
                                                    mublas_int             n,
                                                    const double*          alpha,
                                                    const muDoubleComplex* x,
                                                    mublas_int             incx,
                                                    mublas_stride          stride_x,
                                                    muDoubleComplex*       AP,
                                                    mublas_stride          stride_A,
                                                    mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpr2 performs the matrix-vector operations

        A := A + alpha*x*y**H + conj(alpha)*y*x**H

    where alpha is a complex scalar, x and y are vectors, and A is an
    n by n Hermitian matrix, supplied in packed form.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of A is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of A is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    AP        device pointer storing the packed version of the specified triangular portion of
              the Hermitian matrix A. Of at least size ((n * (n + 1)) / 2).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of the Hermitian matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,1), (3,0), (4,9), (5,3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of the Hermitian matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,-1), (4,-9), (3,0), (5,-3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChpr2(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* y,
                                       mublas_int       incy,
                                       muComplex*       AP);

MUBLAS_EXPORT mublasStatus mublasZhpr2(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* y,
                                       mublas_int             incy,
                                       muDoubleComplex*       AP);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpr2_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*y_i**H + conj(alpha)*y_i*x_i**H

    where alpha is a complex scalar, x_i and y_i are vectors, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[inout]
    AP        device array of device pointers storing the packed version of the specified triangular portion of
              each Hermitian matrix A_i of at least size ((n * (n + 1)) / 2). Array is of at least size batch_count.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,1), (3,0), (4,9), (5,3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,-1), (4,-9), (3,0), (5,-3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChpr2Batched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex* const y[],
                                              mublas_int             incy,
                                              muComplex* const       AP[],
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZhpr2Batched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex* const y[],
                                              mublas_int                   incy,
                                              muDoubleComplex* const       AP[],
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    hpr2_strided_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*y_i**H + conj(alpha)*y_i*x_i**H

    where alpha is a complex scalar, x_i and y_i are vectors, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer pointing to the first vector (x_1).
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
    @param[in]
    y         device pointer pointing to the first vector (y_1).
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    stride_y  [mublas_stride]
              stride from the start of one vector (y_i) and the next one (y_i+1).
    @param[inout]
    AP        device array of device pointers storing the packed version of the specified triangular portion of
              each Hermitian matrix A_i. Points to the first matrix (A_1).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,1), (3,0), (4,9), (5,3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each Hermitian matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 3)
                        (1, 0) (2, 1) (4,9)
                        (2,-1) (3, 0) (5,3)  -----> [(1,0), (2,-1), (4,-9), (3,0), (5,-3), (6,0)]
                        (4,-9) (5,-3) (6,0)
            Note that the imaginary part of the diagonal elements are not accessed and are assumed
            to be 0.
    @param[in]
    stride_A    [mublas_stride]
                stride from the start of one (A_i) and the next (A_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChpr2StridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     const muComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     muComplex*       AP,
                                                     mublas_stride    stride_A,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZhpr2StridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     const muDoubleComplex* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stride_y,
                                                     muDoubleComplex*       AP,
                                                     mublas_stride          stride_A,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    trmv performs one of the matrix-vector operations

         x = A*x or x = A**T*x,

    where x is an n element vector and A is an n by n unit, or non-unit, upper or lower triangular matrix.

    The vector x is overwritten.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of A. m >= 0.

    @param[in]
    A         device pointer storing matrix A,
              of dimension ( lda, m )

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
              lda = max( 1, m ).

    @param[in]
    x         device pointer storing vector x.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const float*      A,
                                       mublas_int        lda,
                                       float*            x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasDtrmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const double*     A,
                                       mublas_int        lda,
                                       double*           x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasCtrmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       muComplex*        x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasZtrmv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublasDiagType_t       diag,
                                       mublas_int             m,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       muDoubleComplex*       x,
                                       mublas_int             incx);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    trmv_batched performs one of the matrix-vector operations

         x_i = A_i*x_i or x_i = A**T*x_i, 0 \le i < batch_count

    where x_i is an n element vector and A_i is an n by n (unit, or non-unit, upper or lower triangular matrix)

    The vectors x_i are overwritten.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of matrices A_i. m >= 0.

    @param[in]
    A         device pointer storing pointer of matrices A_i,
              of dimension ( lda, m )

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A_i.
              lda >= max( 1, m ).

    @param[in]
    x         device pointer storing vectors x_i.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of vectors x_i.

    @param[in]
    batch_count [mublas_int]
              The number of batched matrices/vectors.


    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublasDiagType_t    diag,
                                              mublas_int          m,
                                              const float* const* A,
                                              mublas_int          lda,
                                              float* const*       x,
                                              mublas_int          incx,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrmvBatched(mublasHandle_t       handle,
                                              mublasFillMode_t     uplo,
                                              mublasOperation_t    transA,
                                              mublasDiagType_t     diag,
                                              mublas_int           m,
                                              const double* const* A,
                                              mublas_int           lda,
                                              double* const*       x,
                                              mublas_int           incx,
                                              mublas_int           batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrmvBatched(mublasHandle_t          handle,
                                              mublasFillMode_t        uplo,
                                              mublasOperation_t       transA,
                                              mublasDiagType_t        diag,
                                              mublas_int              m,
                                              const muComplex* const* A,
                                              mublas_int              lda,
                                              muComplex* const*       x,
                                              mublas_int              incx,
                                              mublas_int              batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrmvBatched(mublasHandle_t                handle,
                                              mublasFillMode_t              uplo,
                                              mublasOperation_t             transA,
                                              mublasDiagType_t              diag,
                                              mublas_int                    m,
                                              const muDoubleComplex* const* A,
                                              mublas_int                    lda,
                                              muDoubleComplex* const*       x,
                                              mublas_int                    incx,
                                              mublas_int                    batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    trmv_strided_batched performs one of the matrix-vector operations

         x_i = A_i*x_i or x_i = A**T*x_i, 0 \le i < batch_count

    where x_i is an n element vector and A_i is an n by n (unit, or non-unit, upper or lower triangular matrix)
    with strides specifying how to retrieve $x_i$ (resp. $A_i$) from $x_{i-1}$ (resp. $A_i$).

    The vectors x_i are overwritten.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of matrices A_i. m >= 0.

    @param[in]
    A         device pointer of the matrix A_0,
              of dimension ( lda, m )

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A_i.
              lda >= max( 1, m ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one A_i matrix to the next A_{i + 1}

    @param[in]
    x         device pointer storing the vector x_0.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of one vector x.

    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one x_i vector to the next x_{i + 1}

    @param[in]
    batch_count [mublas_int]
              The number of batched matrices/vectors.


    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     float*            x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     double*           x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     muComplex*        x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrmv_strided_batched(mublasHandle_t         handle,
                                                       mublasFillMode_t       uplo,
                                                       mublasOperation_t      transA,
                                                       mublasDiagType_t       diag,
                                                       mublas_int             m,
                                                       const muDoubleComplex* A,
                                                       mublas_int             lda,
                                                       mublas_stride          stride_A,
                                                       muDoubleComplex*       x,
                                                       mublas_int             incx,
                                                       mublas_stride          stride_x,
                                                       mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tpmv performs one of the matrix-vector operations

         x = A*x or x = A**T*x,

    where x is an n element vector and A is an n by n unit, or non-unit, upper or lower triangular matrix, supplied in the pack form.

    The vector x is overwritten.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of A. m >= 0.

    @param[in]
    A       device pointer storing matrix A,
            of dimension at leat ( m * ( m + 1 ) / 2 ).
          Before entry with uplo = MUBLAS_FILL_MODE_UPPER, the array A
          must contain the upper triangular matrix packed sequentially,
          column by column, so that A[0] contains a_{0,0}, A[1] and A[2] contain
          a_{0,1} and a_{1, 1} respectively, and so on.
          Before entry with uplo = MUBLAS_FILL_MODE_LOWER, the array A
          must contain the lower triangular matrix packed sequentially,
          column by column, so that A[0] contains a_{0,0}, A[1] and A[2] contain
          a_{1,0} and a_{2,0} respectively, and so on.
          Note that when DIAG = MUBLAS_DIAG_UNIT, the diagonal elements of A are
          not referenced, but are assumed to be unity.

    @param[in]
    x       device pointer storing vector x.

    @param[in]
    incx    [mublas_int]
            specifies the increment for the elements of x. incx must not be zero.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStpmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const float*      A,
                                       float*            x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasDtpmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const double*     A,
                                       double*           x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasCtpmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const muComplex*  A,
                                       muComplex*        x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasZtpmv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublasDiagType_t       diag,
                                       mublas_int             m,
                                       const muDoubleComplex* A,
                                       muDoubleComplex*       x,
                                       mublas_int             incx);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tpmv_batched performs one of the matrix-vector operations

         x_i = A_i*x_i or x_i = A**T*x_i, 0 \le i < batch_count

    where x_i is an n element vector and A_i is an n by n (unit, or non-unit, upper or lower triangular matrix)

    The vectors x_i are overwritten.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of matrices A_i. m >= 0.

    @param[in]
    A         device pointer storing pointer of matrices A_i,
              of dimension ( lda, m )

    @param[in]
    x         device pointer storing vectors x_i.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of vectors x_i.

    @param[in]
    batch_count [mublas_int]
              The number of batched matrices/vectors.


    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStpmvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublasDiagType_t    diag,
                                              mublas_int          m,
                                              const float* const* A,
                                              float* const*       x,
                                              mublas_int          incx,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasDtpmvBatched(mublasHandle_t       handle,
                                              mublasFillMode_t     uplo,
                                              mublasOperation_t    transA,
                                              mublasDiagType_t     diag,
                                              mublas_int           m,
                                              const double* const* A,
                                              double* const*       x,
                                              mublas_int           incx,
                                              mublas_int           batch_count);

MUBLAS_EXPORT mublasStatus mublasCtpmvBatched(mublasHandle_t          handle,
                                              mublasFillMode_t        uplo,
                                              mublasOperation_t       transA,
                                              mublasDiagType_t        diag,
                                              mublas_int              m,
                                              const muComplex* const* A,
                                              muComplex* const*       x,
                                              mublas_int              incx,
                                              mublas_int              batch_count);

MUBLAS_EXPORT mublasStatus mublasZtpmvBatched(mublasHandle_t                handle,
                                              mublasFillMode_t              uplo,
                                              mublasOperation_t             transA,
                                              mublasDiagType_t              diag,
                                              mublas_int                    m,
                                              const muDoubleComplex* const* A,
                                              muDoubleComplex* const*       x,
                                              mublas_int                    incx,
                                              mublas_int                    batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tpmv_strided_batched performs one of the matrix-vector operations

         x_i = A_i*x_i or x_i = A**T*x_i, 0 \le i < batch_count

    where x_i is an n element vector and A_i is an n by n (unit, or non-unit, upper or lower triangular matrix)
    with strides specifying how to retrieve $x_i$ (resp. $A_i$) from $x_{i-1}$ (resp. $A_i$).

    The vectors x_i are overwritten.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of matrices A_i. m >= 0.

    @param[in]
    A         device pointer of the matrix A_0,
              of dimension ( lda, m )

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one A_i matrix to the next A_{i + 1}

    @param[in]
    x         device pointer storing the vector x_0.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of one vector x.

    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one x_i vector to the next x_{i + 1}

    @param[in]
    batch_count [mublas_int]
              The number of batched matrices/vectors.


    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStpmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const float*      A,
                                                     mublas_stride     stride_A,
                                                     float*            x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtpmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const double*     A,
                                                     mublas_stride     stride_A,
                                                     double*           x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtpmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const muComplex*  A,
                                                     mublas_stride     stride_A,
                                                     muComplex*        x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtpmvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublasDiagType_t       diag,
                                                     mublas_int             m,
                                                     const muDoubleComplex* A,
                                                     mublas_stride          stride_A,
                                                     muDoubleComplex*       x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tbmv performs one of the matrix-vector operations

        x := A*x      or
        x := A**T*x   or
        x := A**H*x,

    x is a vectors and A is a banded m by m matrix (see description below).

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: A is an upper banded triangular matrix.
              MUBLAS_FILL_MODE_LOWER: A is a  lower banded triangular matrix.
    @param[in]
    trans     [mublasOperation_t]
              indicates whether matrix A is tranposed (conjugated) or not.
    @param[in]
    diag      [mublasDiagType_t]
              MUBLAS_DIAG_UNIT: The main diagonal of A is assumed to consist of only
                                     1's and is not referenced.
              MUBLAS_DIAG_NON_UNIT: No assumptions are made of A's main diagonal.
    @param[in]
    m         [mublas_int]
              the number of rows and columns of the matrix represented by A.
    @param[in]
    k         [mublas_int]
              if uplo == MUBLAS_FILL_MODE_UPPER, k specifies the number of super-diagonals
              of the matrix A.
              if uplo == MUBLAS_FILL_MODE_LOWER, k specifies the number of sub-diagonals
              of the matrix A.
              k must satisfy k > 0 && k < lda.
    @param[in]
    A         device pointer storing banded triangular matrix A.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The matrix represented is an upper banded triangular matrix
                with the main diagonal and k super-diagonals, everything
                else can be assumed to be 0.
                The matrix is compacted so that the main diagonal resides on the k'th
                row, the first super diagonal resides on the RHS of the k-1'th row, etc,
                with the k'th diagonal on the RHS of the 0'th row.
                   Ex: (MUBLAS_FILL_MODE_UPPER; m = 5; k = 2)
                      1 6 9 0 0              0 0 9 8 7
                      0 2 7 8 0              0 6 7 8 9
                      0 0 3 8 7     ---->    1 2 3 4 5
                      0 0 0 4 9              0 0 0 0 0
                      0 0 0 0 5              0 0 0 0 0
              if uplo == MUBLAS_FILL_MODE_LOWER:
                The matrix represnted is a lower banded triangular matrix
                with the main diagonal and k sub-diagonals, everything else can be
                assumed to be 0.
                The matrix is compacted so that the main diagonal resides on the 0'th row,
                working up to the k'th diagonal residing on the LHS of the k'th row.
                   Ex: (MUBLAS_FILL_MODE_LOWER; m = 5; k = 2)
                      1 0 0 0 0              1 2 3 4 5
                      6 2 0 0 0              6 7 8 9 0
                      9 7 3 0 0     ---->    9 8 7 0 0
                      0 8 8 4 0              0 0 0 0 0
                      0 0 7 9 5              0 0 0 0 0
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A. lda must satisfy lda > k.
    @param[inout]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStbmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t trans,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        k,
                                       const float*      A,
                                       mublas_int        lda,
                                       float*            x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasDtbmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t trans,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        k,
                                       const double*     A,
                                       mublas_int        lda,
                                       double*           x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasCtbmv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t trans,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        k,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       muComplex*        x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasZtbmv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      trans,
                                       mublasDiagType_t       diag,
                                       mublas_int             m,
                                       mublas_int             k,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       muDoubleComplex*       x,
                                       mublas_int             incx);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tbmv_batched performs one of the matrix-vector operations

        x_i := A_i*x_i      or
        x_i := A_i**T*x_i   or
        x_i := A_i**H*x_i,

    where (A_i, x_i) is the i-th instance of the batch.
    x_i is a vector and A_i is an m by m matrix, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: each A_i is an upper banded triangular matrix.
              MUBLAS_FILL_MODE_LOWER: each A_i is a  lower banded triangular matrix.
    @param[in]
    trans     [mublasOperation_t]
              indicates whether each matrix A_i is tranposed (conjugated) or not.
    @param[in]
    diag      [mublasDiagType_t]
              MUBLAS_DIAG_UNIT: The main diagonal of each A_i is assumed to consist of only
                                     1's and is not referenced.
              MUBLAS_DIAG_NON_UNIT: No assumptions are made of each A_i's main diagonal.
    @param[in]
    m         [mublas_int]
              the number of rows and columns of the matrix represented by each A_i.
    @param[in]
    k         [mublas_int]
              if uplo == MUBLAS_FILL_MODE_UPPER, k specifies the number of super-diagonals
              of each matrix A_i.
              if uplo == MUBLAS_FILL_MODE_LOWER, k specifies the number of sub-diagonals
              of each matrix A_i.
              k must satisfy k > 0 && k < lda.
    @param[in]
    A         device array of device pointers storing each banded triangular matrix A_i.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The matrix represented is an upper banded triangular matrix
                with the main diagonal and k super-diagonals, everything
                else can be assumed to be 0.
                The matrix is compacted so that the main diagonal resides on the k'th
                row, the first super diagonal resides on the RHS of the k-1'th row, etc,
                with the k'th diagonal on the RHS of the 0'th row.
                   Ex: (MUBLAS_FILL_MODE_UPPER; m = 5; k = 2)
                      1 6 9 0 0              0 0 9 8 7
                      0 2 7 8 0              0 6 7 8 9
                      0 0 3 8 7     ---->    1 2 3 4 5
                      0 0 0 4 9              0 0 0 0 0
                      0 0 0 0 5              0 0 0 0 0
              if uplo == MUBLAS_FILL_MODE_LOWER:
                The matrix represnted is a lower banded triangular matrix
                with the main diagonal and k sub-diagonals, everything else can be
                assumed to be 0.
                The matrix is compacted so that the main diagonal resides on the 0'th row,
                working up to the k'th diagonal residing on the LHS of the k'th row.
                   Ex: (MUBLAS_FILL_MODE_LOWER; m = 5; k = 2)
                      1 0 0 0 0              1 2 3 4 5
                      6 2 0 0 0              6 7 8 9 0
                      9 7 3 0 0     ---->    9 8 7 0 0
                      0 8 8 4 0              0 0 0 0 0
                      0 0 7 9 5              0 0 0 0 0
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. lda must satisfy lda > k.
    @param[inout]
    x         device array of device pointer storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStbmvBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublasOperation_t  trans,
                                              mublasDiagType_t   diag,
                                              mublas_int         m,
                                              mublas_int         k,
                                              const float* const A[],
                                              mublas_int         lda,
                                              float* const       x[],
                                              mublas_int         incx,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtbmvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   trans,
                                              mublasDiagType_t    diag,
                                              mublas_int          m,
                                              mublas_int          k,
                                              const double* const A[],
                                              mublas_int          lda,
                                              double* const       x[],
                                              mublas_int          incx,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtbmvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      trans,
                                              mublasDiagType_t       diag,
                                              mublas_int             m,
                                              mublas_int             k,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              muComplex* const       x[],
                                              mublas_int             incx,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtbmvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            trans,
                                              mublasDiagType_t             diag,
                                              mublas_int                   m,
                                              mublas_int                   k,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              muDoubleComplex* const       x[],
                                              mublas_int                   incx,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tbmv_strided_batched performs one of the matrix-vector operations

        x_i := A_i*x_i      or
        x_i := A_i**T*x_i   or
        x_i := A_i**H*x_i,

    where (A_i, x_i) is the i-th instance of the batch.
    x_i is a vector and A_i is an m by m matrix, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              MUBLAS_FILL_MODE_UPPER: each A_i is an upper banded triangular matrix.
              MUBLAS_FILL_MODE_LOWER: each A_i is a  lower banded triangular matrix.
    @param[in]
    trans     [mublasOperation_t]
              indicates whether each matrix A_i is tranposed (conjugated) or not.
    @param[in]
    diag      [mublasDiagType_t]
              MUBLAS_DIAG_UNIT: The main diagonal of each A_i is assumed to consist of only
                                     1's and is not referenced.
              MUBLAS_DIAG_NON_UNIT: No assumptions are made of each A_i's main diagonal.
    @param[in]
    m         [mublas_int]
              the number of rows and columns of the matrix represented by each A_i.
    @param[in]
    k         [mublas_int]
              if uplo == MUBLAS_FILL_MODE_UPPER, k specifies the number of super-diagonals
              of each matrix A_i.
              if uplo == MUBLAS_FILL_MODE_LOWER, k specifies the number of sub-diagonals
              of each matrix A_i.
              k must satisfy k > 0 && k < lda.
    @param[in]
    A         device array to the first matrix A_i of the batch. Stores each banded triangular matrix A_i.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The matrix represented is an upper banded triangular matrix
                with the main diagonal and k super-diagonals, everything
                else can be assumed to be 0.
                The matrix is compacted so that the main diagonal resides on the k'th
                row, the first super diagonal resides on the RHS of the k-1'th row, etc,
                with the k'th diagonal on the RHS of the 0'th row.
                   Ex: (MUBLAS_FILL_MODE_UPPER; m = 5; k = 2)
                      1 6 9 0 0              0 0 9 8 7
                      0 2 7 8 0              0 6 7 8 9
                      0 0 3 8 7     ---->    1 2 3 4 5
                      0 0 0 4 9              0 0 0 0 0
                      0 0 0 0 5              0 0 0 0 0
              if uplo == MUBLAS_FILL_MODE_LOWER:
                The matrix represnted is a lower banded triangular matrix
                with the main diagonal and k sub-diagonals, everything else can be
                assumed to be 0.
                The matrix is compacted so that the main diagonal resides on the 0'th row,
                working up to the k'th diagonal residing on the LHS of the k'th row.
                   Ex: (MUBLAS_FILL_MODE_LOWER; m = 5; k = 2)
                      1 0 0 0 0              1 2 3 4 5
                      6 2 0 0 0              6 7 8 9 0
                      9 7 3 0 0     ---->    9 8 7 0 0
                      0 8 8 4 0              0 0 0 0 0
                      0 0 7 9 5              0 0 0 0 0
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i. lda must satisfy lda > k.
    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one A_i matrix to the next A_(i + 1).
    @param[inout]
    x         device array to the first vector x_i of the batch.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one x_i matrix to the next x_(i + 1).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStbmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t trans,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        k,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     float*            x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtbmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t trans,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        k,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     double*           x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtbmvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t trans,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        k,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     muComplex*        x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtbmvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      trans,
                                                     mublasDiagType_t       diag,
                                                     mublas_int             m,
                                                     mublas_int             k,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     muDoubleComplex*       x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tbsv solves

         A*x = b or A**T*x = b or A**H*x = b,

    where x and b are vectors and A is a banded triangular matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]
               MUBLAS_OP_N: Solves A*x = b
               MUBLAS_OP_T: Solves A**T*x = b
               MUBLAS_OP_C: Solves A**H*x = b

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular (i.e. the diagonal elements
                                       of A are not used in computations).
            MUBLAS_DIAG_NON_UNIT: A is not assumed to be unit triangular.

    @param[in]
    n         [mublas_int]
              n specifies the number of rows of b. n >= 0.
    @param[in]
    k         [mublas_int]
              if(uplo == MUBLAS_FILL_MODE_UPPER)
                k specifies the number of super-diagonals of A.
              if(uplo == MUBLAS_FILL_MODE_LOWER)
                k specifies the number of sub-diagonals of A.
              k >= 0.

    @param[in]
    A         device pointer storing the matrix A in banded format.

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
              lda >= (k + 1).

    @param[inout]
    x         device pointer storing input vector b. Overwritten by the output vector x.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStbsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const float*      A,
                                       mublas_int        lda,
                                       float*            x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasDtbsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const double*     A,
                                       mublas_int        lda,
                                       double*           x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasCtbsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       muComplex*        x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasZtbsv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublasDiagType_t       diag,
                                       mublas_int             n,
                                       mublas_int             k,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       muDoubleComplex*       x,
                                       mublas_int             incx);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tbsv_batched solves

         A_i*x_i = b_i or A_i**T*x_i = b_i or A_i**H*x_i = b_i,

    where x_i and b_i are vectors and A_i is a banded triangular matrix,
    for i = [1, batch_count].

    The input vectors b_i are overwritten by the output vectors x_i.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]
               MUBLAS_OP_N: Solves A_i*x_i = b_i
               MUBLAS_OP_T: Solves A_i**T*x_i = b_i
               MUBLAS_OP_C: Solves A_i**H*x_i = b_i

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular (i.e. the diagonal elements
                                       of each A_i are not used in computations).
            MUBLAS_DIAG_NON_UNIT: each A_i is not assumed to be unit triangular.

    @param[in]
    n         [mublas_int]
              n specifies the number of rows of each b_i. n >= 0.
    @param[in]
    k         [mublas_int]
              if(uplo == MUBLAS_FILL_MODE_UPPER)
                k specifies the number of super-diagonals of each A_i.
              if(uplo == MUBLAS_FILL_MODE_LOWER)
                k specifies the number of sub-diagonals of each A_i.
              k >= 0.

    @param[in]
    A         device vector of device pointers storing each matrix A_i in banded format.

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
              lda >= (k + 1).

    @param[inout]
    x         device vector of device pointers storing each input vector b_i. Overwritten by each output
              vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStbsvBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublasOperation_t  transA,
                                              mublasDiagType_t   diag,
                                              mublas_int         n,
                                              mublas_int         k,
                                              const float* const A[],
                                              mublas_int         lda,
                                              float* const       x[],
                                              mublas_int         incx,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtbsvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublasDiagType_t    diag,
                                              mublas_int          n,
                                              mublas_int          k,
                                              const double* const A[],
                                              mublas_int          lda,
                                              double* const       x[],
                                              mublas_int          incx,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtbsvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      transA,
                                              mublasDiagType_t       diag,
                                              mublas_int             n,
                                              mublas_int             k,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              muComplex* const       x[],
                                              mublas_int             incx,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtbsvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            transA,
                                              mublasDiagType_t             diag,
                                              mublas_int                   n,
                                              mublas_int                   k,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              muDoubleComplex* const       x[],
                                              mublas_int                   incx,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tbsv_strided_batched solves

         A_i*x_i = b_i or A_i**T*x_i = b_i or A_i**H*x_i = b_i,

    where x_i and b_i are vectors and A_i is a banded triangular matrix,
    for i = [1, batch_count].

    The input vectors b_i are overwritten by the output vectors x_i.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]
               MUBLAS_OP_N: Solves A_i*x_i = b_i
               MUBLAS_OP_T: Solves A_i**T*x_i = b_i
               MUBLAS_OP_C: Solves A_i**H*x_i = b_i

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular (i.e. the diagonal elements
                                       of each A_i are not used in computations).
            MUBLAS_DIAG_NON_UNIT: each A_i is not assumed to be unit triangular.

    @param[in]
    n         [mublas_int]
              n specifies the number of rows of each b_i. n >= 0.
    @param[in]
    k         [mublas_int]
              if(uplo == MUBLAS_FILL_MODE_UPPER)
                k specifies the number of super-diagonals of each A_i.
              if(uplo == MUBLAS_FILL_MODE_LOWER)
                k specifies the number of sub-diagonals of each A_i.
              k >= 0.

    @param[in]
    A         device pointer pointing to the first banded matrix A_1.

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
              lda >= (k + 1).
    @param[in]
    stride_A  [mublas_stride]
              specifies the distance between the start of one matrix (A_i) and the next (A_i+1).

    @param[inout]
    x         device pointer pointing to the first input vector b_1. Overwritten by output vectors x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              specifies the distance between the start of one vector (x_i) and the next (x_i+1).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStbsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     float*            x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtbsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     double*           x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtbsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     muComplex*        x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtbsvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublasDiagType_t       diag,
                                                     mublas_int             n,
                                                     mublas_int             k,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     muDoubleComplex*       x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    trsv solves

         A*x = b or A**T*x = b,

    where x and b are vectors and A is a triangular matrix.

    The vector x is overwritten on b.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of b. m >= 0.

    @param[in]
    A         device pointer storing matrix A,
              of dimension ( lda, m )

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
              lda = max( 1, m ).

    @param[in]
    x         device pointer storing vector x.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const float*      A,
                                       mublas_int        lda,
                                       float*            x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasDtrsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const double*     A,
                                       mublas_int        lda,
                                       double*           x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasCtrsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       muComplex*        x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasZtrsv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublasDiagType_t       diag,
                                       mublas_int             m,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       muDoubleComplex*       x,
                                       mublas_int             incx);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    trsv_batched solves

         A_i*x_i = b_i or A_i**T*x_i = b_i,

    where (A_i, x_i, b_i) is the i-th instance of the batch.
    x_i and b_i are vectors and A_i is an
    m by m triangular matrix.

    The vector x is overwritten on b.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of b. m >= 0.

    @param[in]
    A         device array of device pointers storing each matrix A_i.

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
              lda = max(1, m)

    @param[in]
    x         device array of device pointers storing each vector x_i.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrsvBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublasOperation_t  transA,
                                              mublasDiagType_t   diag,
                                              mublas_int         m,
                                              const float* const A[],
                                              mublas_int         lda,
                                              float* const       x[],
                                              mublas_int         incx,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrsvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublasDiagType_t    diag,
                                              mublas_int          m,
                                              const double* const A[],
                                              mublas_int          lda,
                                              double* const       x[],
                                              mublas_int          incx,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrsvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      transA,
                                              mublasDiagType_t       diag,
                                              mublas_int             m,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              muComplex* const       x[],
                                              mublas_int             incx,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrsvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            transA,
                                              mublasDiagType_t             diag,
                                              mublas_int                   m,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              muDoubleComplex* const       x[],
                                              mublas_int                   incx,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    trsv_strided_batched solves

         A_i*x_i = b_i or A_i**T*x_i = b_i,

    where (A_i, x_i, b_i) is the i-th instance of the batch.
    x_i and b_i are vectors and A_i is an m by m triangular matrix, for i = 1, ..., batch_count.

    The vector x is overwritten on b.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA     [mublasOperation_t]

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m         [mublas_int]
              m specifies the number of rows of each b_i. m >= 0.

    @param[in]
    A         device pointer to the first matrix (A_1) in the batch, of dimension ( lda, m )

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one A_i matrix to the next A_(i + 1)

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
              lda = max( 1, m ).

    @param[in, out]
    x         device pointer to the first vector (x_1) in the batch.

    @param[in]
    stride_x [mublas_stride]
             stride from the start of one x_i vector to the next x_(i + 1)

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     float*            x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     double*           x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     muComplex*        x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrsvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublasDiagType_t       diag,
                                                     mublas_int             m,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     muDoubleComplex*       x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tpsv solves

         A*x = b or A**T*x = b, or A**H*x = b,

    where x and b are vectors and A is a triangular matrix stored in the packed format.

    The input vector b is overwritten by the output vector x.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_N: Solves A*x = b
            MUBLAS_OP_T: Solves A**T*x = b
            MUBLAS_OP_C: Solves A**H*x = b

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular (i.e. the diagonal elements
                                       of A are not used in computations).
            MUBLAS_DIAG_NON_UNIT: A is not assumed to be unit triangular.

    @param[in]
    n         [mublas_int]
              n specifies the number of rows of b. n >= 0.

    @param[in]
    AP        device pointer storing the packed version of matrix A,
              of dimension >= (n * (n + 1) / 2)

    @param[inout]
    x         device pointer storing vector b on input, overwritten by x on output.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStpsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        n,
                                       const float*      AP,
                                       float*            x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasDtpsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        n,
                                       const double*     AP,
                                       double*           x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasCtpsv(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        n,
                                       const muComplex*  AP,
                                       muComplex*        x,
                                       mublas_int        incx);

MUBLAS_EXPORT mublasStatus mublasZtpsv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublasDiagType_t       diag,
                                       mublas_int             n,
                                       const muDoubleComplex* AP,
                                       muDoubleComplex*       x,
                                       mublas_int             incx);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tpsv_batched solves

         A_i*x_i = b_i or A_i**T*x_i = b_i, or A_i**H*x_i = b_i,

    where x_i and b_i are vectors and A_i is a triangular matrix stored in the packed format,
    for i in [1, batch_count].

    The input vectors b_i are overwritten by the output vectors x_i.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  each A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  each A_i is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_N: Solves A*x = b
            MUBLAS_OP_T: Solves A**T*x = b
            MUBLAS_OP_C: Solves A**H*x = b

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular (i.e. the diagonal elements
                                       of each A_i are not used in computations).
            MUBLAS_DIAG_NON_UNIT: each A_i is not assumed to be unit triangular.

    @param[in]
    n         [mublas_int]
              n specifies the number of rows of each b_i. n >= 0.

    @param[in]
    AP        device array of device pointers storing the packed versions of each matrix A_i,
              of dimension >= (n * (n + 1) / 2)

    @param[inout]
    x         device array of device pointers storing each input vector b_i, overwritten by x_i on output.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    batch_count [mublas_int]
                specifies the number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStpsvBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublasOperation_t  transA,
                                              mublasDiagType_t   diag,
                                              mublas_int         n,
                                              const float* const AP[],
                                              float* const       x[],
                                              mublas_int         incx,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtpsvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublasDiagType_t    diag,
                                              mublas_int          n,
                                              const double* const AP[],
                                              double* const       x[],
                                              mublas_int          incx,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtpsvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      transA,
                                              mublasDiagType_t       diag,
                                              mublas_int             n,
                                              const muComplex* const AP[],
                                              muComplex* const       x[],
                                              mublas_int             incx,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtpsvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            transA,
                                              mublasDiagType_t             diag,
                                              mublas_int                   n,
                                              const muDoubleComplex* const AP[],
                                              muDoubleComplex* const       x[],
                                              mublas_int                   incx,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    tpsv_strided_batched solves

         A_i*x_i = b_i or A_i**T*x_i = b_i, or A_i**H*x_i = b_i,

    where x_i and b_i are vectors and A_i is a triangular matrix stored in the packed format,
    for i in [1, batch_count].

    The input vectors b_i are overwritten by the output vectors x_i.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  each A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  each A_i is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_N: Solves A*x = b
            MUBLAS_OP_T: Solves A**T*x = b
            MUBLAS_OP_C: Solves A**H*x = b

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular (i.e. the diagonal elements
                                       of each A_i are not used in computations).
            MUBLAS_DIAG_NON_UNIT: each A_i is not assumed to be unit triangular.

    @param[in]
    n         [mublas_int]
              n specifies the number of rows of each b_i. n >= 0.

    @param[in]
    AP        device pointer pointing to the first packed matrix A_1,
              of dimension >= (n * (n + 1) / 2)

    @param[in]
    stride_A  [mublas_stride]
              stride from the beginning of one packed matrix (AP_i) and the next (AP_i+1).

    @param[inout]
    x         device pointer pointing to the first input vector b_1. Overwritten by each x_i on output.

    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the beginning of one vector (x_i) and the next (x_i+1).
    @param[in]
    batch_count [mublas_int]
                specifies the number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStpsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        n,
                                                     const float*      AP,
                                                     mublas_stride     stride_A,
                                                     float*            x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtpsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        n,
                                                     const double*     AP,
                                                     mublas_stride     stride_A,
                                                     double*           x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtpsvStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        n,
                                                     const muComplex*  AP,
                                                     mublas_stride     stride_A,
                                                     muComplex*        x,
                                                     mublas_int        incx,
                                                     mublas_stride     stride_x,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtpsvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublasDiagType_t       diag,
                                                     mublas_int             n,
                                                     const muDoubleComplex* AP,
                                                     mublas_stride          stride_A,
                                                     muDoubleComplex*       x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    symv performs the matrix-vector operation:

        y := alpha*A*x + beta*y,

    where alpha and beta are scalars, x and y are n element vectors and
    A should contain an upper or lower triangular n by n symmetric matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      mublasFillMode_t
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
    @param[in]
    alpha
              specifies the scalar alpha
    @param[in]
    A         pointer storing matrix A on the GPU
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A
    @param[in]
    x         pointer storing vector x on the GPU
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x
    @param[in]
    beta      specifies the scalar beta
    @param[out]
    y         pointer storing vector y on the GPU
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsymv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const float*     alpha,
                                       const float*     A,
                                       mublas_int       lda,
                                       const float*     x,
                                       mublas_int       incx,
                                       const float*     beta,
                                       float*           y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasDsymv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const double*    alpha,
                                       const double*    A,
                                       mublas_int       lda,
                                       const double*    x,
                                       mublas_int       incx,
                                       const double*    beta,
                                       double*          y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasCsymv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* A,
                                       mublas_int       lda,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* beta,
                                       muComplex*       y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasZsymv(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       y,
                                       mublas_int             incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    symv_batched performs the matrix-vector operation:

        y_i := alpha*A_i*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    n by n symmetric matrix, for i = 1, ..., batch_count.
    A a should contain an upper or lower triangular symmetric matrix
    and the opposing triangular part of A is not referenced

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              number of rows and columns of each matrix A_i
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha
    @param[in]
    A         device array of device pointers storing each matrix A_i
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each matrix A_i
    @param[in]
    x         device array of device pointers storing each vector x_i
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i
    @param[in]
    beta      device pointer or host pointer to scalar beta
    @param[out]
    y         device array of device pointers storing each vector y_i
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsymvBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float* const x[],
                                              mublas_int         incx,
                                              const float*       beta,
                                              float* const       y[],
                                              mublas_int         incy,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsymvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double* const x[],
                                              mublas_int          incx,
                                              const double*       beta,
                                              double* const       y[],
                                              mublas_int          incy,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsymvBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex*       beta,
                                              muComplex* const       y[],
                                              mublas_int             incy,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsymvBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       y[],
                                              mublas_int                   incy,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    symv_strided_batched performs the matrix-vector operation:

        y_i := alpha*A_i*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    n by n symmetric matrix, for i = 1, ..., batch_count.
    A a should contain an upper or lower triangular symmetric matrix
    and the opposing triangular part of A is not referenced

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              number of rows and columns of each matrix A_i
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha
    @param[in]
    A         Device pointer to the first matrix A_1 on the GPU
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each matrix A_i
    @param[in]
    strideA     [mublas_stride]
                stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    x         Device pointer to the first vector x_1 on the GPU
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i
    @param[in]
    stridex     [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1).
                There are no restrictions placed on stride_x, however the user should
                take care to ensure that stridex is of appropriate size.
                This typically means stridex >= n * incx. stridex should be non zero.
    @param[in]
    beta      device pointer or host pointer to scalar beta
    @param[out]
    y         Device pointer to the first vector y_1 on the GPU
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i
    @param[in]
    stridey     [mublas_stride]
                stride from the start of one vector (y_i) and the next one (y_i+1).
                There are no restrictions placed on stride_y, however the user should
                take care to ensure that stridey is of appropriate size.
                This typically means stridey >= n * incy. stridey should be non zero.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsymvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const float*     alpha,
                                                     const float*     A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     const float*     x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const float*     beta,
                                                     float*           y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDsymvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const double*    alpha,
                                                     const double*    A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     const double*    x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const double*    beta,
                                                     double*          y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCsymvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const muComplex* beta,
                                                     muComplex*       y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZsymvStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          strideA,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spmv performs the matrix-vector operation:

        y := alpha*A*x + beta*y,

    where alpha and beta are scalars, x and y are n element vectors and
    A should contain an upper or lower triangular n by n packed symmetric matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      mublasFillMode_t
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
    @param[in]
    alpha
              specifies the scalar alpha
    @param[in]
    A         pointer storing matrix A on the GPU
    @param[in]
    x         pointer storing vector x on the GPU
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x
    @param[in]
    beta      specifies the scalar beta
    @param[out]
    y         pointer storing vector y on the GPU
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSspmv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const float*     alpha,
                                       const float*     A,
                                       const float*     x,
                                       mublas_int       incx,
                                       const float*     beta,
                                       float*           y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasDspmv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const double*    alpha,
                                       const double*    A,
                                       const double*    x,
                                       mublas_int       incx,
                                       const double*    beta,
                                       double*          y,
                                       mublas_int       incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spmv_batched performs the matrix-vector operation:

        y_i := alpha*A_i*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    n by n symmetric matrix, for i = 1, ..., batch_count.
    A should contain an upper or lower triangular n by n packed symmetric matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              number of rows and columns of each matrix A_i
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha
    @param[in]
    A         device array of device pointers storing each matrix A_i
    @param[in]
    x         device array of device pointers storing each vector x_i
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i
    @param[in]
    beta      device pointer or host pointer to scalar beta
    @param[out]
    y         device array of device pointers storing each vector y_i
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSspmvBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const A[],
                                              const float* const x[],
                                              mublas_int         incx,
                                              const float*       beta,
                                              float* const       y[],
                                              mublas_int         incy,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDspmvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const A[],
                                              const double* const x[],
                                              mublas_int          incx,
                                              const double*       beta,
                                              double* const       y[],
                                              mublas_int          incy,
                                              mublas_int          batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spmv_strided_batched performs the matrix-vector operation:

        y_i := alpha*A_i*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    n by n symmetric matrix, for i = 1, ..., batch_count.
    A should contain an upper or lower triangular n by n packed symmetric matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              number of rows and columns of each matrix A_i
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha
    @param[in]
    A         Device pointer to the first matrix A_1 on the GPU
    @param[in]
    strideA     [mublas_stride]
                stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    x         Device pointer to the first vector x_1 on the GPU
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i
    @param[in]
    stridex     [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1).
                There are no restrictions placed on stridex, however the user should
                take care to ensure that stridex is of appropriate size.
                This typically means stridex >= n * incx. stridex should be non zero.
    @param[in]
    beta      device pointer or host pointer to scalar beta
    @param[out]
    y         Device pointer to the first vector y_1 on the GPU
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i
    @param[in]
    stridey     [mublas_stride]
                stride from the start of one vector (y_i) and the next one (y_i+1).
                There are no restrictions placed on stridey, however the user should
                take care to ensure that stridey is of appropriate size.
                This typically means stridey >= n * incy. stridey should be non zero.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSspmvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const float*     alpha,
                                                     const float*     A,
                                                     mublas_stride    strideA,
                                                     const float*     x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const float*     beta,
                                                     float*           y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDspmvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const double*    alpha,
                                                     const double*    A,
                                                     mublas_stride    strideA,
                                                     const double*    x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const double*    beta,
                                                     double*          y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    sbmv performs the matrix-vector operation:

        y := alpha*A*x + beta*y,

    where alpha and beta are scalars, x and y are n element vectors and
    A should contain an upper or lower triangular n by n symmetric banded matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      mublasFillMode_t
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
    @param[in]
    k         [mublas_int]
              specifies the number of sub- and super-diagonals
    @param[in]
    alpha
              specifies the scalar alpha
    @param[in]
    A         pointer storing matrix A on the GPU
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of matrix A
    @param[in]
    x         pointer storing vector x on the GPU
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x
    @param[in]
    beta      specifies the scalar beta
    @param[out]
    y         pointer storing vector y on the GPU
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsbmv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       mublas_int       k,
                                       const float*     alpha,
                                       const float*     A,
                                       mublas_int       lda,
                                       const float*     x,
                                       mublas_int       incx,
                                       const float*     beta,
                                       float*           y,
                                       mublas_int       incy);

MUBLAS_EXPORT mublasStatus mublasDsbmv(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       mublas_int       k,
                                       const double*    alpha,
                                       const double*    A,
                                       mublas_int       lda,
                                       const double*    x,
                                       mublas_int       incx,
                                       const double*    beta,
                                       double*          y,
                                       mublas_int       incy);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    sbmv_batched performs the matrix-vector operation:

        y_i := alpha*A_i*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    n by n symmetric banded matrix, for i = 1, ..., batch_count.
    A should contain an upper or lower triangular n by n symmetric banded matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              number of rows and columns of each matrix A_i
    @param[in]
    k         [mublas_int]
              specifies the number of sub- and super-diagonals
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha
    @param[in]
    A         device array of device pointers storing each matrix A_i
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each matrix A_i
    @param[in]
    x         device array of device pointers storing each vector x_i
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i
    @param[in]
    beta      device pointer or host pointer to scalar beta
    @param[out]
    y         device array of device pointers storing each vector y_i
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasDsbmvBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublas_int          n,
                                              mublas_int          k,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double* const x[],
                                              mublas_int          incx,
                                              const double*       beta,
                                              double* const       y[],
                                              mublas_int          incy,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasSsbmvBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublas_int         n,
                                              mublas_int         k,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float* const x[],
                                              mublas_int         incx,
                                              const float*       beta,
                                              float* const       y[],
                                              mublas_int         incy,
                                              mublas_int         batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    sbmv_strided_batched performs the matrix-vector operation:

        y_i := alpha*A_i*x_i + beta*y_i,

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha and beta are scalars, x_i and y_i are vectors and A_i is an
    n by n symmetric banded matrix, for i = 1, ..., batch_count.
    A should contain an upper or lower triangular n by n symmetric banded matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              number of rows and columns of each matrix A_i
    @param[in]
    k         [mublas_int]
              specifies the number of sub- and super-diagonals
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha
    @param[in]
    A         Device pointer to the first matrix A_1 on the GPU
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each matrix A_i
    @param[in]
    strideA     [mublas_stride]
                stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    x         Device pointer to the first vector x_1 on the GPU
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i
    @param[in]
    stridex     [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1).
                There are no restrictions placed on stridex, however the user should
                take care to ensure that stridex is of appropriate size.
                This typically means stridex >= n * incx. stridex should be non zero.
    @param[in]
    beta      device pointer or host pointer to scalar beta
    @param[out]
    y         Device pointer to the first vector y_1 on the GPU
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i
    @param[in]
    stridey     [mublas_stride]
                stride from the start of one vector (y_i) and the next one (y_i+1).
                There are no restrictions placed on stridey, however the user should
                take care to ensure that stridey is of appropriate size.
                This typically means stridey >= n * incy. stridey should be non zero.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsbmvStridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     mublas_int       k,
                                                     const float*     alpha,
                                                     const float*     A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     const float*     x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const float*     beta,
                                                     float*           y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDsbmv_strided_batched(mublasHandle_t   handle,
                                                       mublasFillMode_t uplo,
                                                       mublas_int       n,
                                                       mublas_int       k,
                                                       const double*    alpha,
                                                       const double*    A,
                                                       mublas_int       lda,
                                                       mublas_stride    strideA,
                                                       const double*    x,
                                                       mublas_int       incx,
                                                       mublas_stride    stridex,
                                                       const double*    beta,
                                                       double*          y,
                                                       mublas_int       incy,
                                                       mublas_stride    stridey,
                                                       mublas_int       batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    ger,geru,gerc performs the matrix-vector operations

        A := A + alpha*x*y**T , OR
        A := A + alpha*x*y**H for gerc

    where alpha is a scalar, x and y are vectors, and A is an
    m by n matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    m         [mublas_int]
              the number of rows of the matrix A.
    @param[in]
    n         [mublas_int]
              the number of columns of the matrix A.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSger(mublasHandle_t handle,
                                      mublas_int     m,
                                      mublas_int     n,
                                      const float*   alpha,
                                      const float*   x,
                                      mublas_int     incx,
                                      const float*   y,
                                      mublas_int     incy,
                                      float*         A,
                                      mublas_int     lda);

MUBLAS_EXPORT mublasStatus mublasDger(mublasHandle_t handle,
                                      mublas_int     m,
                                      mublas_int     n,
                                      const double*  alpha,
                                      const double*  x,
                                      mublas_int     incx,
                                      const double*  y,
                                      mublas_int     incy,
                                      double*        A,
                                      mublas_int     lda);

MUBLAS_EXPORT mublasStatus mublasCgeru(mublasHandle_t   handle,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* y,
                                       mublas_int       incy,
                                       muComplex*       A,
                                       mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasZgeru(mublasHandle_t         handle,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* y,
                                       mublas_int             incy,
                                       muDoubleComplex*       A,
                                       mublas_int             lda);

MUBLAS_EXPORT mublasStatus mublasCgerc(mublasHandle_t   handle,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* y,
                                       mublas_int       incy,
                                       muComplex*       A,
                                       mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasZgerc(mublasHandle_t         handle,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* y,
                                       mublas_int             incy,
                                       muDoubleComplex*       A,
                                       mublas_int             lda);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    ger_batched,geru_batched,gerc_batched perform a batch of the matrix-vector operations

        A := A + alpha*x*y**T , OR
        A := A + alpha*x*y**H for gerc

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha is a scalar, x_i and y_i are vectors and A_i is an
    m by n matrix, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    m         [mublas_int]
              the number of rows of each matrix A_i.
    @param[in]
    n         [mublas_int]
              the number of columns of eaceh matrix A_i.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each vector x_i.
    @param[in]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i.
    @param[inout]
    A         device array of device pointers storing each matrix A_i.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgerBatched(mublasHandle_t     handle,
                                             mublas_int         m,
                                             mublas_int         n,
                                             const float*       alpha,
                                             const float* const x[],
                                             mublas_int         incx,
                                             const float* const y[],
                                             mublas_int         incy,
                                             float* const       A[],
                                             mublas_int         lda,
                                             mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDgerBatched(mublasHandle_t      handle,
                                             mublas_int          m,
                                             mublas_int          n,
                                             const double*       alpha,
                                             const double* const x[],
                                             mublas_int          incx,
                                             const double* const y[],
                                             mublas_int          incy,
                                             double* const       A[],
                                             mublas_int          lda,
                                             mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCgeruBatched(mublasHandle_t         handle,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex* const y[],
                                              mublas_int             incy,
                                              muComplex* const       A[],
                                              mublas_int             lda,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZgeruBatched(mublasHandle_t               handle,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex* const y[],
                                              mublas_int                   incy,
                                              muDoubleComplex* const       A[],
                                              mublas_int                   lda,
                                              mublas_int                   batch_count);

MUBLAS_EXPORT mublasStatus mublasCgercBatched(mublasHandle_t         handle,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex* const y[],
                                              mublas_int             incy,
                                              muComplex* const       A[],
                                              mublas_int             lda,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZgercBatched(mublasHandle_t               handle,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex* const y[],
                                              mublas_int                   incy,
                                              muDoubleComplex* const       A[],
                                              mublas_int                   lda,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    ger_strided_batched,geru_strided_batched,gerc_strided_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*y_i**T, OR
        A_i := A_i + alpha*x_i*y_i**H  for gerc

    where (A_i, x_i, y_i) is the i-th instance of the batch.
    alpha is a scalar, x_i and y_i are vectors and A_i is an
    m by n matrix, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    m         [mublas_int]
              the number of rows of each matrix A_i.
    @param[in]
    n         [mublas_int]
              the number of columns of each matrix A_i.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer to the first vector (x_1) in the batch.
    @param[in]
    incx      [mublas_int]
              specifies the increments for the elements of each vector x_i.
    @param[in]
    stridex   [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
              There are no restrictions placed on stride_x, however the user should
              take care to ensure that stride_x is of appropriate size, for a typical
              case this means stride_x >= m * incx.
    @param[inout]
    y         device pointer to the first vector (y_1) in the batch.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each vector y_i.
    @param[in]
    stridey   [mublas_stride]
              stride from the start of one vector (y_i) and the next one (y_i+1).
              There are no restrictions placed on stride_y, however the user should
              take care to ensure that stride_y is of appropriate size, for a typical
              case this means stride_y >= n * incy.
    @param[inout]
    A         device pointer to the first matrix (A_1) in the batch.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    strideA     [mublas_stride]
                stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgerStridedBatched(mublasHandle_t handle,
                                                    mublas_int     m,
                                                    mublas_int     n,
                                                    const float*   alpha,
                                                    const float*   x,
                                                    mublas_int     incx,
                                                    mublas_stride  stridex,
                                                    const float*   y,
                                                    mublas_int     incy,
                                                    mublas_stride  stridey,
                                                    float*         A,
                                                    mublas_int     lda,
                                                    mublas_stride  strideA,
                                                    mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasDgerStridedBatched(mublasHandle_t handle,
                                                    mublas_int     m,
                                                    mublas_int     n,
                                                    const double*  alpha,
                                                    const double*  x,
                                                    mublas_int     incx,
                                                    mublas_stride  stridex,
                                                    const double*  y,
                                                    mublas_int     incy,
                                                    mublas_stride  stridey,
                                                    double*        A,
                                                    mublas_int     lda,
                                                    mublas_stride  strideA,
                                                    mublas_int     batch_count);

MUBLAS_EXPORT mublasStatus mublasCgeruStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const muComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     muComplex*       A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZgeruStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const muDoubleComplex* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     muDoubleComplex*       A,
                                                     mublas_int             lda,
                                                     mublas_stride          strideA,
                                                     mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasCgercStridedBatched(mublasHandle_t   handle,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const muComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     muComplex*       A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZgercStridedBatched(mublasHandle_t         handle,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const muDoubleComplex* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     muDoubleComplex*       A,
                                                     mublas_int             lda,
                                                     mublas_stride          strideA,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spr performs the matrix-vector operations

        A := A + alpha*x*x**T

    where alpha is a scalar, x is a vector, and A is an
    n by n symmetric matrix, supplied in packed form.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of A is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of A is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[inout]
    AP        device pointer storing the packed version of the specified triangular portion of
              the symmetric matrix A. Of at least size ((n * (n + 1)) / 2).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of the symmetric matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 4)
                        1 2 4 7
                        2 3 5 8   -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        4 5 6 9
                        7 8 9 0
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of the symmetric matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 4)
                        1 2 3 4
                        2 5 6 7    -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        3 6 8 9
                        4 7 9 0
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSspr(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const float*     alpha,
                                      const float*     x,
                                      mublas_int       incx,
                                      float*           AP);

MUBLAS_EXPORT mublasStatus mublasDspr(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const double*    alpha,
                                      const double*    x,
                                      mublas_int       incx,
                                      double*          AP);

MUBLAS_EXPORT mublasStatus mublasCspr(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const muComplex* alpha,
                                      const muComplex* x,
                                      mublas_int       incx,
                                      muComplex*       AP);

MUBLAS_EXPORT mublasStatus mublasZspr(mublasHandle_t         handle,
                                      mublasFillMode_t       uplo,
                                      mublas_int             n,
                                      const muDoubleComplex* alpha,
                                      const muDoubleComplex* x,
                                      mublas_int             incx,
                                      muDoubleComplex*       AP);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spr_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*x_i**T

    where alpha is a scalar, x_i is a vector, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[inout]
    AP        device array of device pointers storing the packed version of the specified triangular portion of
              each symmetric matrix A_i of at least size ((n * (n + 1)) / 2). Array is of at least size batch_count.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 4)
                        1 2 4 7
                        2 3 5 8   -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        4 5 6 9
                        7 8 9 0
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 4)
                        1 2 3 4
                        2 5 6 7    -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        3 6 8 9
                        4 7 9 0
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsprBatched(mublasHandle_t     handle,
                                             mublasFillMode_t   uplo,
                                             mublas_int         n,
                                             const float*       alpha,
                                             const float* const x[],
                                             mublas_int         incx,
                                             float* const       AP[],
                                             mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsprBatched(mublasHandle_t      handle,
                                             mublasFillMode_t    uplo,
                                             mublas_int          n,
                                             const double*       alpha,
                                             const double* const x[],
                                             mublas_int          incx,
                                             double* const       AP[],
                                             mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsprBatched(mublasHandle_t         handle,
                                             mublasFillMode_t       uplo,
                                             mublas_int             n,
                                             const muComplex*       alpha,
                                             const muComplex* const x[],
                                             mublas_int             incx,
                                             muComplex* const       AP[],
                                             mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsprBatched(mublasHandle_t               handle,
                                             mublasFillMode_t             uplo,
                                             mublas_int                   n,
                                             const muDoubleComplex*       alpha,
                                             const muDoubleComplex* const x[],
                                             mublas_int                   incx,
                                             muDoubleComplex* const       AP[],
                                             mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spr_strided_batched performs the matrix-vector operations

        A_i := A_i + alpha*x_i*x_i**T

    where alpha is a scalar, x_i is a vector, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer pointing to the first vector (x_1).
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
    @param[inout]
    AP        device pointer storing the packed version of the specified triangular portion of
              each symmetric matrix A_i. Points to the first A_1.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 4)
                        1 2 4 7
                        2 3 5 8   -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        4 5 6 9
                        7 8 9 0
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(2) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 4)
                        1 2 3 4
                        2 5 6 7    -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        3 6 8 9
                        4 7 9 0
    @param[in]
    stride_A    [mublas_stride]
                stride from the start of one (A_i) and the next (A_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsprStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const float*     alpha,
                                                    const float*     x,
                                                    mublas_int       incx,
                                                    mublas_stride    stride_x,
                                                    float*           AP,
                                                    mublas_stride    stride_A,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDsprStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const double*    alpha,
                                                    const double*    x,
                                                    mublas_int       incx,
                                                    mublas_stride    stride_x,
                                                    double*          AP,
                                                    mublas_stride    stride_A,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCsprStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const muComplex* alpha,
                                                    const muComplex* x,
                                                    mublas_int       incx,
                                                    mublas_stride    stride_x,
                                                    muComplex*       AP,
                                                    mublas_stride    stride_A,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZsprStridedBatched(mublasHandle_t         handle,
                                                    mublasFillMode_t       uplo,
                                                    mublas_int             n,
                                                    const muDoubleComplex* alpha,
                                                    const muDoubleComplex* x,
                                                    mublas_int             incx,
                                                    mublas_stride          stride_x,
                                                    muDoubleComplex*       AP,
                                                    mublas_stride          stride_A,
                                                    mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spr2 performs the matrix-vector operation

        A := A + alpha*x*y**T + alpha*y*x**T

    where alpha is a scalar, x and y are vectors, and A is an
    n by n symmetric matrix, supplied in packed form.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of A is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of A is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    AP        device pointer storing the packed version of the specified triangular portion of
              the symmetric matrix A. Of at least size ((n * (n + 1)) / 2).
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of the symmetric matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 4)
                        1 2 4 7
                        2 3 5 8   -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        4 5 6 9
                        7 8 9 0
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of the symmetric matrix A is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(n) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 4)
                        1 2 3 4
                        2 5 6 7    -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        3 6 8 9
                        4 7 9 0
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSspr2(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const float*     alpha,
                                       const float*     x,
                                       mublas_int       incx,
                                       const float*     y,
                                       mublas_int       incy,
                                       float*           AP);

MUBLAS_EXPORT mublasStatus mublasDspr2(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const double*    alpha,
                                       const double*    x,
                                       mublas_int       incx,
                                       const double*    y,
                                       mublas_int       incy,
                                       double*          AP);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spr2_batched performs the matrix-vector operation

        A_i := A_i + alpha*x_i*y_i**T + alpha*y_i*x_i**T

    where alpha is a scalar, x_i and y_i are vectors, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[inout]
    AP        device array of device pointers storing the packed version of the specified triangular portion of
              each symmetric matrix A_i of at least size ((n * (n + 1)) / 2). Array is of at least size batch_count.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 4)
                        1 2 4 7
                        2 3 5 8   -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        4 5 6 9
                        7 8 9 0
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(n) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 4)
                        1 2 3 4
                        2 5 6 7    -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        3 6 8 9
                        4 7 9 0
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSspr2Batched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const x[],
                                              mublas_int         incx,
                                              const float* const y[],
                                              mublas_int         incy,
                                              float* const       AP[],
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDspr2Batched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const x[],
                                              mublas_int          incx,
                                              const double* const y[],
                                              mublas_int          incy,
                                              double* const       AP[],
                                              mublas_int          batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    spr2_strided_batched performs the matrix-vector operation

        A_i := A_i + alpha*x_i*y_i**T + alpha*y_i*x_i**T

    where alpha is a scalar, x_i and y_i are vectors, and A_i is an
    n by n symmetric matrix, supplied in packed form, for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              MUBLAS_FILL_MODE_UPPER: The upper triangular part of each A_i is supplied in AP.
              MUBLAS_FILL_MODE_LOWER: The lower triangular part of each A_i is supplied in AP.
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A_i, must be at least 0.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer pointing to the first vector (x_1).
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
    @param[in]
    y         device pointer pointing to the first vector (y_1).
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    stride_y  [mublas_stride]
              stride from the start of one vector (y_i) and the next one (y_i+1).
    @param[inout]
    AP        device pointer storing the packed version of the specified triangular portion of
              each symmetric matrix A_i. Points to the first A_1.
              if uplo == MUBLAS_FILL_MODE_UPPER:
                The upper triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(0,1)
                AP(2) = A(1,1), etc.
                    Ex: (MUBLAS_FILL_MODE_UPPER; n = 4)
                        1 2 4 7
                        2 3 5 8   -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        4 5 6 9
                        7 8 9 0
            if uplo == MUBLAS_FILL_MODE_LOWER:
                The lower triangular portion of each symmetric matrix A_i is supplied.
                The matrix is compacted so that AP contains the triangular portion column-by-column
                so that:
                AP(0) = A(0,0)
                AP(1) = A(1,0)
                AP(n) = A(2,1), etc.
                    Ex: (MUBLAS_FILL_MODE_LOWER; n = 4)
                        1 2 3 4
                        2 5 6 7    -----> [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
                        3 6 8 9
                        4 7 9 0
    @param[in]
    stride_A    [mublas_stride]
                stride from the start of one (A_i) and the next (A_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSspr2StridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const float*     alpha,
                                                     const float*     x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     const float*     y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     float*           AP,
                                                     mublas_stride    stride_A,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDspr2StridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const double*    alpha,
                                                     const double*    x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     const double*    y,
                                                     mublas_int       incy,
                                                     mublas_stride    stride_y,
                                                     double*          AP,
                                                     mublas_stride    stride_A,
                                                     mublas_int       batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    syr performs the matrix-vector operations

        A := A + alpha*x*x**T

    where alpha is a scalar, x is a vector, and A is an
    n by n symmetric matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced

    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[inout]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyr(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const float*     alpha,
                                      const float*     x,
                                      mublas_int       incx,
                                      float*           A,
                                      mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasDsyr(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const double*    alpha,
                                      const double*    x,
                                      mublas_int       incx,
                                      double*          A,
                                      mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasCsyr(mublasHandle_t   handle,
                                      mublasFillMode_t uplo,
                                      mublas_int       n,
                                      const muComplex* alpha,
                                      const muComplex* x,
                                      mublas_int       incx,
                                      muComplex*       A,
                                      mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasZsyr(mublasHandle_t         handle,
                                      mublasFillMode_t       uplo,
                                      mublas_int             n,
                                      const muDoubleComplex* alpha,
                                      const muDoubleComplex* x,
                                      mublas_int             incx,
                                      muDoubleComplex*       A,
                                      mublas_int             lda);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    syr_batched performs a batch of matrix-vector operations

        A[i] := A[i] + alpha*x[i]*x[i]**T

    where alpha is a scalar, x is an array of vectors, and A is an array of
    n by n symmetric matrices, for i = 1 , ... , batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[inout]
    A         device array of device pointers storing each matrix A_i.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrBatched(mublasHandle_t     handle,
                                             mublasFillMode_t   uplo,
                                             mublas_int         n,
                                             const float*       alpha,
                                             const float* const x[],
                                             mublas_int         incx,
                                             float* const       A[],
                                             mublas_int         lda,
                                             mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyrBatched(mublasHandle_t      handle,
                                             mublasFillMode_t    uplo,
                                             mublas_int          n,
                                             const double*       alpha,
                                             const double* const x[],
                                             mublas_int          incx,
                                             double* const       A[],
                                             mublas_int          lda,
                                             mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyrBatched(mublasHandle_t         handle,
                                             mublasFillMode_t       uplo,
                                             mublas_int             n,
                                             const muComplex*       alpha,
                                             const muComplex* const x[],
                                             mublas_int             incx,
                                             muComplex* const       A[],
                                             mublas_int             lda,
                                             mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyrBatched(mublasHandle_t               handle,
                                             mublasFillMode_t             uplo,
                                             mublas_int                   n,
                                             const muDoubleComplex*       alpha,
                                             const muDoubleComplex* const x[],
                                             mublas_int                   incx,
                                             muDoubleComplex* const       A[],
                                             mublas_int                   lda,
                                             mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    syr_strided_batched performs the matrix-vector operations

        A[i] := A[i] + alpha*x[i]*x[i]**T

    where alpha is a scalar, vectors, and A is an array of
    n by n symmetric matrices, for i = 1 , ... , batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stridex   [mublas_stride]
              specifies the pointer increment between vectors (x_i) and (x_i+1).
    @param[inout]
    A         device pointer to the first matrix A_1.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    strideA   [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const float*     alpha,
                                                    const float*     x,
                                                    mublas_int       incx,
                                                    mublas_stride    stridex,
                                                    float*           A,
                                                    mublas_int       lda,
                                                    mublas_stride    strideA,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyrStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const double*    alpha,
                                                    const double*    x,
                                                    mublas_int       incx,
                                                    mublas_stride    stridex,
                                                    double*          A,
                                                    mublas_int       lda,
                                                    mublas_stride    strideA,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyrStridedBatched(mublasHandle_t   handle,
                                                    mublasFillMode_t uplo,
                                                    mublas_int       n,
                                                    const muComplex* alpha,
                                                    const muComplex* x,
                                                    mublas_int       incx,
                                                    mublas_stride    stridex,
                                                    muComplex*       A,
                                                    mublas_int       lda,
                                                    mublas_stride    strideA,
                                                    mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyrStridedBatched(mublasHandle_t         handle,
                                                    mublasFillMode_t       uplo,
                                                    mublas_int             n,
                                                    const muDoubleComplex* alpha,
                                                    const muDoubleComplex* x,
                                                    mublas_int             incx,
                                                    mublas_stride          stridex,
                                                    muDoubleComplex*       A,
                                                    mublas_int             lda,
                                                    mublas_stride          strideA,
                                                    mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    syr2 performs the matrix-vector operations

        A := A + alpha*x*y**T + alpha*y*x**T

    where alpha is a scalar, x and y are vectors, and A is an
    n by n symmetric matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced

    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    y         device pointer storing vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyr2(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const float*     alpha,
                                       const float*     x,
                                       mublas_int       incx,
                                       const float*     y,
                                       mublas_int       incy,
                                       float*           A,
                                       mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasDsyr2(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const double*    alpha,
                                       const double*    x,
                                       mublas_int       incx,
                                       const double*    y,
                                       mublas_int       incy,
                                       double*          A,
                                       mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasCsyr2(mublasHandle_t   handle,
                                       mublasFillMode_t uplo,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       const muComplex* y,
                                       mublas_int       incy,
                                       muComplex*       A,
                                       mublas_int       lda);

MUBLAS_EXPORT mublasStatus mublasZsyr2(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       const muDoubleComplex* y,
                                       mublas_int             incy,
                                       muDoubleComplex*       A,
                                       mublas_int             lda);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    syr2_batched performs a batch of matrix-vector operations

        A[i] := A[i] + alpha*x[i]*y[i]**T + alpha*y[i]*x[i]**T

    where alpha is a scalar, x[i] and y[i] are vectors, and A[i] is a
    n by n symmetric matrix, for i = 1 , ... , batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              the number of rows and columns of matrix A.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[inout]
    A         device array of device pointers storing each matrix A_i.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyr2Batched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const x[],
                                              mublas_int         incx,
                                              const float* const y[],
                                              mublas_int         incy,
                                              float* const       A[],
                                              mublas_int         lda,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyr2Batched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const x[],
                                              mublas_int          incx,
                                              const double* const y[],
                                              mublas_int          incy,
                                              double* const       A[],
                                              mublas_int          lda,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyr2Batched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              const muComplex* const y[],
                                              mublas_int             incy,
                                              muComplex* const       A[],
                                              mublas_int             lda,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyr2Batched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              const muDoubleComplex* const y[],
                                              mublas_int                   incy,
                                              muDoubleComplex* const       A[],
                                              mublas_int                   lda,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 2 API

    \details
    syr2_strided_batched the matrix-vector operations

        A[i] := A[i] + alpha*x[i]*y[i]**T + alpha*y[i]*x[i]**T

    where alpha is a scalar, x[i] and y[i] are vectors, and A[i] is a
    n by n symmetric matrices, for i = 1 , ... , batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    n         [mublas_int]
              the number of rows and columns of each matrix A.
    @param[in]
    alpha
              device pointer or host pointer to scalar alpha.
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stridex   [mublas_stride]
              specifies the pointer increment between vectors (x_i) and (x_i+1).
    @param[in]
    y         device pointer to the first vector y_1.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    stridey   [mublas_stride]
              specifies the pointer increment between vectors (y_i) and (y_i+1).
    @param[inout]
    A         device pointer to the first matrix A_1.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    strideA   [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyr2StridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const float*     alpha,
                                                     const float*     x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const float*     y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     float*           A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyr2StridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const double*    alpha,
                                                     const double*    x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const double*    y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     double*          A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyr2StridedBatched(mublasHandle_t   handle,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stridex,
                                                     const muComplex* y,
                                                     mublas_int       incy,
                                                     mublas_stride    stridey,
                                                     muComplex*       A,
                                                     mublas_int       lda,
                                                     mublas_stride    strideA,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyr2StridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stridex,
                                                     const muDoubleComplex* y,
                                                     mublas_int             incy,
                                                     mublas_stride          stridey,
                                                     muDoubleComplex*       A,
                                                     mublas_int             lda,
                                                     mublas_stride          strideA,
                                                     mublas_int             batch_count);
//! @}

/*
 * ===========================================================================
 *    level 3 BLAS
 * ===========================================================================
 */

/*! @{
    \brief BLAS Level 3 API

    \details
    hemm performs one of the matrix-matrix operations:

    C := alpha*A*B + beta*C if side == MUBLAS_SIDE_LEFT,
    C := alpha*B*A + beta*C if side == MUBLAS_SIDE_RIGHT,

    where alpha and beta are scalars, B and C are m by n matrices, and
    A is a Hermitian matrix stored as either upper or lower.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side  [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:      C := alpha*A*B + beta*C
            MUBLAS_SIDE_RIGHT:     C := alpha*B*A + beta*C

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B and C. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B and C. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A and B are not referenced.

    @param[in]
    A       pointer storing matrix A on the GPU.
            A is m by m if side == MUBLAS_SIDE_LEFT
            A is n by n if side == MUBLAS_SIDE_RIGHT
            Only the upper/lower triangular part is accessed.
            The imaginary component of the diagonal elements is not used.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            otherwise lda >= max( 1, n ).

    @param[in]
    B       pointer storing matrix B on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B. ldb >= max( 1, m )

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, m )

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChemm(mublasHandle_t   handle,
                                       mublasSideMode_t side,
                                       mublasFillMode_t uplo,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* A,
                                       mublas_int       lda,
                                       const muComplex* B,
                                       mublas_int       ldb,
                                       const muComplex* beta,
                                       muComplex*       C,
                                       mublas_int       ldc);

MUBLAS_EXPORT mublasStatus mublasZhemm(mublasHandle_t         handle,
                                       mublasSideMode_t       side,
                                       mublasFillMode_t       uplo,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* B,
                                       mublas_int             ldb,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       C,
                                       mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    hemm_batched performs a batch of the matrix-matrix operations:

    C_i := alpha*A_i*B_i + beta*C_i if side == MUBLAS_SIDE_LEFT,
    C_i := alpha*B_i*A_i + beta*C_i if side == MUBLAS_SIDE_RIGHT,

    where alpha and beta are scalars, B_i and C_i are m by n matrices, and
    A_i is a Hermitian matrix stored as either upper or lower.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side  [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:      C_i := alpha*A_i*B_i + beta*C_i
            MUBLAS_SIDE_RIGHT:     C_i := alpha*B_i*A_i + beta*C_i

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i and C_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i and C_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i and B_i are not referenced.

    @param[in]
    A       device array of device pointers storing each matrix A_i on the GPU.
            A_i is m by m if side == MUBLAS_SIDE_LEFT
            A_i is n by n if side == MUBLAS_SIDE_RIGHT
            Only the upper/lower triangular part is accessed.
            The imaginary component of the diagonal elements is not used.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            otherwise lda >= max( 1, n ).

    @param[in]
    B       device array of device pointers storing each matrix B_i on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i. ldb >= max( 1, m )

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C_i need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C_i. ldc >= max( 1, m )

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChemmBatched(mublasHandle_t         handle,
                                              mublasSideMode_t       side,
                                              mublasFillMode_t       uplo,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const B[],
                                              mublas_int             ldb,
                                              const muComplex*       beta,
                                              muComplex* const       C[],
                                              mublas_int             ldc,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZhemmBatched(mublasHandle_t               handle,
                                              mublasSideMode_t             side,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const B[],
                                              mublas_int                   ldb,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       C[],
                                              mublas_int                   ldc,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    hemm_strided_batched performs a batch of the matrix-matrix operations:

    C_i := alpha*A_i*B_i + beta*C_i if side == MUBLAS_SIDE_LEFT,
    C_i := alpha*B_i*A_i + beta*C_i if side == MUBLAS_SIDE_RIGHT,

    where alpha and beta are scalars, B_i and C_i are m by n matrices, and
    A_i is a Hermitian matrix stored as either upper or lower.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side  [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:      C_i := alpha*A_i*B_i + beta*C_i
            MUBLAS_SIDE_RIGHT:     C_i := alpha*B_i*A_i + beta*C_i

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i and C_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i and C_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i and B_i are not referenced.

    @param[in]
    A       device pointer to first matrix A_1
            A_i is m by m if side == MUBLAS_SIDE_LEFT
            A_i is n by n if side == MUBLAS_SIDE_RIGHT
            Only the upper/lower triangular part is accessed.
            The imaginary component of the diagonal elements is not used.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            otherwise lda >= max( 1, n ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    B       device pointer to first matrix B_1 of dimension (ldb, n) on the GPU

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i.
            if side = MUBLAS_OP_N,  ldb >= max( 1, m ),
            otherwise ldb >= max( 1, n ).

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C        device pointer to first matrix C_1 of dimension (ldc, n) on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, m )

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasChemmStridedBatched(mublasHandle_t   handle,
                                                     mublasSideMode_t side,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const muComplex* B,
                                                     mublas_int       ldb,
                                                     mublas_stride    stride_B,
                                                     const muComplex* beta,
                                                     muComplex*       C,
                                                     mublas_int       ldc,
                                                     mublas_stride    stride_C,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZhemmStridedBatched(mublasHandle_t         handle,
                                                     mublasSideMode_t       side,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* B,
                                                     mublas_int             ldb,
                                                     mublas_stride          stride_B,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       C,
                                                     mublas_int             ldc,
                                                     mublas_stride          stride_C,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    herk performs one of the matrix-matrix operations for a Hermitian rank-k update

    C := alpha*op( A )*op( A )^H + beta*C

    where  alpha and beta are scalars, op(A) is an n by k matrix, and
    C is a n x n Hermitian matrix stored as either upper or lower.

        op( A ) = A, and A is n by k if transA == MUBLAS_OP_N
        op( A ) = A^H and A is k by n if transA == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C is a  lower triangular matrix

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_C:  op(A) = A^H
            MUBLAS_OP_N:                 op(A) = A

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       pointer storing matrix A on the GPU.
            Martrix dimension is ( lda, k ) when if transA = MUBLAS_OP_N, otherwise (lda, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if transA = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherk(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const float*      alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       const float*      beta,
                                       muComplex*        C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZherk(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublas_int             n,
                                       mublas_int             k,
                                       const double*          alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const double*          beta,
                                       muDoubleComplex*       C,
                                       mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    herk_batched performs a batch of the matrix-matrix operations for a Hermitian rank-k update

    C_i := alpha*op( A_i )*op( A_i )^H + beta*C_i

    where  alpha and beta are scalars, op(A) is an n by k matrix, and
    C_i is a n x n Hermitian matrix stored as either upper or lower.

        op( A_i ) = A_i, and A_i is n by k if transA == MUBLAS_OP_N
        op( A_i ) = A_i^H and A_i is k by n if transA == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_C: op(A) = A^H
            MUBLAS_OP_N:                op(A) = A

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       device array of device pointers storing each matrix_i A of dimension (lda, k)
            when transA is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if transA = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherkBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      transA,
                                              mublas_int             n,
                                              mublas_int             k,
                                              const float*           alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const float*           beta,
                                              muComplex* const       C[],
                                              mublas_int             ldc,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZherkBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            transA,
                                              mublas_int                   n,
                                              mublas_int                   k,
                                              const double*                alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const double*                beta,
                                              muDoubleComplex* const       C[],
                                              mublas_int                   ldc,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    herk_strided_batched performs a batch of the matrix-matrix operations for a Hermitian rank-k update

    C_i := alpha*op( A_i )*op( A_i )^H + beta*C_i

    where  alpha and beta are scalars, op(A) is an n by k matrix, and
    C_i is a n x n Hermitian matrix stored as either upper or lower.

        op( A_i ) = A_i, and A_i is n by k if transA == MUBLAS_OP_N
        op( A_i ) = A_i^H and A_i is k by n if transA == MUBLAS_OP_C


    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_C: op(A) = A^H
            MUBLAS_OP_N:                op(A) = A

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_1 on the GPU of dimension (lda, k)
            when transA is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if transA = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       Device pointer to the first matrix C_1 on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherkStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const float*      alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const float*      beta,
                                                     muComplex*        C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_C,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZherkStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublas_int             n,
                                                     mublas_int             k,
                                                     const double*          alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const double*          beta,
                                                     muDoubleComplex*       C,
                                                     mublas_int             ldc,
                                                     mublas_stride          stride_C,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    her2k performs one of the matrix-matrix operations for a Hermitian rank-2k update

    C := alpha*op( A )*op( B )^H + conj(alpha)*op( B )*op( A )^H + beta*C

    where  alpha and beta are scalars, op(A) and op(B) are n by k matrices, and
    C is a n x n Hermitian matrix stored as either upper or lower.

        op( A ) = A, op( B ) = B, and A and B are n by k if trans == MUBLAS_OP_N
        op( A ) = A^H, op( B ) = B^H,  and A and B are k by n if trans == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_C:  op( A ) = A^H, op( B ) = B^H
            MUBLAS_OP_N:                 op( A ) = A, op( B ) = B

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       pointer storing matrix A on the GPU.
            Martrix dimension is ( lda, k ) when if trans = MUBLAS_OP_N, otherwise (lda, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).
    @param[in]
    B       pointer storing matrix B on the GPU.
            Martrix dimension is ( ldb, k ) when if trans = MUBLAS_OP_N, otherwise (ldb, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).
    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCher2k(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const muComplex*  alpha,
                                        const muComplex*  A,
                                        mublas_int        lda,
                                        const muComplex*  B,
                                        mublas_int        ldb,
                                        const float*      beta,
                                        muComplex*        C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZher2k(mublasHandle_t         handle,
                                        mublasFillMode_t       uplo,
                                        mublasOperation_t      trans,
                                        mublas_int             n,
                                        mublas_int             k,
                                        const muDoubleComplex* alpha,
                                        const muDoubleComplex* A,
                                        mublas_int             lda,
                                        const muDoubleComplex* B,
                                        mublas_int             ldb,
                                        const double*          beta,
                                        muDoubleComplex*       C,
                                        mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    her2k_batched performs a batch of the matrix-matrix operations for a Hermitian rank-2k update

    C_i := alpha*op( A_i )*op( B_i )^H + conj(alpha)*op( B_i )*op( A_i )^H + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrices, and
    C_i is a n x n Hermitian matrix stored as either upper or lower.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^H, op( B_i ) = B_i^H,  and A_i and B_i are k by n if trans == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_C: op(A) = A^H
            MUBLAS_OP_N:                op(A) = A

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       device array of device pointers storing each matrix_i A of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).
    @param[in]
    B       device array of device pointers storing each matrix_i B of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).
    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCher2kBatched(mublasHandle_t         handle,
                                               mublasFillMode_t       uplo,
                                               mublasOperation_t      trans,
                                               mublas_int             n,
                                               mublas_int             k,
                                               const muComplex*       alpha,
                                               const muComplex* const A[],
                                               mublas_int             lda,
                                               const muComplex* const B[],
                                               mublas_int             ldb,
                                               const float*           beta,
                                               muComplex* const       C[],
                                               mublas_int             ldc,
                                               mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZher2kBatched(mublasHandle_t               handle,
                                               mublasFillMode_t             uplo,
                                               mublasOperation_t            trans,
                                               mublas_int                   n,
                                               mublas_int                   k,
                                               const muDoubleComplex*       alpha,
                                               const muDoubleComplex* const A[],
                                               mublas_int                   lda,
                                               const muDoubleComplex* const B[],
                                               mublas_int                   ldb,
                                               const double*                beta,
                                               muDoubleComplex* const       C[],
                                               mublas_int                   ldc,
                                               mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    her2k_strided_batched performs a batch of the matrix-matrix operations for a Hermitian rank-2k update

    C_i := alpha*op( A_i )*op( B_i )^H + conj(alpha)*op( B_i )*op( A_i )^H + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrices, and
    C_i is a n x n Hermitian matrix stored as either upper or lower.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^H, op( B_i ) = B_i^H,  and A_i and B_i are k by n if trans == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_C: op( A_i ) = A_i^H, op( B_i ) = B_i^H
            MUBLAS_OP_N:                op( A_i ) = A_i, op( B_i ) = B_i

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_1 on the GPU of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    B       Device pointer to the first matrix B_1 on the GPU of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       Device pointer to the first matrix C_1 on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCher2kStridedBatched(mublasHandle_t    handle,
                                                      mublasFillMode_t  uplo,
                                                      mublasOperation_t trans,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const muComplex*  alpha,
                                                      const muComplex*  A,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_A,
                                                      const muComplex*  B,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_B,
                                                      const float*      beta,
                                                      muComplex*        C,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_C,
                                                      mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZher2kStridedBatched(mublasHandle_t         handle,
                                                      mublasFillMode_t       uplo,
                                                      mublasOperation_t      trans,
                                                      mublas_int             n,
                                                      mublas_int             k,
                                                      const muDoubleComplex* alpha,
                                                      const muDoubleComplex* A,
                                                      mublas_int             lda,
                                                      mublas_stride          stride_A,
                                                      const muDoubleComplex* B,
                                                      mublas_int             ldb,
                                                      mublas_stride          stride_B,
                                                      const double*          beta,
                                                      muDoubleComplex*       C,
                                                      mublas_int             ldc,
                                                      mublas_stride          stride_C,
                                                      mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    herkx performs one of the matrix-matrix operations for a Hermitian rank-k update

    C := alpha*op( A )*op( B )^H + beta*C

    where  alpha and beta are scalars, op(A) and op(B) are n by k matrices, and
    C is a n x n Hermitian matrix stored as either upper or lower.
    This routine should only be used when the caller can guarantee that the result of op( A )*op( B )^T will be Hermitian.


        op( A ) = A, op( B ) = B, and A and B are n by k if trans == MUBLAS_OP_N
        op( A ) = A^H, op( B ) = B^H,  and A and B are k by n if trans == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_C:  op( A ) = A^H, op( B ) = B^H
            MUBLAS_OP_N:                 op( A ) = A, op( B ) = B

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       pointer storing matrix A on the GPU.
            Martrix dimension is ( lda, k ) when if trans = MUBLAS_OP_N, otherwise (lda, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).
    @param[in]
    B       pointer storing matrix B on the GPU.
            Martrix dimension is ( ldb, k ) when if trans = MUBLAS_OP_N, otherwise (ldb, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).
    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherkx(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const muComplex*  alpha,
                                        const muComplex*  A,
                                        mublas_int        lda,
                                        const muComplex*  B,
                                        mublas_int        ldb,
                                        const float*      beta,
                                        muComplex*        C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZherkx(mublasHandle_t         handle,
                                        mublasFillMode_t       uplo,
                                        mublasOperation_t      trans,
                                        mublas_int             n,
                                        mublas_int             k,
                                        const muDoubleComplex* alpha,
                                        const muDoubleComplex* A,
                                        mublas_int             lda,
                                        const muDoubleComplex* B,
                                        mublas_int             ldb,
                                        const double*          beta,
                                        muDoubleComplex*       C,
                                        mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    herkx_batched performs a batch of the matrix-matrix operations for a Hermitian rank-k update

    C_i := alpha*op( A_i )*op( B_i )^H + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrices, and
    C_i is a n x n Hermitian matrix stored as either upper or lower.
    This routine should only be used when the caller can guarantee that the result of op( A )*op( B )^T will be Hermitian.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^H, op( B_i ) = B_i^H,  and A_i and B_i are k by n if trans == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_C: op(A) = A^H
            MUBLAS_OP_N:                op(A) = A

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       device array of device pointers storing each matrix_i A of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    B       device array of device pointers storing each matrix_i B of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherkxBatched(mublasHandle_t         handle,
                                               mublasFillMode_t       uplo,
                                               mublasOperation_t      trans,
                                               mublas_int             n,
                                               mublas_int             k,
                                               const muComplex*       alpha,
                                               const muComplex* const A[],
                                               mublas_int             lda,
                                               const muComplex* const B[],
                                               mublas_int             ldb,
                                               const float*           beta,
                                               muComplex* const       C[],
                                               mublas_int             ldc,
                                               mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZherkxBatched(mublasHandle_t               handle,
                                               mublasFillMode_t             uplo,
                                               mublasOperation_t            trans,
                                               mublas_int                   n,
                                               mublas_int                   k,
                                               const muDoubleComplex*       alpha,
                                               const muDoubleComplex* const A[],
                                               mublas_int                   lda,
                                               const muDoubleComplex* const B[],
                                               mublas_int                   ldb,
                                               const double*                beta,
                                               muDoubleComplex* const       C[],
                                               mublas_int                   ldc,
                                               mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    herkx_strided_batched performs a batch of the matrix-matrix operations for a Hermitian rank-k update

    C_i := alpha*op( A_i )*op( B_i )^H + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrices, and
    C_i is a n x n Hermitian matrix stored as either upper or lower.
    This routine should only be used when the caller can guarantee that the result of op( A )*op( B )^T will be Hermitian.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^H, op( B_i ) = B_i^H,  and A_i and B_i are k by n if trans == MUBLAS_OP_C

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_C: op( A_i ) = A_i^H, op( B_i ) = B_i^H
            MUBLAS_OP_N:                op( A_i ) = A_i, op( B_i ) = B_i

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_1 on the GPU of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    B       Device pointer to the first matrix B_1 on the GPU of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       Device pointer to the first matrix C_1 on the GPU.
            The imaginary component of the diagonal elements are not used but are set to zero unless quick return.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasCherkxStridedBatched(mublasHandle_t    handle,
                                                      mublasFillMode_t  uplo,
                                                      mublasOperation_t trans,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const muComplex*  alpha,
                                                      const muComplex*  A,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_A,
                                                      const muComplex*  B,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_B,
                                                      const float*      beta,
                                                      muComplex*        C,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_C,
                                                      mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZherkxStridedBatched(mublasHandle_t         handle,
                                                      mublasFillMode_t       uplo,
                                                      mublasOperation_t      trans,
                                                      mublas_int             n,
                                                      mublas_int             k,
                                                      const muDoubleComplex* alpha,
                                                      const muDoubleComplex* A,
                                                      mublas_int             lda,
                                                      mublas_stride          stride_A,
                                                      const muDoubleComplex* B,
                                                      mublas_int             ldb,
                                                      mublas_stride          stride_B,
                                                      const double*          beta,
                                                      muDoubleComplex*       C,
                                                      mublas_int             ldc,
                                                      mublas_stride          stride_C,
                                                      mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    symm performs one of the matrix-matrix operations:

    C := alpha*A*B + beta*C if side == MUBLAS_SIDE_LEFT,
    C := alpha*B*A + beta*C if side == MUBLAS_SIDE_RIGHT,

    where alpha and beta are scalars, B and C are m by n matrices, and
    A is a symmetric matrix stored as either upper or lower.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side  [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:      C := alpha*A*B + beta*C
            MUBLAS_SIDE_RIGHT:     C := alpha*B*A + beta*C

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B and C. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B and C. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A and B are not referenced.

    @param[in]
    A       pointer storing matrix A on the GPU.
            A is m by m if side == MUBLAS_SIDE_LEFT
            A is n by n if side == MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            otherwise lda >= max( 1, n ).

    @param[in]
    B       pointer storing matrix B on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B. ldb >= max( 1, m )

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, m )

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsymm(mublasHandle_t   handle,
                                       mublasSideMode_t side,
                                       mublasFillMode_t uplo,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const float*     alpha,
                                       const float*     A,
                                       mublas_int       lda,
                                       const float*     B,
                                       mublas_int       ldb,
                                       const float*     beta,
                                       float*           C,
                                       mublas_int       ldc);

MUBLAS_EXPORT mublasStatus mublasDsymm(mublasHandle_t   handle,
                                       mublasSideMode_t side,
                                       mublasFillMode_t uplo,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const double*    alpha,
                                       const double*    A,
                                       mublas_int       lda,
                                       const double*    B,
                                       mublas_int       ldb,
                                       const double*    beta,
                                       double*          C,
                                       mublas_int       ldc);

MUBLAS_EXPORT mublasStatus mublasCsymm(mublasHandle_t   handle,
                                       mublasSideMode_t side,
                                       mublasFillMode_t uplo,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const muComplex* alpha,
                                       const muComplex* A,
                                       mublas_int       lda,
                                       const muComplex* B,
                                       mublas_int       ldb,
                                       const muComplex* beta,
                                       muComplex*       C,
                                       mublas_int       ldc);

MUBLAS_EXPORT mublasStatus mublasZsymm(mublasHandle_t         handle,
                                       mublasSideMode_t       side,
                                       mublasFillMode_t       uplo,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* B,
                                       mublas_int             ldb,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       C,
                                       mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    symm_batched performs a batch of the matrix-matrix operations:

    C_i := alpha*A_i*B_i + beta*C_i if side == MUBLAS_SIDE_LEFT,
    C_i := alpha*B_i*A_i + beta*C_i if side == MUBLAS_SIDE_RIGHT,

    where alpha and beta are scalars, B_i and C_i are m by n matrices, and
    A_i is a symmetric matrix stored as either upper or lower.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side  [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:      C_i := alpha*A_i*B_i + beta*C_i
            MUBLAS_SIDE_RIGHT:     C_i := alpha*B_i*A_i + beta*C_i

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i and C_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i and C_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i and B_i are not referenced.

    @param[in]
    A       device array of device pointers storing each matrix A_i on the GPU.
            A_i is m by m if side == MUBLAS_SIDE_LEFT
            A_i is n by n if side == MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            otherwise lda >= max( 1, n ).

    @param[in]
    B       device array of device pointers storing each matrix B_i on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i. ldb >= max( 1, m )

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C_i need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.
            Matrix dimension is m by n

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C_i. ldc >= max( 1, m )

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsymmBatched(mublasHandle_t     handle,
                                              mublasSideMode_t   side,
                                              mublasFillMode_t   uplo,
                                              mublas_int         m,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float* const B[],
                                              mublas_int         ldb,
                                              const float*       beta,
                                              float* const       C[],
                                              mublas_int         ldc,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsymmBatched(mublasHandle_t      handle,
                                              mublasSideMode_t    side,
                                              mublasFillMode_t    uplo,
                                              mublas_int          m,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double* const B[],
                                              mublas_int          ldb,
                                              const double*       beta,
                                              double* const       C[],
                                              mublas_int          ldc,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsymmBatched(mublasHandle_t         handle,
                                              mublasSideMode_t       side,
                                              mublasFillMode_t       uplo,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const B[],
                                              mublas_int             ldb,
                                              const muComplex*       beta,
                                              muComplex* const       C[],
                                              mublas_int             ldc,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsymmBatched(mublasHandle_t               handle,
                                              mublasSideMode_t             side,
                                              mublasFillMode_t             uplo,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const B[],
                                              mublas_int                   ldb,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       C[],
                                              mublas_int                   ldc,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    symm_strided_batched performs a batch of the matrix-matrix operations:

    C_i := alpha*A_i*B_i + beta*C_i if side == MUBLAS_SIDE_LEFT,
    C_i := alpha*B_i*A_i + beta*C_i if side == MUBLAS_SIDE_RIGHT,

    where alpha and beta are scalars, B_i and C_i are m by n matrices, and
    A_i is a symmetric matrix stored as either upper or lower.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side  [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:      C_i := alpha*A_i*B_i + beta*C_i
            MUBLAS_SIDE_RIGHT:     C_i := alpha*B_i*A_i + beta*C_i

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  A_i is a  lower triangular matrix

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i and C_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i and C_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i and B_i are not referenced.

    @param[in]
    A       device pointer to first matrix A_1
            A_i is m by m if side == MUBLAS_SIDE_LEFT
            A_i is n by n if side == MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            otherwise lda >= max( 1, n ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    B       device pointer to first matrix B_1 of dimension (ldb, n) on the GPU.

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i. ldb >= max( 1, m )

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)
    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C        device pointer to first matrix C_1 of dimension (ldc, n) on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, m ).

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsymmStridedBatched(mublasHandle_t   handle,
                                                     mublasSideMode_t side,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const float*     alpha,
                                                     const float*     A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const float*     B,
                                                     mublas_int       ldb,
                                                     mublas_stride    stride_B,
                                                     const float*     beta,
                                                     float*           C,
                                                     mublas_int       ldc,
                                                     mublas_stride    stride_C,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDsymmStridedBatched(mublasHandle_t   handle,
                                                     mublasSideMode_t side,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const double*    alpha,
                                                     const double*    A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const double*    B,
                                                     mublas_int       ldb,
                                                     mublas_stride    stride_B,
                                                     const double*    beta,
                                                     double*          C,
                                                     mublas_int       ldc,
                                                     mublas_stride    stride_C,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCsymmStridedBatched(mublasHandle_t   handle,
                                                     mublasSideMode_t side,
                                                     mublasFillMode_t uplo,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const muComplex* alpha,
                                                     const muComplex* A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const muComplex* B,
                                                     mublas_int       ldb,
                                                     mublas_stride    stride_B,
                                                     const muComplex* beta,
                                                     muComplex*       C,
                                                     mublas_int       ldc,
                                                     mublas_stride    stride_C,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZsymmStridedBatched(mublasHandle_t         handle,
                                                     mublasSideMode_t       side,
                                                     mublasFillMode_t       uplo,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* B,
                                                     mublas_int             ldb,
                                                     mublas_stride          stride_B,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       C,
                                                     mublas_int             ldc,
                                                     mublas_stride          stride_C,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syrk performs one of the matrix-matrix operations for a symmetric rank-k update

    C := alpha*op( A )*op( A )^T + beta*C

    where  alpha and beta are scalars, op(A) is an n by k matrix, and
    C is a symmetric n x n matrix stored as either upper or lower.

        op( A ) = A, and A is n by k if transA == MUBLAS_OP_N
        op( A ) = A^T and A is k by n if transA == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C is a  lower triangular matrix

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_T:           op(A) = A^T
            MUBLAS_OP_N:                op(A) = A
            MUBLAS_OP_C: op(A) = A^T

            MUBLAS_OP_C is not supported for complex types, see cherk
            and zherk.

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       pointer storing matrix A on the GPU.
            Martrix dimension is ( lda, k ) when if transA = MUBLAS_OP_N, otherwise (lda, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if transA = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrk(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const float*      alpha,
                                       const float*      A,
                                       mublas_int        lda,
                                       const float*      beta,
                                       float*            C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasDsyrk(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const double*     alpha,
                                       const double*     A,
                                       mublas_int        lda,
                                       const double*     beta,
                                       double*           C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasCsyrk(mublasHandle_t    handle,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const muComplex*  alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       const muComplex*  beta,
                                       muComplex*        C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZsyrk(mublasHandle_t         handle,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublas_int             n,
                                       mublas_int             k,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       C,
                                       mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syrk_batched performs a batch of the matrix-matrix operations for a symmetric rank-k update

    C_i := alpha*op( A_i )*op( A_i )^T + beta*C_i

    where  alpha and beta are scalars, op(A_i) is an n by k matrix, and
    C_i is a symmetric n x n matrix stored as either upper or lower.

        op( A_i ) = A_i, and A_i is n by k if transA == MUBLAS_OP_N
        op( A_i ) = A_i^T and A_i is k by n if transA == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_T:           op(A) = A^T
            MUBLAS_OP_N:                op(A) = A
            MUBLAS_OP_C: op(A) = A^T

            MUBLAS_OP_C is not supported for complex types, see cherk
            and zherk.

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       device array of device pointers storing each matrix_i A of dimension (lda, k)
            when transA is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if transA = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrkBatched(mublasHandle_t     handle,
                                              mublasFillMode_t   uplo,
                                              mublasOperation_t  transA,
                                              mublas_int         n,
                                              mublas_int         k,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float*       beta,
                                              float* const       C[],
                                              mublas_int         ldc,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyrkBatched(mublasHandle_t      handle,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublas_int          n,
                                              mublas_int          k,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double*       beta,
                                              double* const       C[],
                                              mublas_int          ldc,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyrkBatched(mublasHandle_t         handle,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      transA,
                                              mublas_int             n,
                                              mublas_int             k,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex*       beta,
                                              muComplex* const       C[],
                                              mublas_int             ldc,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyrkBatched(mublasHandle_t               handle,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            transA,
                                              mublas_int                   n,
                                              mublas_int                   k,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       C[],
                                              mublas_int                   ldc,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syrk_strided_batched performs a batch of the matrix-matrix operations for a symmetric rank-k update

    C_i := alpha*op( A_i )*op( A_i )^T + beta*C_i

    where  alpha and beta are scalars, op(A_i) is an n by k matrix, and
    C_i is a symmetric n x n matrix stored as either upper or lower.

        op( A_i ) = A_i, and A_i is n by k if transA == MUBLAS_OP_N
        op( A_i ) = A_i^T and A_i is k by n if transA == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    transA  [mublasOperation_t]
            MUBLAS_OP_T:           op(A) = A^T
            MUBLAS_OP_N:                op(A) = A
            MUBLAS_OP_C: op(A) = A^T

            MUBLAS_OP_C is not supported for complex types, see cherk
            and zherk.

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_1 on the GPU of dimension (lda, k)
            when transA is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if transA = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       Device pointer to the first matrix C_1 on the GPU. on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrkStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const float*      alpha,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const float*      beta,
                                                     float*            C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_C,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyrkStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const double*     alpha,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const double*     beta,
                                                     double*           C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_C,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyrkStridedBatched(mublasHandle_t    handle,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const muComplex*  alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const muComplex*  beta,
                                                     muComplex*        C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_C,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyrkStridedBatched(mublasHandle_t         handle,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublas_int             n,
                                                     mublas_int             k,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       C,
                                                     mublas_int             ldc,
                                                     mublas_stride          stride_C,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syr2k performs one of the matrix-matrix operations for a symmetric rank-2k update

    C := alpha*(op( A )*op( B )^T + op( B )*op( A )^T) + beta*C

    where  alpha and beta are scalars, op(A) and op(B) are n by k matrix, and
    C is a symmetric n x n matrix stored as either upper or lower.

        op( A ) = A, op( B ) = B, and A and B are n by k if trans == MUBLAS_OP_N
        op( A ) = A^T, op( B ) = B^T,  and A and B are k by n if trans == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_T:      op( A ) = A^T, op( B ) = B^T
            MUBLAS_OP_N:           op( A ) = A, op( B ) = B

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A) and op(B). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       pointer storing matrix A on the GPU.
            Martrix dimension is ( lda, k ) when if trans = MUBLAS_OP_N, otherwise (lda, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).
    @param[in]
    B       pointer storing matrix B on the GPU.
            Martrix dimension is ( ldb, k ) when if trans = MUBLAS_OP_N, otherwise (ldb, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).
    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyr2k(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const float*      alpha,
                                        const float*      A,
                                        mublas_int        lda,
                                        const float*      B,
                                        mublas_int        ldb,
                                        const float*      beta,
                                        float*            C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasDsyr2k(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const double*     alpha,
                                        const double*     A,
                                        mublas_int        lda,
                                        const double*     B,
                                        mublas_int        ldb,
                                        const double*     beta,
                                        double*           C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasCsyr2k(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const muComplex*  alpha,
                                        const muComplex*  A,
                                        mublas_int        lda,
                                        const muComplex*  B,
                                        mublas_int        ldb,
                                        const muComplex*  beta,
                                        muComplex*        C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZsyr2k(mublasHandle_t         handle,
                                        mublasFillMode_t       uplo,
                                        mublasOperation_t      trans,
                                        mublas_int             n,
                                        mublas_int             k,
                                        const muDoubleComplex* alpha,
                                        const muDoubleComplex* A,
                                        mublas_int             lda,
                                        const muDoubleComplex* B,
                                        mublas_int             ldb,
                                        const muDoubleComplex* beta,
                                        muDoubleComplex*       C,
                                        mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syr2k_batched performs a batch of the matrix-matrix operations for a symmetric rank-2k update

    C_i := alpha*(op( A_i )*op( B_i )^T + op( B_i )*op( A_i )^T) + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrix, and
    C_i is a symmetric n x n matrix stored as either upper or lower.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^T, op( B_i ) = B_i^T,  and A_i and B_i are k by n if trans == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_T:      op( A_i ) = A_i^T, op( B_i ) = B_i^T
            MUBLAS_OP_N:           op( A_i ) = A_i, op( B_i ) = B_i

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       device array of device pointers storing each matrix_i A of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).
    @param[in]
    B       device array of device pointers storing each matrix_i B of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)
    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).
    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyr2kBatched(mublasHandle_t     handle,
                                               mublasFillMode_t   uplo,
                                               mublasOperation_t  trans,
                                               mublas_int         n,
                                               mublas_int         k,
                                               const float*       alpha,
                                               const float* const A[],
                                               mublas_int         lda,
                                               const float* const B[],
                                               mublas_int         ldb,
                                               const float*       beta,
                                               float* const       C[],
                                               mublas_int         ldc,
                                               mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyr2kBatched(mublasHandle_t      handle,
                                               mublasFillMode_t    uplo,
                                               mublasOperation_t   trans,
                                               mublas_int          n,
                                               mublas_int          k,
                                               const double*       alpha,
                                               const double* const A[],
                                               mublas_int          lda,
                                               const double* const B[],
                                               mublas_int          ldb,
                                               const double*       beta,
                                               double* const       C[],
                                               mublas_int          ldc,
                                               mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyr2kBatched(mublasHandle_t         handle,
                                               mublasFillMode_t       uplo,
                                               mublasOperation_t      trans,
                                               mublas_int             n,
                                               mublas_int             k,
                                               const muComplex*       alpha,
                                               const muComplex* const A[],
                                               mublas_int             lda,
                                               const muComplex* const B[],
                                               mublas_int             ldb,
                                               const muComplex*       beta,
                                               muComplex* const       C[],
                                               mublas_int             ldc,
                                               mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyr2kBatched(mublasHandle_t               handle,
                                               mublasFillMode_t             uplo,
                                               mublasOperation_t            trans,
                                               mublas_int                   n,
                                               mublas_int                   k,
                                               const muDoubleComplex*       alpha,
                                               const muDoubleComplex* const A[],
                                               mublas_int                   lda,
                                               const muDoubleComplex* const B[],
                                               mublas_int                   ldb,
                                               const muDoubleComplex*       beta,
                                               muDoubleComplex* const       C[],
                                               mublas_int                   ldc,
                                               mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syr2k_strided_batched performs a batch of the matrix-matrix operations for a symmetric rank-2k update

    C_i := alpha*(op( A_i )*op( B_i )^T + op( B_i )*op( A_i )^T) + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrix, and
    C_i is a symmetric n x n matrix stored as either upper or lower.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^T, op( B_i ) = B_i^T,  and A_i and B_i are k by n if trans == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_T:      op( A_i ) = A_i^T, op( B_i ) = B_i^T
            MUBLAS_OP_N:           op( A_i ) = A_i, op( B_i ) = B_i

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_1 on the GPU of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    B       Device pointer to the first matrix B_1 on the GPU of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       Device pointer to the first matrix C_1 on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyr2kStridedBatched(mublasHandle_t    handle,
                                                      mublasFillMode_t  uplo,
                                                      mublasOperation_t trans,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const float*      alpha,
                                                      const float*      A,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_A,
                                                      const float*      B,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_B,
                                                      const float*      beta,
                                                      float*            C,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_C,
                                                      mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyr2k_strided_batched(mublasHandle_t    handle,
                                                        mublasFillMode_t  uplo,
                                                        mublasOperation_t trans,
                                                        mublas_int        n,
                                                        mublas_int        k,
                                                        const double*     alpha,
                                                        const double*     A,
                                                        mublas_int        lda,
                                                        mublas_stride     stride_A,
                                                        const double*     B,
                                                        mublas_int        ldb,
                                                        mublas_stride     stride_B,
                                                        const double*     beta,
                                                        double*           C,
                                                        mublas_int        ldc,
                                                        mublas_stride     stride_C,
                                                        mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyr2kStridedBatched(mublasHandle_t    handle,
                                                      mublasFillMode_t  uplo,
                                                      mublasOperation_t trans,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const muComplex*  alpha,
                                                      const muComplex*  A,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_A,
                                                      const muComplex*  B,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_B,
                                                      const muComplex*  beta,
                                                      muComplex*        C,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_C,
                                                      mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyr2kStridedBatched(mublasHandle_t         handle,
                                                      mublasFillMode_t       uplo,
                                                      mublasOperation_t      trans,
                                                      mublas_int             n,
                                                      mublas_int             k,
                                                      const muDoubleComplex* alpha,
                                                      const muDoubleComplex* A,
                                                      mublas_int             lda,
                                                      mublas_stride          stride_A,
                                                      const muDoubleComplex* B,
                                                      mublas_int             ldb,
                                                      mublas_stride          stride_B,
                                                      const muDoubleComplex* beta,
                                                      muDoubleComplex*       C,
                                                      mublas_int             ldc,
                                                      mublas_stride          stride_C,
                                                      mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syrkx performs one of the matrix-matrix operations for a symmetric rank-k update

    C := alpha*op( A )*op( B )^T + beta*C

    where  alpha and beta are scalars, op(A) and op(B) are n by k matrix, and
    C is a symmetric n x n matrix stored as either upper or lower.
    This routine should only be used when the caller can guarantee that the result of op( A )*op( B )^T will be symmetric.

        op( A ) = A, op( B ) = B, and A and B are n by k if trans == MUBLAS_OP_N
        op( A ) = A^T, op( B ) = B^T,  and A and B are k by n if trans == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_T:      op( A ) = A^T, op( B ) = B^T
            MUBLAS_OP_N:           op( A ) = A, op( B ) = B

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A) and op(B). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       pointer storing matrix A on the GPU.
            Martrix dimension is ( lda, k ) when if trans = MUBLAS_OP_N, otherwise (lda, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    B       pointer storing matrix B on the GPU.
            Martrix dimension is ( ldb, k ) when if trans = MUBLAS_OP_N, otherwise (ldb, n)
            only the upper/lower triangular part is accessed.

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       pointer storing matrix C on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrkx(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const float*      alpha,
                                        const float*      A,
                                        mublas_int        lda,
                                        const float*      B,
                                        mublas_int        ldb,
                                        const float*      beta,
                                        float*            C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasDsyrkx(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const double*     alpha,
                                        const double*     A,
                                        mublas_int        lda,
                                        const double*     B,
                                        mublas_int        ldb,
                                        const double*     beta,
                                        double*           C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasCsyrkx(mublasHandle_t    handle,
                                        mublasFillMode_t  uplo,
                                        mublasOperation_t trans,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const muComplex*  alpha,
                                        const muComplex*  A,
                                        mublas_int        lda,
                                        const muComplex*  B,
                                        mublas_int        ldb,
                                        const muComplex*  beta,
                                        muComplex*        C,
                                        mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZsyrkx(mublasHandle_t         handle,
                                        mublasFillMode_t       uplo,
                                        mublasOperation_t      trans,
                                        mublas_int             n,
                                        mublas_int             k,
                                        const muDoubleComplex* alpha,
                                        const muDoubleComplex* A,
                                        mublas_int             lda,
                                        const muDoubleComplex* B,
                                        mublas_int             ldb,
                                        const muDoubleComplex* beta,
                                        muDoubleComplex*       C,
                                        mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syrkx_batched performs a batch of the matrix-matrix operations for a symmetric rank-k update

    C_i := alpha*op( A_i )*op( B_i )^T + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrix, and
    C_i is a symmetric n x n matrix stored as either upper or lower.
    This routine should only be used when the caller can guarantee that the result of op( A_i )*op( B_i )^T will be symmetric.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^T, op( B_i ) = B_i^T,  and A_i and B_i are k by n if trans == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_T:      op( A_i ) = A_i^T, op( B_i ) = B_i^T
            MUBLAS_OP_N:           op( A_i ) = A_i, op( B_i ) = B_i

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       device array of device pointers storing each matrix_i A of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    B       device array of device pointers storing each matrix_i B of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       device array of device pointers storing each matrix C_i on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[in]
    batch_count [mublas_int]
            number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrkxBatched(mublasHandle_t     handle,
                                               mublasFillMode_t   uplo,
                                               mublasOperation_t  trans,
                                               mublas_int         n,
                                               mublas_int         k,
                                               const float*       alpha,
                                               const float* const A[],
                                               mublas_int         lda,
                                               const float* const B[],
                                               mublas_int         ldb,
                                               const float*       beta,
                                               float* const       C[],
                                               mublas_int         ldc,
                                               mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyrkxBatched(mublasHandle_t      handle,
                                               mublasFillMode_t    uplo,
                                               mublasOperation_t   trans,
                                               mublas_int          n,
                                               mublas_int          k,
                                               const double*       alpha,
                                               const double* const A[],
                                               mublas_int          lda,
                                               const double* const B[],
                                               mublas_int          ldb,
                                               const double*       beta,
                                               double* const       C[],
                                               mublas_int          ldc,
                                               mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyrkxBatched(mublasHandle_t         handle,
                                               mublasFillMode_t       uplo,
                                               mublasOperation_t      trans,
                                               mublas_int             n,
                                               mublas_int             k,
                                               const muComplex*       alpha,
                                               const muComplex* const A[],
                                               mublas_int             lda,
                                               const muComplex* const B[],
                                               mublas_int             ldb,
                                               const muComplex*       beta,
                                               muComplex* const       C[],
                                               mublas_int             ldc,
                                               mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyrkxBatched(mublasHandle_t               handle,
                                               mublasFillMode_t             uplo,
                                               mublasOperation_t            trans,
                                               mublas_int                   n,
                                               mublas_int                   k,
                                               const muDoubleComplex*       alpha,
                                               const muDoubleComplex* const A[],
                                               mublas_int                   lda,
                                               const muDoubleComplex* const B[],
                                               mublas_int                   ldb,
                                               const muDoubleComplex*       beta,
                                               muDoubleComplex* const       C[],
                                               mublas_int                   ldc,
                                               mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    syrkx_strided_batched performs a batch of the matrix-matrix operations for a symmetric rank-k update

    C_i := alpha*op( A_i )*op( B_i )^T + beta*C_i

    where  alpha and beta are scalars, op(A_i) and op(B_i) are n by k matrix, and
    C_i is a symmetric n x n matrix stored as either upper or lower.
    This routine should only be used when the caller can guarantee that the result of op( A_i )*op( B_i )^T will be symmetric.

        op( A_i ) = A_i, op( B_i ) = B_i, and A_i and B_i are n by k if trans == MUBLAS_OP_N
        op( A_i ) = A_i^T, op( B_i ) = B_i^T,  and A_i and B_i are k by n if trans == MUBLAS_OP_T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  C_i is an upper triangular matrix
            MUBLAS_FILL_MODE_LOWER:  C_i is a  lower triangular matrix

    @param[in]
    trans  [mublasOperation_t]
            MUBLAS_OP_T:      op( A_i ) = A_i^T, op( B_i ) = B_i^T
            MUBLAS_OP_N:           op( A_i ) = A_i, op( B_i ) = B_i

    @param[in]
    n       [mublas_int]
            n specifies the number of rows and columns of C_i. n >= 0.

    @param[in]
    k       [mublas_int]
            k specifies the number of columns of op(A). k >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and A need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_1 on the GPU of dimension (lda, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (lda, n)

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A_i.
            if trans = MUBLAS_OP_N,  lda >= max( 1, n ),
            otherwise lda >= max( 1, k ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    B       Device pointer to the first matrix B_1 on the GPU of dimension (ldb, k)
            when trans is MUBLAS_OP_N, otherwise of dimension (ldb, n)

    @param[in]
    ldb     [mublas_int]
            ldb specifies the first dimension of B_i.
            if trans = MUBLAS_OP_N,  ldb >= max( 1, n ),
            otherwise ldb >= max( 1, k ).

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)

    @param[in]
    beta
            beta specifies the scalar beta. When beta is
            zero then C need not be set before entry.

    @param[in]
    C       Device pointer to the first matrix C_1 on the GPU.

    @param[in]
    ldc    [mublas_int]
           ldc specifies the first dimension of C. ldc >= max( 1, n ).

    @param[inout]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSsyrkxStridedBatched(mublasHandle_t    handle,
                                                      mublasFillMode_t  uplo,
                                                      mublasOperation_t trans,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const float*      alpha,
                                                      const float*      A,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_A,
                                                      const float*      B,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_B,
                                                      const float*      beta,
                                                      float*            C,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_C,
                                                      mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDsyrkxStridedBatched(mublasHandle_t    handle,
                                                      mublasFillMode_t  uplo,
                                                      mublasOperation_t trans,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const double*     alpha,
                                                      const double*     A,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_A,
                                                      const double*     B,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_B,
                                                      const double*     beta,
                                                      double*           C,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_C,
                                                      mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCsyrkxStridedBatched(mublasHandle_t    handle,
                                                      mublasFillMode_t  uplo,
                                                      mublasOperation_t trans,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const muComplex*  alpha,
                                                      const muComplex*  A,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_A,
                                                      const muComplex*  B,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_B,
                                                      const muComplex*  beta,
                                                      muComplex*        C,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_C,
                                                      mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZsyrkxStridedBatched(mublasHandle_t         handle,
                                                      mublasFillMode_t       uplo,
                                                      mublasOperation_t      trans,
                                                      mublas_int             n,
                                                      mublas_int             k,
                                                      const muDoubleComplex* alpha,
                                                      const muDoubleComplex* A,
                                                      mublas_int             lda,
                                                      mublas_stride          stride_A,
                                                      const muDoubleComplex* B,
                                                      mublas_int             ldb,
                                                      mublas_stride          stride_B,
                                                      const muDoubleComplex* beta,
                                                      muDoubleComplex*       C,
                                                      mublas_int             ldc,
                                                      mublas_stride          stride_C,
                                                      mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trmm performs one of the matrix-matrix operations

    B := alpha*op( A )*B,   or   B := alpha*B*op( A )

    where  alpha  is a scalar,  B  is an m by n matrix,  A  is a unit, or
    non-unit,  upper or lower triangular matrix  and  op( A )  is one  of

        op( A ) = A   or   op( A ) = A^T   or   op( A ) = A^H.

    When uplo == MUBLAS_FILL_MODE_UPPER the  leading  k by k
    upper triangular part of the array  A must contain the upper
    triangular matrix and the strictly lower triangular part of
    A is not referenced. Here k is m when side == MUBLAS_SIDE_LEFT
    and is n when side == MUBLAS_SIDE_RIGHT.

    When uplo == MUBLAS_FILL_MODE_LOWER the  leading  k by k
    lower triangular part of the array  A must contain the lower
    triangular matrix  and the strictly upper triangular part of
    A is not referenced. Here k is m when  side == MUBLAS_SIDE_LEFT
    and is n when side == MUBLAS_SIDE_RIGHT.

    Note that when  diag == MUBLAS_DIAG_UNIT  the diagonal elements of
    A  are not referenced either,  but are assumed to be  unity.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            Specifies whether op(A) multiplies B from the left or right as follows:
            MUBLAS_SIDE_LEFT:       B := alpha*op( A )*B.
            MUBLAS_SIDE_RIGHT:      B := alpha*B*op( A ).

    @param[in]
    uplo    [mublasFillMode_t]
            Specifies whether the matrix A is an upper or lower triangular matrix as follows:
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            Specifies the form of op(A) to be used in the matrix multiplication as follows:
            MUBLAS_OP_N:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.

    @param[in]
    diag    [mublasDiagType_t]
            Specifies whether or not A is unit triangular as follows:
            MUBLAS_DIAG_UNIT:      A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and B need not be set before
            entry.

    @param[in]
    A       Device pointer to matrix A on the GPU.
            A has dimension ( lda, k ), where k is m
            when  side == MUBLAS_SIDE_LEFT  and
            is  n  when  side == MUBLAS_SIDE_RIGHT.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side == MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side == MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[inout]
    B       Device pointer to the first matrix B_0 on the GPU.
            On entry,  the leading  m by n part of the array  B must
           contain the matrix  B,  and  on exit  is overwritten  by the
           transformed matrix.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B. ldb >= max( 1, m ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmm(mublasHandle_t    handle,
                                       mublasSideMode_t  side,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const float*      alpha,
                                       const float*      A,
                                       mublas_int        lda,
                                       float*            B,
                                       mublas_int        ldb);

MUBLAS_EXPORT mublasStatus mublasDtrmm(mublasHandle_t    handle,
                                       mublasSideMode_t  side,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const double*     alpha,
                                       const double*     A,
                                       mublas_int        lda,
                                       double*           B,
                                       mublas_int        ldb);

MUBLAS_EXPORT mublasStatus mublasCtrmm(mublasHandle_t    handle,
                                       mublasSideMode_t  side,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const muComplex*  alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       muComplex*        B,
                                       mublas_int        ldb);

MUBLAS_EXPORT mublasStatus mublasZtrmm(mublasHandle_t         handle,
                                       mublasSideMode_t       side,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublasDiagType_t       diag,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       muDoubleComplex*       B,
                                       mublas_int             ldb);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trmm_batched performs one of the batched matrix-matrix operations

    B_i := alpha*op( A_i )*B_i,   or   B_i := alpha*B_i*op( A_i )  for i = 0, 1, ... batch_count -1

    where  alpha  is a scalar,  B_i  is an m by n matrix,  A_i  is a unit, or
    non-unit,  upper or lower triangular matrix  and  op( A_i )  is one  of

        op( A_i ) = A_i   or   op( A_i ) = A_i^T   or   op( A_i ) = A_i^H.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            Specifies whether op(A_i) multiplies B_i from the left or right as follows:
            MUBLAS_SIDE_LEFT:       B_i := alpha*op( A_i )*B_i.
            MUBLAS_SIDE_RIGHT:      B_i := alpha*B_i*op( A_i ).

    @param[in]
    uplo    [mublasFillMode_t]
            Specifies whether the matrix A is an upper or lower triangular matrix as follows:
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            Specifies the form of op(A_i) to be used in the matrix multiplication as follows:
            MUBLAS_OP_N:    op(A_i) = A_i.
            MUBLAS_OP_T:      op(A_i) = A_i^T.
            MUBLAS_OP_C:  op(A_i) = A_i^H.

    @param[in]
    diag    [mublasDiagType_t]
            Specifies whether or not A_i is unit triangular as follows:
            MUBLAS_DIAG_UNIT:      A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i is not referenced and B_i need not be set before
            entry.

    @param[in]
    A       Device array of device pointers storing each matrix A_i on the GPU.
            Each A_i is of dimension ( lda, k ), where k is m
            when  side == MUBLAS_SIDE_LEFT  and
            is  n  when  side == MUBLAS_SIDE_RIGHT.

        When uplo == MUBLAS_FILL_MODE_UPPER the  leading  k by k
        upper triangular part of the array  A must contain the upper
        triangular matrix  and the strictly lower triangular part of
        A is not referenced.

        When uplo == MUBLAS_FILL_MODE_LOWER the  leading  k by k
        lower triangular part of the array  A must contain the lower
        triangular matrix  and the strictly upper triangular part of
        A is not referenced.

        Note that when  diag == MUBLAS_DIAG_UNIT  the diagonal elements of
        A_i  are not referenced either,  but are assumed to be  unity.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side == MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side == MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[inout]
    B       device array of device pointers storing each matrix B_i on the GPU.
            On entry,  the leading  m by n part of the array  B_i must
           contain the matrix  B_i,  and  on exit  is overwritten  by the
           transformed matrix.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B_i. ldb >= max( 1, m ).

    @param[in]
    batch_count [mublas_int]
                number of instances i in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmmBatched(mublasHandle_t     handle,
                                              mublasSideMode_t   side,
                                              mublasFillMode_t   uplo,
                                              mublasOperation_t  transA,
                                              mublasDiagType_t   diag,
                                              mublas_int         m,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              float* const       B[],
                                              mublas_int         ldb,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrmmBatched(mublasHandle_t      handle,
                                              mublasSideMode_t    side,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublasDiagType_t    diag,
                                              mublas_int          m,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              double* const       B[],
                                              mublas_int          ldb,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrmmBatched(mublasHandle_t         handle,
                                              mublasSideMode_t       side,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      transA,
                                              mublasDiagType_t       diag,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              muComplex* const       B[],
                                              mublas_int             ldb,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrmmBatched(mublasHandle_t               handle,
                                              mublasSideMode_t             side,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            transA,
                                              mublasDiagType_t             diag,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              muDoubleComplex* const       B[],
                                              mublas_int                   ldb,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trmm_strided_batched performs one of the strided_batched matrix-matrix operations

    B_i := alpha*op( A_i )*B_i,   or   B_i := alpha*B_i*op( A_i )  for i = 0, 1, ... batch_count -1

    where  alpha  is a scalar,  B_i  is an m by n matrix,  A_i  is a unit, or
    non-unit,  upper or lower triangular matrix  and  op( A_i )  is one  of

        op( A_i ) = A_i   or   op( A_i ) = A_i^T   or   op( A_i ) = A_i^H.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            Specifies whether op(A_i) multiplies B_i from the left or right as follows:
            MUBLAS_SIDE_LEFT:       B_i := alpha*op( A_i )*B_i.
            MUBLAS_SIDE_RIGHT:      B_i := alpha*B_i*op( A_i ).

    @param[in]
    uplo    [mublasFillMode_t]
            Specifies whether the matrix A is an upper or lower triangular matrix as follows:
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            Specifies the form of op(A_i) to be used in the matrix multiplication as follows:
            MUBLAS_OP_N:    op(A_i) = A_i.
            MUBLAS_OP_T:      op(A_i) = A_i^T.
            MUBLAS_OP_C:  op(A_i) = A_i^H.

    @param[in]
    diag    [mublasDiagType_t]
            Specifies whether or not A_i is unit triangular as follows:
            MUBLAS_DIAG_UNIT:      A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i is not referenced and B_i need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_0 on the GPU.
            Each A_i is of dimension ( lda, k ), where k is m
            when  side == MUBLAS_SIDE_LEFT  and
            is  n  when  side == MUBLAS_SIDE_RIGHT.

        When uplo == MUBLAS_FILL_MODE_UPPER the  leading  k by k
        upper triangular part of the array  A must contain the upper
        triangular matrix  and the strictly lower triangular part of
        A is not referenced.

        When uplo == MUBLAS_FILL_MODE_LOWER the  leading  k by k
        lower triangular part of the array  A must contain the lower
        triangular matrix  and the strictly upper triangular part of
        A is not referenced.

        Note that when  diag == MUBLAS_DIAG_UNIT  the diagonal elements of
        A_i  are not referenced either,  but are assumed to be  unity.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side == MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side == MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[inout]
    B       Device pointer to the first matrix B_0 on the GPU.
            On entry,  the leading  m by n part of the array  B_i must
           contain the matrix  B_i,  and  on exit  is overwritten  by the
           transformed matrix.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B_i. ldb >= max( 1, m ).

           @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances i in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmmStridedBatched(mublasHandle_t    handle,
                                                     mublasSideMode_t  side,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const float*      alpha,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     float*            B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_B,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrmmStridedBatched(mublasHandle_t    handle,
                                                     mublasSideMode_t  side,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const double*     alpha,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     double*           B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_B,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrmmStridedBatched(mublasHandle_t    handle,
                                                     mublasSideMode_t  side,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const muComplex*  alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     muComplex*        B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_B,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrmmStridedBatched(mublasHandle_t         handle,
                                                     mublasSideMode_t       side,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublasDiagType_t       diag,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     muDoubleComplex*       B,
                                                     mublas_int             ldb,
                                                     mublas_stride          stride_B,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trmm_outofplace performs one of the matrix-matrix operations

    C := alpha*op( A )*B,   or   C := alpha*B*op( A )

    where  alpha  is a scalar,  B and C are m by n matrices,  A  is a unit, or
    non-unit,  upper or lower triangular matrix  and  op( A )  is one  of

        op( A ) = A   or   op( A ) = A^T   or   op( A ) = A^H.

    Note that trmm_outofplace can provide in-place functionality in the same way as trmm
    by passing in the same address for both matrices B and C.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            Specifies whether op(A) multiplies B from the left or right as follows:
            MUBLAS_SIDE_LEFT:       C := alpha*op( A )*B.
            MUBLAS_SIDE_RIGHT:      C := alpha*B*op( A ).

    @param[in]
    uplo    [mublasFillMode_t]
            Specifies whether the matrix A is an upper or lower triangular matrix as follows:
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            Specifies the form of op(A) to be used in the matrix multiplication as follows:
            MUBLAS_OP_N:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.

    @param[in]
    diag    [mublasDiagType_t]
            Specifies whether or not A is unit triangular as follows:
            MUBLAS_DIAG_UNIT:      A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A is not referenced and B need not be set before
            entry.

    @param[in]
    A       Device pointer to matrix A on the GPU.
            A has dimension ( lda, k ), where k is m
            when  side == MUBLAS_SIDE_LEFT  and
            is  n  when  side == MUBLAS_SIDE_RIGHT.

        When uplo == MUBLAS_FILL_MODE_UPPER the  leading  k by k
        upper triangular part of the array  A must contain the upper
        triangular matrix  and the strictly lower triangular part of
        A is not referenced.

        When uplo == MUBLAS_FILL_MODE_LOWER the  leading  k by k
        lower triangular part of the array  A must contain the lower
        triangular matrix  and the strictly upper triangular part of
        A is not referenced.

        Note that when  diag == MUBLAS_DIAG_UNIT  the diagonal elements of
        A  are not referenced either,  but are assumed to be  unity.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side == MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side == MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in]
    B       Device pointer to the matrix B on the GPU.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B. ldb >= max( 1, m ).

    @param[out]
    C      Device pointer to the matrix C on the GPU.

    @param[in]
    ldc   [mublas_int]
          ldc specifies the first dimension of C. ldc >= max( 1, m).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmmOutofplace(mublasHandle_t    handle,
                                                 mublasSideMode_t  side,
                                                 mublasFillMode_t  uplo,
                                                 mublasOperation_t transA,
                                                 mublasDiagType_t  diag,
                                                 mublas_int        m,
                                                 mublas_int        n,
                                                 const float*      alpha,
                                                 const float*      A,
                                                 mublas_int        lda,
                                                 const float*      B,
                                                 mublas_int        ldb,
                                                 float*            C,
                                                 mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasDtrmmOutofplace(mublasHandle_t    handle,
                                                 mublasSideMode_t  side,
                                                 mublasFillMode_t  uplo,
                                                 mublasOperation_t transA,
                                                 mublasDiagType_t  diag,
                                                 mublas_int        m,
                                                 mublas_int        n,
                                                 const double*     alpha,
                                                 const double*     A,
                                                 mublas_int        lda,
                                                 const double*     B,
                                                 mublas_int        ldb,
                                                 double*           C,
                                                 mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasCtrmmOutofplace(mublasHandle_t    handle,
                                                 mublasSideMode_t  side,
                                                 mublasFillMode_t  uplo,
                                                 mublasOperation_t transA,
                                                 mublasDiagType_t  diag,
                                                 mublas_int        m,
                                                 mublas_int        n,
                                                 const muComplex*  alpha,
                                                 const muComplex*  A,
                                                 mublas_int        lda,
                                                 const muComplex*  B,
                                                 mublas_int        ldb,
                                                 muComplex*        C,
                                                 mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZtrmmOutofplace(mublasHandle_t         handle,
                                                 mublasSideMode_t       side,
                                                 mublasFillMode_t       uplo,
                                                 mublasOperation_t      transA,
                                                 mublasDiagType_t       diag,
                                                 mublas_int             m,
                                                 mublas_int             n,
                                                 const muDoubleComplex* alpha,
                                                 const muDoubleComplex* A,
                                                 mublas_int             lda,
                                                 const muDoubleComplex* B,
                                                 mublas_int             ldb,
                                                 muDoubleComplex*       C,
                                                 mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trmm_outofplace_batched performs one of the batched matrix-matrix operations

    C_i := alpha*op( A_i )*B_i,   or   C_i := alpha*B_i*op( A_i )  for i = 0, 1, ... batch_count -1

    where  alpha  is a scalar,  B_i  is an m by n matrix,  A_i  is a unit, or
    non-unit,  upper or lower triangular matrix  and  op( A_i )  is one  of

        op( A_i ) = A_i   or   op( A_i ) = A_i^T   or   op( A_i ) = A_i^H.

    Note that trmm_outofplace_batched can provide in-place functionality in the same way as trmm_batched
    by passing in the same address for both matrices B and C.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            Specifies whether op(A_i) multiplies B_i from the left or right as follows:
            MUBLAS_SIDE_LEFT:       C_i := alpha*op( A_i )*B_i.
            MUBLAS_SIDE_RIGHT:      C_i := alpha*B_i*op( A_i ).

    @param[in]
    uplo    [mublasFillMode_t]
            Specifies whether the matrix A is an upper or lower triangular matrix as follows:
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            Specifies the form of op(A_i) to be used in the matrix multiplication as follows:
            MUBLAS_OP_N:    op(A_i) = A_i.
            MUBLAS_OP_T:      op(A_i) = A_i^T.
            MUBLAS_OP_C:  op(A_i) = A_i^H.

    @param[in]
    diag    [mublasDiagType_t]
            Specifies whether or not A_i is unit triangular as follows:
            MUBLAS_DIAG_UNIT:      A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i is not referenced and B_i need not be set before
            entry.

    @param[in]
    A       Device array of device pointers storing each matrix A_i on the GPU.
            Each A_i is of dimension ( lda, k ), where k is m
            when  side == MUBLAS_SIDE_LEFT  and
            is  n  when  side == MUBLAS_SIDE_RIGHT.

        When uplo == MUBLAS_FILL_MODE_UPPER the  leading  k by k
        upper triangular part of the array  A must contain the upper
        triangular matrix  and the strictly lower triangular part of
        A is not referenced.

        When uplo == MUBLAS_FILL_MODE_LOWER the  leading  k by k
        lower triangular part of the array  A must contain the lower
        triangular matrix  and the strictly upper triangular part of
        A is not referenced.

        Note that when  diag == MUBLAS_DIAG_UNIT  the diagonal elements of
        A_i  are not referenced either,  but are assumed to be  unity.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side == MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side == MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in]
    B       device array of device pointers storing each matrix B_i on the GPU.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B_i. ldb >= max( 1, m ).

    @param[out]
    C      device array of device pointers storing each matrix C_i on the GPU.

    @param[in]
    ldc   [mublas_int]
          ldc specifies the first dimension of C. ldc >= max( 1, m).

    @param[in]
    batch_count [mublas_int]
                number of instances i in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmmOutofplaceBatched(mublasHandle_t     handle,
                                                        mublasSideMode_t   side,
                                                        mublasFillMode_t   uplo,
                                                        mublasOperation_t  transA,
                                                        mublasDiagType_t   diag,
                                                        mublas_int         m,
                                                        mublas_int         n,
                                                        const float*       alpha,
                                                        const float* const A[],
                                                        mublas_int         lda,
                                                        const float* const B[],
                                                        mublas_int         ldb,
                                                        float* const       C[],
                                                        mublas_int         ldc,
                                                        mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrmmOutofplaceBatched(mublasHandle_t      handle,
                                                        mublasSideMode_t    side,
                                                        mublasFillMode_t    uplo,
                                                        mublasOperation_t   transA,
                                                        mublasDiagType_t    diag,
                                                        mublas_int          m,
                                                        mublas_int          n,
                                                        const double*       alpha,
                                                        const double* const A[],
                                                        mublas_int          lda,
                                                        const double* const B[],
                                                        mublas_int          ldb,
                                                        double* const       C[],
                                                        mublas_int          ldc,
                                                        mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrmmOutofplaceBatched(mublasHandle_t         handle,
                                                        mublasSideMode_t       side,
                                                        mublasFillMode_t       uplo,
                                                        mublasOperation_t      transA,
                                                        mublasDiagType_t       diag,
                                                        mublas_int             m,
                                                        mublas_int             n,
                                                        const muComplex*       alpha,
                                                        const muComplex* const A[],
                                                        mublas_int             lda,
                                                        const muComplex* const B[],
                                                        mublas_int             ldb,
                                                        muComplex* const       C[],
                                                        mublas_int             ldc,
                                                        mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrmmOutofplaceBatched(mublasHandle_t               handle,
                                                        mublasSideMode_t             side,
                                                        mublasFillMode_t             uplo,
                                                        mublasOperation_t            transA,
                                                        mublasDiagType_t             diag,
                                                        mublas_int                   m,
                                                        mublas_int                   n,
                                                        const muDoubleComplex*       alpha,
                                                        const muDoubleComplex* const A[],
                                                        mublas_int                   lda,
                                                        const muDoubleComplex* const B[],
                                                        mublas_int                   ldb,
                                                        muDoubleComplex* const       C[],
                                                        mublas_int                   ldc,
                                                        mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trmm_outofplace_strided_batched performs one of the strided_batched matrix-matrix operations

    C_i := alpha*op( A_i )*B_i,   or   C_i := alpha*B_i*op( A_i )  for i = 0, 1, ... batch_count -1

    where  alpha  is a scalar,  B_i  is an m by n matrix,  A_i  is a unit, or
    non-unit,  upper or lower triangular matrix  and  op( A_i )  is one  of

        op( A_i ) = A_i   or   op( A_i ) = A_i^T   or   op( A_i ) = A_i^H.

    Note that trmm_outofplace_strided_batched can provide in-place functionality in the same way as trmm_strided_batched
    by passing in the same address for both matrices B and C.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            Specifies whether op(A_i) multiplies B_i from the left or right as follows:
            MUBLAS_SIDE_LEFT:       C_i := alpha*op( A_i )*B_i.
            MUBLAS_SIDE_RIGHT:      C_i := alpha*B_i*op( A_i ).

    @param[in]
    uplo    [mublasFillMode_t]
            Specifies whether the matrix A is an upper or lower triangular matrix as follows:
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            Specifies the form of op(A_i) to be used in the matrix multiplication as follows:
            MUBLAS_OP_N:    op(A_i) = A_i.
            MUBLAS_OP_T:      op(A_i) = A_i^T.
            MUBLAS_OP_C:  op(A_i) = A_i^H.

    @param[in]
    diag    [mublasDiagType_t]
            Specifies whether or not A_i is unit triangular as follows:
            MUBLAS_DIAG_UNIT:      A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A_i is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B_i. n >= 0.

    @param[in]
    alpha
            alpha specifies the scalar alpha. When alpha is
            zero then A_i is not referenced and B_i need not be set before
            entry.

    @param[in]
    A       Device pointer to the first matrix A_0 on the GPU.
            Each A_i is of dimension ( lda, k ), where k is m
            when  side == MUBLAS_SIDE_LEFT  and
            is  n  when  side == MUBLAS_SIDE_RIGHT.

        When uplo == MUBLAS_FILL_MODE_UPPER the  leading  k by k
        upper triangular part of the array  A must contain the upper
        triangular matrix  and the strictly lower triangular part of
        A is not referenced.

        When uplo == MUBLAS_FILL_MODE_LOWER the  leading  k by k
        lower triangular part of the array  A must contain the lower
        triangular matrix  and the strictly upper triangular part of
        A is not referenced.

        Note that when  diag == MUBLAS_DIAG_UNIT  the diagonal elements of
        A_i  are not referenced either,  but are assumed to be  unity.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side == MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side == MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    B       Device pointer to the first matrix B_0 on the GPU.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B_i. ldb >= max( 1, m ).

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)

    @param[out]
    C      Device pointer to the first matrix C_0 on the GPU.

    @param[in]
    ldc   [mublas_int]
          ldc specifies the first dimension of C_i. ldc >= max( 1, m).

    @param[in]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances i in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrmmOutofplaceStridedBatched(mublasHandle_t    handle,
                                                               mublasSideMode_t  side,
                                                               mublasFillMode_t  uplo,
                                                               mublasOperation_t transA,
                                                               mublasDiagType_t  diag,
                                                               mublas_int        m,
                                                               mublas_int        n,
                                                               const float*      alpha,
                                                               const float*      A,
                                                               mublas_int        lda,
                                                               mublas_stride     stride_A,
                                                               const float*      B,
                                                               mublas_int        ldb,
                                                               mublas_stride     stride_B,
                                                               float*            C,
                                                               mublas_int        ldc,
                                                               mublas_stride     stride_C,
                                                               mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrmmOutofplaceStridedBatched(mublasHandle_t    handle,
                                                               mublasSideMode_t  side,
                                                               mublasFillMode_t  uplo,
                                                               mublasOperation_t transA,
                                                               mublasDiagType_t  diag,
                                                               mublas_int        m,
                                                               mublas_int        n,
                                                               const double*     alpha,
                                                               const double*     A,
                                                               mublas_int        lda,
                                                               mublas_stride     stride_A,
                                                               const double*     B,
                                                               mublas_int        ldb,
                                                               mublas_stride     stride_B,
                                                               double*           C,
                                                               mublas_int        ldc,
                                                               mublas_stride     stride_C,
                                                               mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrmmOutofplaceStridedBatched(mublasHandle_t    handle,
                                                               mublasSideMode_t  side,
                                                               mublasFillMode_t  uplo,
                                                               mublasOperation_t transA,
                                                               mublasDiagType_t  diag,
                                                               mublas_int        m,
                                                               mublas_int        n,
                                                               const muComplex*  alpha,
                                                               const muComplex*  A,
                                                               mublas_int        lda,
                                                               mublas_stride     stride_A,
                                                               const muComplex*  B,
                                                               mublas_int        ldb,
                                                               mublas_stride     stride_B,
                                                               muComplex*        C,
                                                               mublas_int        ldc,
                                                               mublas_stride     stride_C,
                                                               mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrmmOutofplaceStridedBatched(mublasHandle_t         handle,
                                                               mublasSideMode_t       side,
                                                               mublasFillMode_t       uplo,
                                                               mublasOperation_t      transA,
                                                               mublasDiagType_t       diag,
                                                               mublas_int             m,
                                                               mublas_int             n,
                                                               const muDoubleComplex* alpha,
                                                               const muDoubleComplex* A,
                                                               mublas_int             lda,
                                                               mublas_stride          stride_A,
                                                               const muDoubleComplex* B,
                                                               mublas_int             ldb,
                                                               mublas_stride          stride_B,
                                                               muDoubleComplex*       C,
                                                               mublas_int             ldc,
                                                               mublas_stride          stride_C,
                                                               mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trtri  compute the inverse of a matrix A, namely, invA

        and write the result into invA;

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
              if MUBLAS_FILL_MODE_UPPER, the lower part of A is not referenced
              if MUBLAS_FILL_MODE_LOWER, the upper part of A is not referenced
    @param[in]
    diag      [mublasDiagType_t]
              = 'MUBLAS_DIAG_NON_UNIT', A is non-unit triangular;
              = 'MUBLAS_DIAG_UNIT', A is unit triangular;
    @param[in]
    n         [mublas_int]
              size of matrix A and invA
    @param[in]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[out]
    invA      device pointer storing matrix invA.
    @param[in]
    ldinvA    [mublas_int]
              specifies the leading dimension of invA.

********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrtri(mublasHandle_t   handle,
                                        mublasFillMode_t uplo,
                                        mublasDiagType_t diag,
                                        mublas_int       n,
                                        const float*     A,
                                        mublas_int       lda,
                                        float*           invA,
                                        mublas_int       ldinvA);

MUBLAS_EXPORT mublasStatus mublasDtrtri(mublasHandle_t   handle,
                                        mublasFillMode_t uplo,
                                        mublasDiagType_t diag,
                                        mublas_int       n,
                                        const double*    A,
                                        mublas_int       lda,
                                        double*          invA,
                                        mublas_int       ldinvA);

MUBLAS_EXPORT mublasStatus mublasCtrtri(mublasHandle_t   handle,
                                        mublasFillMode_t uplo,
                                        mublasDiagType_t diag,
                                        mublas_int       n,
                                        const muComplex* A,
                                        mublas_int       lda,
                                        muComplex*       invA,
                                        mublas_int       ldinvA);

MUBLAS_EXPORT mublasStatus mublasZtrtri(mublasHandle_t         handle,
                                        mublasFillMode_t       uplo,
                                        mublasDiagType_t       diag,
                                        mublas_int             n,
                                        const muDoubleComplex* A,
                                        mublas_int             lda,
                                        muDoubleComplex*       invA,
                                        mublas_int             ldinvA);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trtri_batched  compute the inverse of A_i and write into invA_i where
                   A_i and invA_i are the i-th matrices in the batch,
                   for i = 1, ..., batch_count.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
    @param[in]
    diag      [mublasDiagType_t]
              = 'MUBLAS_DIAG_NON_UNIT', A is non-unit triangular;
              = 'MUBLAS_DIAG_UNIT', A is unit triangular;
    @param[in]
    n         [mublas_int]
    @param[in]
    A         device array of device pointers storing each matrix A_i.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[out]
    invA      device array of device pointers storing the inverse of each matrix A_i.
              Partial inplace operation is supported, see below.
              If UPLO = 'U', the leading N-by-N upper triangular part of the invA will store
              the inverse of the upper triangular matrix, and the strictly lower
              triangular part of invA is cleared.
              If UPLO = 'L', the leading N-by-N lower triangular part of the invA will store
              the inverse of the lower triangular matrix, and the strictly upper
              triangular part of invA is cleared.
    @param[in]
    ldinvA    [mublas_int]
              specifies the leading dimension of each invA_i.
    @param[in]
    batch_count [mublas_int]
              numbers of matrices in the batch
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrtriBatched(mublasHandle_t     handle,
                                               mublasFillMode_t   uplo,
                                               mublasDiagType_t   diag,
                                               mublas_int         n,
                                               const float* const A[],
                                               mublas_int         lda,
                                               float* const       invA[],
                                               mublas_int         ldinvA,
                                               mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrtriBatched(mublasHandle_t      handle,
                                               mublasFillMode_t    uplo,
                                               mublasDiagType_t    diag,
                                               mublas_int          n,
                                               const double* const A[],
                                               mublas_int          lda,
                                               double* const       invA[],
                                               mublas_int          ldinvA,
                                               mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrtriBatched(mublasHandle_t         handle,
                                               mublasFillMode_t       uplo,
                                               mublasDiagType_t       diag,
                                               mublas_int             n,
                                               const muComplex* const A[],
                                               mublas_int             lda,
                                               muComplex* const       invA[],
                                               mublas_int             ldinvA,
                                               mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrtriBatched(mublasHandle_t               handle,
                                               mublasFillMode_t             uplo,
                                               mublasDiagType_t             diag,
                                               mublas_int                   n,
                                               const muDoubleComplex* const A[],
                                               mublas_int                   lda,
                                               muDoubleComplex* const       invA[],
                                               mublas_int                   ldinvA,
                                               mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trtri_strided_batched compute the inverse of A_i and write into invA_i where
                   A_i and invA_i are the i-th matrices in the batch,
                   for i = 1, ..., batch_count

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    uplo      [mublasFillMode_t]
              specifies whether the upper 'MUBLAS_FILL_MODE_UPPER' or lower 'MUBLAS_FILL_MODE_LOWER'
    @param[in]
    diag      [mublasDiagType_t]
              = 'MUBLAS_DIAG_NON_UNIT', A is non-unit triangular;
              = 'MUBLAS_DIAG_UNIT', A is unit triangular;
    @param[in]
    n         [mublas_int]
    @param[in]
    A         device pointer pointing to address of first matrix A_1.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A.
    @param[in]
    stride_a  [mublas_stride]
             "batch stride a": stride from the start of one A_i matrix to the next A_(i + 1).
    @param[out]
    invA      device pointer storing the inverses of each matrix A_i.
              Partial inplace operation is supported, see below.
              If UPLO = 'U', the leading N-by-N upper triangular part of the invA will store
              the inverse of the upper triangular matrix, and the strictly lower
              triangular part of invA is cleared.
              If UPLO = 'L', the leading N-by-N lower triangular part of the invA will store
              the inverse of the lower triangular matrix, and the strictly upper
              triangular part of invA is cleared.
    @param[in]
    ldinvA    [mublas_int]
              specifies the leading dimension of each invA_i.
    @param[in]
    stride_invA  [mublas_stride]
                 "batch stride invA": stride from the start of one invA_i matrix to the next invA_(i + 1).
    @param[in]
    batch_count  [mublas_int]
                 numbers of matrices in the batch
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrtriStridedBatched(mublasHandle_t   handle,
                                                      mublasFillMode_t uplo,
                                                      mublasDiagType_t diag,
                                                      mublas_int       n,
                                                      const float*     A,
                                                      mublas_int       lda,
                                                      mublas_stride    stride_a,
                                                      float*           invA,
                                                      mublas_int       ldinvA,
                                                      mublas_stride    stride_invA,
                                                      mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrtriStridedBatched(mublasHandle_t   handle,
                                                      mublasFillMode_t uplo,
                                                      mublasDiagType_t diag,
                                                      mublas_int       n,
                                                      const double*    A,
                                                      mublas_int       lda,
                                                      mublas_stride    stride_a,
                                                      double*          invA,
                                                      mublas_int       ldinvA,
                                                      mublas_stride    stride_invA,
                                                      mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrtriStridedBatched(mublasHandle_t   handle,
                                                      mublasFillMode_t uplo,
                                                      mublasDiagType_t diag,
                                                      mublas_int       n,
                                                      const muComplex* A,
                                                      mublas_int       lda,
                                                      mublas_stride    stride_a,
                                                      muComplex*       invA,
                                                      mublas_int       ldinvA,
                                                      mublas_stride    stride_invA,
                                                      mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrtriStridedBatched(mublasHandle_t         handle,
                                                      mublasFillMode_t       uplo,
                                                      mublasDiagType_t       diag,
                                                      mublas_int             n,
                                                      const muDoubleComplex* A,
                                                      mublas_int             lda,
                                                      mublas_stride          stride_a,
                                                      muDoubleComplex*       invA,
                                                      mublas_int             ldinvA,
                                                      mublas_stride          stride_invA,
                                                      mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trsm solves

        op(A)*X = alpha*B or  X*op(A) = alpha*B,

    where alpha is a scalar, X and B are m by n matrices,
    A is triangular matrix and op(A) is one of

        op( A ) = A   or   op( A ) = A^T   or   op( A ) = A^H.

    The matrix X is overwritten on B.

    Note about memory allocation:
    When trsm is launched with a k evenly divisible by the internal block size of 128,
    and is no larger than 10 of these blocks, the API takes advantage of utilizing pre-allocated
    memory found in the handle to increase overall performance. This memory can be managed by using
    the environment variable WORKBUF_TRSM_B_CHNK. When this variable is not set the device memory
    used for temporary storage will default to 1 MB and may result in chunking, which in turn may
    reduce performance. Under these circumstances it is recommended that WORKBUF_TRSM_B_CHNK be set
    to the desired chunk of right hand sides to be used at a time.

    (where k is m when MUBLAS_SIDE_LEFT and is n when MUBLAS_SIDE_RIGHT)

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:       op(A)*X = alpha*B.
            MUBLAS_SIDE_RIGHT:      X*op(A) = alpha*B.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a  lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            transB:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B. n >= 0.

    @param[in]
    alpha
            device pointer or host pointer specifying the scalar alpha. When alpha is
            &zero then A is not referenced and B need not be set before
            entry.

    @param[in]
    A       device pointer storing matrix A.
            of dimension ( lda, k ), where k is m
            when  MUBLAS_SIDE_LEFT  and
            is  n  when  MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side = MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in,out]
    B       device pointer storing matrix B.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B. ldb >= max( 1, m ).

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrsm(mublasHandle_t    handle,
                                       mublasSideMode_t  side,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const float*      alpha,
                                       const float*      A,
                                       mublas_int        lda,
                                       float*            B,
                                       mublas_int        ldb);

MUBLAS_EXPORT mublasStatus mublasDtrsm(mublasHandle_t    handle,
                                       mublasSideMode_t  side,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const double*     alpha,
                                       const double*     A,
                                       mublas_int        lda,
                                       double*           B,
                                       mublas_int        ldb);

MUBLAS_EXPORT mublasStatus mublasCtrsm(mublasHandle_t    handle,
                                       mublasSideMode_t  side,
                                       mublasFillMode_t  uplo,
                                       mublasOperation_t transA,
                                       mublasDiagType_t  diag,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const muComplex*  alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       muComplex*        B,
                                       mublas_int        ldb);

MUBLAS_EXPORT mublasStatus mublasZtrsm(mublasHandle_t         handle,
                                       mublasSideMode_t       side,
                                       mublasFillMode_t       uplo,
                                       mublasOperation_t      transA,
                                       mublasDiagType_t       diag,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       muDoubleComplex*       B,
                                       mublas_int             ldb);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trsm_batched performs the following batched operation:

        op(A_i)*X_i = alpha*B_i or  X_i*op(A_i) = alpha*B_i, for i = 1, ..., batch_count.

    where alpha is a scalar, X and B are batched m by n matrices,
    A is triangular batched matrix and op(A) is one of

        op( A ) = A   or   op( A ) = A^T   or   op( A ) = A^H.

    Each matrix X_i is overwritten on B_i for i = 1, ..., batch_count.

    Note about memory allocation:
    When trsm is launched with a k evenly divisible by the internal block size of 128,
    and is no larger than 10 of these blocks, the API takes advantage of utilizing pre-allocated
    memory found in the handle to increase overall performance. This memory can be managed by using
    the environment variable WORKBUF_TRSM_B_CHNK. When this variable is not set the device memory
    used for temporary storage will default to 1 MB and may result in chunking, which in turn may
    reduce performance. Under these circumstances it is recommended that WORKBUF_TRSM_B_CHNK be set
    to the desired chunk of right hand sides to be used at a time.
    (where k is m when MUBLAS_SIDE_LEFT and is n when MUBLAS_SIDE_RIGHT)

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    side    [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:       op(A)*X = alpha*B.
            MUBLAS_SIDE_RIGHT:      X*op(A) = alpha*B.
    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  each A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  each A_i is a  lower triangular matrix.
    @param[in]
    transA  [mublasOperation_t]
            transB:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.
    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  each A_i is not assumed to be unit triangular.
    @param[in]
    m       [mublas_int]
            m specifies the number of rows of each B_i. m >= 0.
    @param[in]
    n       [mublas_int]
            n specifies the number of columns of each B_i. n >= 0.
    @param[in]
    alpha
            device pointer or host pointer specifying the scalar alpha. When alpha is
            &zero then A is not referenced and B need not be set before
            entry.
    @param[in]
    A       device array of device pointers storing each matrix A_i on the GPU.
            Matricies are of dimension ( lda, k ), where k is m
            when  MUBLAS_SIDE_LEFT  and is  n  when  MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.
    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of each A_i.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side = MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).
    @param[in,out]
    B       device array of device pointers storing each matrix B_i on the GPU.
    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of each B_i. ldb >= max( 1, m ).
    @param[in]
    batch_count [mublas_int]
                number of trsm operatons in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrsmBatched(mublasHandle_t     handle,
                                              mublasSideMode_t   side,
                                              mublasFillMode_t   uplo,
                                              mublasOperation_t  transA,
                                              mublasDiagType_t   diag,
                                              mublas_int         m,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              float* const       B[],
                                              mublas_int         ldb,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrsmBatched(mublasHandle_t      handle,
                                              mublasSideMode_t    side,
                                              mublasFillMode_t    uplo,
                                              mublasOperation_t   transA,
                                              mublasDiagType_t    diag,
                                              mublas_int          m,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              double* const       B[],
                                              mublas_int          ldb,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrsmBatched(mublasHandle_t         handle,
                                              mublasSideMode_t       side,
                                              mublasFillMode_t       uplo,
                                              mublasOperation_t      transA,
                                              mublasDiagType_t       diag,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              muComplex* const       B[],
                                              mublas_int             ldb,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrsmBatched(mublasHandle_t               handle,
                                              mublasSideMode_t             side,
                                              mublasFillMode_t             uplo,
                                              mublasOperation_t            transA,
                                              mublasDiagType_t             diag,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              muDoubleComplex* const       B[],
                                              mublas_int                   ldb,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    trsm_srided_batched performs the following strided batched operation:

        op(A_i)*X_i = alpha*B_i or  X_i*op(A_i) = alpha*B_i, for i = 1, ..., batch_count.

    where alpha is a scalar, X and B are strided batched m by n matrices,
    A is triangular strided batched matrix and op(A) is one of

        op( A ) = A   or   op( A ) = A^T   or   op( A ) = A^H.

    Each matrix X_i is overwritten on B_i for i = 1, ..., batch_count.

    Note about memory allocation:
    When trsm is launched with a k evenly divisible by the internal block size of 128,
    and is no larger than 10 of these blocks, the API takes advantage of utilizing pre-allocated
    memory found in the handle to increase overall performance. This memory can be managed by using
    the environment variable WORKBUF_TRSM_B_CHNK. When this variable is not set the device memory
    used for temporary storage will default to 1 MB and may result in chunking, which in turn may
    reduce performance. Under these circumstances it is recommended that WORKBUF_TRSM_B_CHNK be set
    to the desired chunk of right hand sides to be used at a time.
    (where k is m when MUBLAS_SIDE_LEFT and is n when MUBLAS_SIDE_RIGHT)
    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    side    [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:       op(A)*X = alpha*B.
            MUBLAS_SIDE_RIGHT:      X*op(A) = alpha*B.
    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  each A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  each A_i is a  lower triangular matrix.
    @param[in]
    transA  [mublasOperation_t]
            transB:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.
    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  each A_i is not assumed to be unit triangular.
    @param[in]
    m       [mublas_int]
            m specifies the number of rows of each B_i. m >= 0.
    @param[in]
    n       [mublas_int]
            n specifies the number of columns of each B_i. n >= 0.
    @param[in]
    alpha
            device pointer or host pointer specifying the scalar alpha. When alpha is
            &zero then A is not referenced and B need not be set before
            entry.
    @param[in]
    A       device pointer pointing to the first matrix A_1.
            of dimension ( lda, k ), where k is m
            when  MUBLAS_SIDE_LEFT  and
            is  n  when  MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.
    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of each A_i.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side = MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).
    @param[in]
    stride_a [mublas_stride]
             stride from the start of one A_i matrix to the next A_(i + 1).
    @param[in,out]
    B       device pointer pointing to the first matrix B_1.
    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of each B_i. ldb >= max( 1, m ).
    @param[in]
    stride_b [mublas_stride]
             stride from the start of one B_i matrix to the next B_(i + 1).
    @param[in]
    batch_count [mublas_int]
                number of trsm operatons in the batch.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasStrsmStridedBatched(mublasHandle_t    handle,
                                                     mublasSideMode_t  side,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const float*      alpha,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_a,
                                                     float*            B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_b,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDtrsmStridedBatched(mublasHandle_t    handle,
                                                     mublasSideMode_t  side,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const double*     alpha,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_a,
                                                     double*           B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_b,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCtrsmStridedBatched(mublasHandle_t    handle,
                                                     mublasSideMode_t  side,
                                                     mublasFillMode_t  uplo,
                                                     mublasOperation_t transA,
                                                     mublasDiagType_t  diag,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const muComplex*  alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_a,
                                                     muComplex*        B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_b,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZtrsmStridedBatched(mublasHandle_t         handle,
                                                     mublasSideMode_t       side,
                                                     mublasFillMode_t       uplo,
                                                     mublasOperation_t      transA,
                                                     mublasDiagType_t       diag,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_a,
                                                     muDoubleComplex*       B,
                                                     mublas_int             ldb,
                                                     mublas_stride          stride_b,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    gemm performs one of the matrix-matrix operations

        C = alpha*op( A )*op( B ) + beta*C,

    where op( X ) is one of

        op( X ) = X      or
        op( X ) = X**T   or
        op( X ) = X**H,

    alpha and beta are scalars, and A, B and C are matrices, with
    op( A ) an m by k matrix, op( B ) a k by n matrix and C an m by n matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A )
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B )
    @param[in]
    m         [mublas_int]
              number or rows of matrices op( A ) and C
    @param[in]
    n         [mublas_int]
              number of columns of matrices op( B ) and C
    @param[in]
    k         [mublas_int]
              number of columns of matrix op( A ) and number of rows of matrix op( B )
    @param[in]
    alpha     device pointer or host pointer specifying the scalar alpha.
    @param[in]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[in]
    B         device pointer storing matrix B.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of B.
    @param[in]
    beta      device pointer or host pointer specifying the scalar beta.
    @param[in, out]
    C         device pointer storing matrix C on the GPU.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgemm(mublasHandle_t    handle,
                                       mublasOperation_t transA,
                                       mublasOperation_t transB,
                                       mublas_int        m,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const float*      alpha,
                                       const float*      A,
                                       mublas_int        lda,
                                       const float*      B,
                                       mublas_int        ldb,
                                       const float*      beta,
                                       float*            C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasDgemm(mublasHandle_t    handle,
                                       mublasOperation_t transA,
                                       mublasOperation_t transB,
                                       mublas_int        m,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const double*     alpha,
                                       const double*     A,
                                       mublas_int        lda,
                                       const double*     B,
                                       mublas_int        ldb,
                                       const double*     beta,
                                       double*           C,
                                       mublas_int        ldc);

#if defined(__MUSACC__)
MUBLAS_EXPORT mublasStatus mublasHgemm(mublasHandle_t    handle,
                                       mublasOperation_t transA,
                                       mublasOperation_t transB,
                                       mublas_int        m,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const __half*     alpha,
                                       const __half*     A,
                                       mublas_int        lda,
                                       const __half*     B,
                                       mublas_int        ldb,
                                       const __half*     beta,
                                       __half*           C,
                                       mublas_int        ldc);
#endif

MUBLAS_EXPORT mublasStatus mublasCgemm(mublasHandle_t    handle,
                                       mublasOperation_t transA,
                                       mublasOperation_t transB,
                                       mublas_int        m,
                                       mublas_int        n,
                                       mublas_int        k,
                                       const muComplex*  alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       const muComplex*  B,
                                       mublas_int        ldb,
                                       const muComplex*  beta,
                                       muComplex*        C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZgemm(mublasHandle_t         handle,
                                       mublasOperation_t      transA,
                                       mublasOperation_t      transB,
                                       mublas_int             m,
                                       mublas_int             n,
                                       mublas_int             k,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* B,
                                       mublas_int             ldb,
                                       const muDoubleComplex* beta,
                                       muDoubleComplex*       C,
                                       mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    gemm_batched performs one of the batched matrix-matrix operations
         C_i = alpha*op( A_i )*op( B_i ) + beta*C_i, for i = 1, ..., batch_count.
     where op( X ) is one of
         op( X ) = X      or
        op( X ) = X**T   or
        op( X ) = X**H,
     alpha and beta are scalars, and A, B and C are strided batched matrices, with
    op( A ) an m by k by batch_count strided_batched matrix,
    op( B ) an k by n by batch_count strided_batched matrix and
    C an m by n by batch_count strided_batched matrix.
    @param[in]
    handle    [mublasHandle_t
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A )
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B )
    @param[in]
    m         [mublas_int]
              matrix dimention m.
    @param[in]
    n         [mublas_int]
              matrix dimention n.
    @param[in]
    k         [mublas_int]
              matrix dimention k.
    @param[in]
    alpha     device pointer or host pointer specifying the scalar alpha.
    @param[in]
    A         device array of device pointers storing each matrix A_i.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    B         device array of device pointers storing each matrix B_i.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of each B_i.
    @param[in]
    beta      device pointer or host pointer specifying the scalar beta.
    @param[in, out]
    C         device array of device pointers storing each matrix C_i.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of each C_i.
    @param[in]
    batch_count
              [mublas_int]
              number of gemm operations in the batch
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgemmBatched(mublasHandle_t     handle,
                                              mublasOperation_t  transA,
                                              mublasOperation_t  transB,
                                              mublas_int         m,
                                              mublas_int         n,
                                              mublas_int         k,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float* const B[],
                                              mublas_int         ldb,
                                              const float*       beta,
                                              float* const       C[],
                                              mublas_int         ldc,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDgemmBatched(mublasHandle_t      handle,
                                              mublasOperation_t   transA,
                                              mublasOperation_t   transB,
                                              mublas_int          m,
                                              mublas_int          n,
                                              mublas_int          k,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double* const B[],
                                              mublas_int          ldb,
                                              const double*       beta,
                                              double* const       C[],
                                              mublas_int          ldc,
                                              mublas_int          batch_count);

#if defined(__MUSACC__)
MUBLAS_EXPORT mublasStatus mublasHgemmBatched(mublasHandle_t      handle,
                                              mublasOperation_t   transA,
                                              mublasOperation_t   transB,
                                              mublas_int          m,
                                              mublas_int          n,
                                              mublas_int          k,
                                              const __half*       alpha,
                                              const __half* const A[],
                                              mublas_int          lda,
                                              const __half* const B[],
                                              mublas_int          ldb,
                                              const __half*       beta,
                                              __half* const       C[],
                                              mublas_int          ldc,
                                              mublas_int          batch_count);
#endif

MUBLAS_EXPORT mublasStatus mublasCgemmBatched(mublasHandle_t         handle,
                                              mublasOperation_t      transA,
                                              mublasOperation_t      transB,
                                              mublas_int             m,
                                              mublas_int             n,
                                              mublas_int             k,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const B[],
                                              mublas_int             ldb,
                                              const muComplex*       beta,
                                              muComplex* const       C[],
                                              mublas_int             ldc,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZgemmBatched(mublasHandle_t               handle,
                                              mublasOperation_t            transA,
                                              mublasOperation_t            transB,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              mublas_int                   k,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const B[],
                                              mublas_int                   ldb,
                                              const muDoubleComplex*       beta,
                                              muDoubleComplex* const       C[],
                                              mublas_int                   ldc,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    gemm_strided_batched performs one of the strided batched matrix-matrix operations

        C_i = alpha*op( A_i )*op( B_i ) + beta*C_i, for i = 1, ..., batch_count.

    where op( X ) is one of

        op( X ) = X      or
        op( X ) = X**T   or
        op( X ) = X**H,

    alpha and beta are scalars, and A, B and C are strided batched matrices, with
    op( A ) an m by k by batch_count strided_batched matrix,
    op( B ) an k by n by batch_count strided_batched matrix and
    C an m by n by batch_count strided_batched matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A )
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B )
    @param[in]
    m         [mublas_int]
              matrix dimention m.
    @param[in]
    n         [mublas_int]
              matrix dimention n.
    @param[in]
    k         [mublas_int]
              matrix dimention k.
    @param[in]
    alpha     device pointer or host pointer specifying the scalar alpha.
    @param[in]
    A         device pointer pointing to the first matrix A_1.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    stride_a  [mublas_stride]
              stride from the start of one A_i matrix to the next A_(i + 1).
    @param[in]
    B         device pointer pointing to the first matrix B_1.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of each B_i.
    @param[in]
    stride_b  [mublas_stride]
              stride from the start of one B_i matrix to the next B_(i + 1).
    @param[in]
    beta      device pointer or host pointer specifying the scalar beta.
    @param[in, out]
    C         device pointer pointing to the first matrix C_1.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of each C_i.
    @param[in]
    stride_c  [mublas_stride]
              stride from the start of one C_i matrix to the next C_(i + 1).
    @param[in]
    batch_count
              [mublas_int]
              number of gemm operatons in the batch

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgemmStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublasOperation_t transB,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const float*      alpha,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_a,
                                                     const float*      B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_b,
                                                     const float*      beta,
                                                     float*            C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_c,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDgemmStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublasOperation_t transB,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const double*     alpha,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_a,
                                                     const double*     B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_b,
                                                     const double*     beta,
                                                     double*           C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_c,
                                                     mublas_int        batch_count);

#if defined(__MUSACC__)
MUBLAS_EXPORT mublasStatus mublasHgemmStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublasOperation_t transB,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const __half*     alpha,
                                                     const __half*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_a,
                                                     const __half*     B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_b,
                                                     const __half*     beta,
                                                     __half*           C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_c,
                                                     mublas_int        batch_count);
#endif

MUBLAS_EXPORT mublasStatus mublasHgemm_kernel_name(mublasHandle_t     handle,
                                                   mublasOperation_t  transA,
                                                   mublasOperation_t  transB,
                                                   mublas_int         m,
                                                   mublas_int         n,
                                                   mublas_int         k,
                                                   const mublas_half* alpha,
                                                   const mublas_half* A,
                                                   mublas_int         lda,
                                                   mublas_stride      stride_a,
                                                   const mublas_half* B,
                                                   mublas_int         ldb,
                                                   mublas_stride      stride_b,
                                                   const mublas_half* beta,
                                                   mublas_half*       C,
                                                   mublas_int         ldc,
                                                   mublas_stride      stride_c,
                                                   mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasSgemm_kernel_name(mublasHandle_t    handle,
                                                   mublasOperation_t transA,
                                                   mublasOperation_t transB,
                                                   mublas_int        m,
                                                   mublas_int        n,
                                                   mublas_int        k,
                                                   const float*      alpha,
                                                   const float*      A,
                                                   mublas_int        lda,
                                                   mublas_stride     stride_a,
                                                   const float*      B,
                                                   mublas_int        ldb,
                                                   mublas_stride     stride_b,
                                                   const float*      beta,
                                                   float*            C,
                                                   mublas_int        ldc,
                                                   mublas_stride     stride_c,
                                                   mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDgemm_kernel_name(mublasHandle_t    handle,
                                                   mublasOperation_t transA,
                                                   mublasOperation_t transB,
                                                   mublas_int        m,
                                                   mublas_int        n,
                                                   mublas_int        k,
                                                   const double*     alpha,
                                                   const double*     A,
                                                   mublas_int        lda,
                                                   mublas_stride     stride_a,
                                                   const double*     B,
                                                   mublas_int        ldb,
                                                   mublas_stride     stride_b,
                                                   const double*     beta,
                                                   double*           C,
                                                   mublas_int        ldc,
                                                   mublas_stride     stride_c,
                                                   mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCgemmStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublasOperation_t transB,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     mublas_int        k,
                                                     const muComplex*  alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_a,
                                                     const muComplex*  B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_b,
                                                     const muComplex*  beta,
                                                     muComplex*        C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_c,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZgemmStridedBatched(mublasHandle_t         handle,
                                                     mublasOperation_t      transA,
                                                     mublasOperation_t      transB,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     mublas_int             k,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_a,
                                                     const muDoubleComplex* B,
                                                     mublas_int             ldb,
                                                     mublas_stride          stride_b,
                                                     const muDoubleComplex* beta,
                                                     muDoubleComplex*       C,
                                                     mublas_int             ldc,
                                                     mublas_stride          stride_c,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    dgmm performs one of the matrix-matrix operations

        C = A * diag(x) if side == MUBLAS_SIDE_RIGHT
        C = diag(x) * A if side == MUBLAS_SIDE_LEFT

    where C and A are m by n dimensional matrices. diag( x ) is a diagonal matrix
    and x is vector of dimension n if side == MUBLAS_SIDE_RIGHT and dimension m
    if side == MUBLAS_SIDE_LEFT.


    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    side      [mublasSideMode_t]
              specifies the side of diag(x)
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment between values of x
    @param[in, out]
    C         device pointer storing matrix C.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSdgmm(mublasHandle_t   handle,
                                       mublasSideMode_t side,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const float*     A,
                                       mublas_int       lda,
                                       const float*     x,
                                       mublas_int       incx,
                                       float*           C,
                                       mublas_int       ldc);

MUBLAS_EXPORT mublasStatus mublasDdgmm(mublasHandle_t   handle,
                                       mublasSideMode_t side,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const double*    A,
                                       mublas_int       lda,
                                       const double*    x,
                                       mublas_int       incx,
                                       double*          C,
                                       mublas_int       ldc);

MUBLAS_EXPORT mublasStatus mublasCdgmm(mublasHandle_t   handle,
                                       mublasSideMode_t side,
                                       mublas_int       m,
                                       mublas_int       n,
                                       const muComplex* A,
                                       mublas_int       lda,
                                       const muComplex* x,
                                       mublas_int       incx,
                                       muComplex*       C,
                                       mublas_int       ldc);

MUBLAS_EXPORT mublasStatus mublasZdgmm(mublasHandle_t         handle,
                                       mublasSideMode_t       side,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* x,
                                       mublas_int             incx,
                                       muDoubleComplex*       C,
                                       mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    dgmm_batched performs one of the batched matrix-matrix operations

        C_i = A_i * diag(x_i) for i = 0, 1, ... batch_count-1 if side == MUBLAS_SIDE_RIGHT
        C_i = diag(x_i) * A_i for i = 0, 1, ... batch_count-1 if side == MUBLAS_SIDE_LEFT

    where C_i and A_i are m by n dimensional matrices. diag(x_i) is a diagonal matrix
    and x_i is vector of dimension n if side == MUBLAS_SIDE_RIGHT and dimension m
    if side == MUBLAS_SIDE_LEFT.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    side      [mublasSideMode_t]
              specifies the side of diag(x)
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    A         device array of device pointers storing each matrix A_i on the GPU.
              Each A_i is of dimension ( lda, n )
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A_i.
    @param[in]
    x         device array of device pointers storing each vector x_i on the GPU.
              Each x_i is of dimension n if side == MUBLAS_SIDE_RIGHT and dimension
              m if side == MUBLAS_SIDE_LEFT
    @param[in]
    incx      [mublas_int]
              specifies the increment between values of x_i
    @param[in, out]
    C         device array of device pointers storing each matrix C_i on the GPU.
              Each C_i is of dimension ( ldc, n ).
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSdgmmBatched(mublasHandle_t     handle,
                                              mublasSideMode_t   side,
                                              mublas_int         m,
                                              mublas_int         n,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float* const x[],
                                              mublas_int         incx,
                                              float* const       C[],
                                              mublas_int         ldc,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDdgmmBatched(mublasHandle_t      handle,
                                              mublasSideMode_t    side,
                                              mublas_int          m,
                                              mublas_int          n,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double* const x[],
                                              mublas_int          incx,
                                              double* const       C[],
                                              mublas_int          ldc,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCdgmmBatched(mublasHandle_t         handle,
                                              mublasSideMode_t       side,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex* const x[],
                                              mublas_int             incx,
                                              muComplex* const       C[],
                                              mublas_int             ldc,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZdgmmBatched(mublasHandle_t               handle,
                                              mublasSideMode_t             side,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex* const x[],
                                              mublas_int                   incx,
                                              muDoubleComplex* const       C[],
                                              mublas_int                   ldc,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    dgmm_strided_batched performs one of the batched matrix-matrix operations

        C_i = A_i * diag(x_i)   if side == MUBLAS_SIDE_RIGHT   for i = 0, 1, ... batch_count-1
        C_i = diag(x_i) * A_i   if side == MUBLAS_SIDE_LEFT    for i = 0, 1, ... batch_count-1

    where C_i and A_i are m by n dimensional matrices. diag(x_i) is a diagonal matrix
    and x_i is vector of dimension n if side == MUBLAS_SIDE_RIGHT and dimension m
    if side == MUBLAS_SIDE_LEFT.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    side      [mublasSideMode_t]
              specifies the side of diag(x)
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    A         device pointer to the first matrix A_0 on the GPU.
              Each A_i is of dimension ( lda, n )
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)
    @param[in]
    x         pointer to the first vector x_0 on the GPU.
              Each x_i is of dimension n if side == MUBLAS_SIDE_RIGHT and dimension
              m if side == MUBLAS_SIDE_LEFT
    @param[in]
    incx      [mublas_int]
              specifies the increment between values of x
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector(x_i) and the next one (x_i+1)
    @param[in, out]
    C         device pointer to the first matrix C_0 on the GPU.
              Each C_i is of dimension ( ldc, n ).
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C.
    @param[in]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances i in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSdgmmStridedBatched(mublasHandle_t   handle,
                                                     mublasSideMode_t side,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const float*     A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const float*     x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     float*           C,
                                                     mublas_int       ldc,
                                                     mublas_stride    stride_C,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasDdgmmStridedBatched(mublasHandle_t   handle,
                                                     mublasSideMode_t side,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const double*    A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const double*    x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     double*          C,
                                                     mublas_int       ldc,
                                                     mublas_stride    stride_C,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasCdgmmStridedBatched(mublasHandle_t   handle,
                                                     mublasSideMode_t side,
                                                     mublas_int       m,
                                                     mublas_int       n,
                                                     const muComplex* A,
                                                     mublas_int       lda,
                                                     mublas_stride    stride_A,
                                                     const muComplex* x,
                                                     mublas_int       incx,
                                                     mublas_stride    stride_x,
                                                     muComplex*       C,
                                                     mublas_int       ldc,
                                                     mublas_stride    stride_C,
                                                     mublas_int       batch_count);

MUBLAS_EXPORT mublasStatus mublasZdgmmStridedBatched(mublasHandle_t         handle,
                                                     mublasSideMode_t       side,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* x,
                                                     mublas_int             incx,
                                                     mublas_stride          stride_x,
                                                     muDoubleComplex*       C,
                                                     mublas_int             ldc,
                                                     mublas_stride          stride_C,
                                                     mublas_int             batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    geam performs one of the matrix-matrix operations

        C = alpha*op( A ) + beta*op( B ),

    where op( X ) is one of

        op( X ) = X      or
        op( X ) = X**T   or
        op( X ) = X**H,

    alpha and beta are scalars, and A, B and C are matrices, with
    op( A ) an m by n matrix, op( B ) an m by n matrix, and C an m by n matrix.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A )
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B )
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    alpha     device pointer or host pointer specifying the scalar alpha.
    @param[in]
    A         device pointer storing matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[in]
    beta      device pointer or host pointer specifying the scalar beta.
    @param[in]
    B         device pointer storing matrix B.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of B.
    @param[in, out]
    C         device pointer storing matrix C.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgeam(mublasHandle_t    handle,
                                       mublasOperation_t transA,
                                       mublasOperation_t transB,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const float*      alpha,
                                       const float*      A,
                                       mublas_int        lda,
                                       const float*      beta,
                                       const float*      B,
                                       mublas_int        ldb,
                                       float*            C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasDgeam(mublasHandle_t    handle,
                                       mublasOperation_t transA,
                                       mublasOperation_t transB,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const double*     alpha,
                                       const double*     A,
                                       mublas_int        lda,
                                       const double*     beta,
                                       const double*     B,
                                       mublas_int        ldb,
                                       double*           C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasCgeam(mublasHandle_t    handle,
                                       mublasOperation_t transA,
                                       mublasOperation_t transB,
                                       mublas_int        m,
                                       mublas_int        n,
                                       const muComplex*  alpha,
                                       const muComplex*  A,
                                       mublas_int        lda,
                                       const muComplex*  beta,
                                       const muComplex*  B,
                                       mublas_int        ldb,
                                       muComplex*        C,
                                       mublas_int        ldc);

MUBLAS_EXPORT mublasStatus mublasZgeam(mublasHandle_t         handle,
                                       mublasOperation_t      transA,
                                       mublasOperation_t      transB,
                                       mublas_int             m,
                                       mublas_int             n,
                                       const muDoubleComplex* alpha,
                                       const muDoubleComplex* A,
                                       mublas_int             lda,
                                       const muDoubleComplex* beta,
                                       const muDoubleComplex* B,
                                       mublas_int             ldb,
                                       muDoubleComplex*       C,
                                       mublas_int             ldc);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    geam_batched performs one of the batched matrix-matrix operations

        C_i = alpha*op( A_i ) + beta*op( B_i )  for i = 0, 1, ... batch_count - 1

    where alpha and beta are scalars, and op(A_i), op(B_i) and C_i are m by n matrices
    and op( X ) is one of

        op( X ) = X      or
        op( X ) = X**T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A )
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B )
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    alpha     device pointer or host pointer specifying the scalar alpha.
    @param[in]
    A         device array of device pointers storing each matrix A_i on the GPU.
              Each A_i is of dimension ( lda, k ), where k is m
              when  transA == MUBLAS_OP_N and
              is  n  when  transA == MUBLAS_OP_T.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[in]
    beta      device pointer or host pointer specifying the scalar beta.
    @param[in]
    B         device array of device pointers storing each matrix B_i on the GPU.
              Each B_i is of dimension ( ldb, k ), where k is m
              when  transB == MUBLAS_OP_N and
              is  n  when  transB == MUBLAS_OP_T.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of B.
    @param[in, out]
    C         device array of device pointers storing each matrix C_i on the GPU.
              Each C_i is of dimension ( ldc, n ).
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C.

    @param[in]
    batch_count [mublas_int]
                number of instances i in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgeamBatched(mublasHandle_t     handle,
                                              mublasOperation_t  transA,
                                              mublasOperation_t  transB,
                                              mublas_int         m,
                                              mublas_int         n,
                                              const float*       alpha,
                                              const float* const A[],
                                              mublas_int         lda,
                                              const float*       beta,
                                              const float* const B[],
                                              mublas_int         ldb,
                                              float* const       C[],
                                              mublas_int         ldc,
                                              mublas_int         batch_count);

MUBLAS_EXPORT mublasStatus mublasDgeamBatched(mublasHandle_t      handle,
                                              mublasOperation_t   transA,
                                              mublasOperation_t   transB,
                                              mublas_int          m,
                                              mublas_int          n,
                                              const double*       alpha,
                                              const double* const A[],
                                              mublas_int          lda,
                                              const double*       beta,
                                              const double* const B[],
                                              mublas_int          ldb,
                                              double* const       C[],
                                              mublas_int          ldc,
                                              mublas_int          batch_count);

MUBLAS_EXPORT mublasStatus mublasCgeamBatched(mublasHandle_t         handle,
                                              mublasOperation_t      transA,
                                              mublasOperation_t      transB,
                                              mublas_int             m,
                                              mublas_int             n,
                                              const muComplex*       alpha,
                                              const muComplex* const A[],
                                              mublas_int             lda,
                                              const muComplex*       beta,
                                              const muComplex* const B[],
                                              mublas_int             ldb,
                                              muComplex* const       C[],
                                              mublas_int             ldc,
                                              mublas_int             batch_count);

MUBLAS_EXPORT mublasStatus mublasZgeamBatched(mublasHandle_t               handle,
                                              mublasOperation_t            transA,
                                              mublasOperation_t            transB,
                                              mublas_int                   m,
                                              mublas_int                   n,
                                              const muDoubleComplex*       alpha,
                                              const muDoubleComplex* const A[],
                                              mublas_int                   lda,
                                              const muDoubleComplex*       beta,
                                              const muDoubleComplex* const B[],
                                              mublas_int                   ldb,
                                              muDoubleComplex* const       C[],
                                              mublas_int                   ldc,
                                              mublas_int                   batch_count);
//! @}

/*! @{
    \brief BLAS Level 3 API

    \details
    geam_strided_batched performs one of the batched matrix-matrix operations

        C_i = alpha*op( A_i ) + beta*op( B_i )  for i = 0, 1, ... batch_count - 1

    where alpha and beta are scalars, and op(A_i), op(B_i) and C_i are m by n matrices
    and op( X ) is one of

        op( X ) = X      or
        op( X ) = X**T

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.

    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A )

    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B )

    @param[in]
    m         [mublas_int]
              matrix dimension m.

    @param[in]
    n         [mublas_int]
              matrix dimension n.

    @param[in]
    alpha     device pointer or host pointer specifying the scalar alpha.

    @param[in]
    A         device pointer to the first matrix A_0 on the GPU.
              Each A_i is of dimension ( lda, k ), where k is m
              when  transA == MUBLAS_OP_N and
              is  n  when  transA == MUBLAS_OP_T.

    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.

    @param[in]
    stride_A  [mublas_stride]
              stride from the start of one matrix (A_i) and the next one (A_i+1)

    @param[in]
    beta      device pointer or host pointer specifying the scalar beta.

    @param[in]
    B         pointer to the first matrix B_0 on the GPU.
              Each B_i is of dimension ( ldb, k ), where k is m
              when  transB == MUBLAS_OP_N and
              is  n  when  transB == MUBLAS_OP_T.

    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of B.

    @param[in]
    stride_B  [mublas_stride]
              stride from the start of one matrix (B_i) and the next one (B_i+1)

    @param[in, out]
    C         pointer to the first matrix C_0 on the GPU.
              Each C_i is of dimension ( ldc, n ).

    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C.

    @param[in]
    stride_C  [mublas_stride]
              stride from the start of one matrix (C_i) and the next one (C_i+1)

    @param[in]
    batch_count [mublas_int]
                number of instances i in the batch.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSgeamStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublasOperation_t transB,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const float*      alpha,
                                                     const float*      A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const float*      beta,
                                                     const float*      B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_B,
                                                     float*            C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_C,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasDgeamStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublasOperation_t transB,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const double*     alpha,
                                                     const double*     A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const double*     beta,
                                                     const double*     B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_B,
                                                     double*           C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_C,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasCgeamStridedBatched(mublasHandle_t    handle,
                                                     mublasOperation_t transA,
                                                     mublasOperation_t transB,
                                                     mublas_int        m,
                                                     mublas_int        n,
                                                     const muComplex*  alpha,
                                                     const muComplex*  A,
                                                     mublas_int        lda,
                                                     mublas_stride     stride_A,
                                                     const muComplex*  beta,
                                                     const muComplex*  B,
                                                     mublas_int        ldb,
                                                     mublas_stride     stride_B,
                                                     muComplex*        C,
                                                     mublas_int        ldc,
                                                     mublas_stride     stride_C,
                                                     mublas_int        batch_count);

MUBLAS_EXPORT mublasStatus mublasZgeamStridedBatched(mublasHandle_t         handle,
                                                     mublasOperation_t      transA,
                                                     mublasOperation_t      transB,
                                                     mublas_int             m,
                                                     mublas_int             n,
                                                     const muDoubleComplex* alpha,
                                                     const muDoubleComplex* A,
                                                     mublas_int             lda,
                                                     mublas_stride          stride_A,
                                                     const muDoubleComplex* beta,
                                                     const muDoubleComplex* B,
                                                     mublas_int             ldb,
                                                     mublas_stride          stride_B,
                                                     muDoubleComplex*       C,
                                                     mublas_int             ldc,
                                                     mublas_stride          stride_C,
                                                     mublas_int             batch_count);
//! @}

/*
 * ===========================================================================
 *    BLAS extensions
 * ===========================================================================
 */

/*! @{
    \brief BLAS EX API

    \details
    gemm_ex performs one of the matrix-matrix operations

        D = alpha*op( A )*op( B ) + beta*C,

    where op( X ) is one of

        op( X ) = X      or
        op( X ) = X**T   or
        op( X ) = X**H,

    alpha and beta are scalars, and A, B, C, and D are matrices, with
    op( A ) an m by k matrix, op( B ) a k by n matrix and C and D are m by n matrices.
    C and D may point to the same matrix if their parameters are identical.

    Supported types are as follows:
        - MUSA_R_64F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_32F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_16F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_16F = a_type = b_type = c_type = d_type; MUSA_R_32F =
   compute_type
        - MUSA_R_16F = a_type = b_type; MUSA_R_32F = c_type = d_type =
   compute_type
        - MUSA_R_16BF = a_type = b_type = c_type = d_type; MUSA_R_32F =
   compute_type
        - MUSA_R_16BF = a_type = b_type; MUSA_R_32F = c_type = d_type =
   compute_type
        - MUSA_R_8I = a_type = b_type; MUSA_R_32I = c_type = d_type =
   compute_type
        - MUSA_C_32F  = a_type = b_type = c_type = d_type = compute_type
        - MUSA_C_64F  = a_type = b_type = c_type = d_type = compute_type

    ROCm 4.2 supports two different versions of a = b = i8_r (in) and c = d = i32_r (out):
        - Both versions are MUSA_R_8I = a_type = b_type; MUSA_R_32I =
   c_type = d_type = compute_type, in addition to a last flag param indicating packing input or not.

        - Without setting the last param 'flags' (default=none), this is supported for gfx908 or
   later GPUs only. Input a/b won't be packed into int8x4. So the following size restrictions and
   packing pseudo-code is not neccessary.

        - Set the last param 'flags' |= MUBLAS_GEMM_FLAGS_PACK_INT8x4. Input a/b would be packed
   into int8x4, and this will impose some size restrictions on A or B (See below.) For GPUs before
   gfx908, only packed-int8 version is supported so this flag and packing is required, while
   gfx908 GPUs support both versions.

    Below are restrictions for MUSA_R_8I = a_type = b_type; MUSA_R_32I =
   c_type = d_type = compute_type; flags |= MUBLAS_GEMM_FLAGS_PACK_INT8x4:
        - k must be a multiple of 4
        - lda must be a multiple of 4 if transA == MUBLAS_OP_T
        - ldb must be a multiple of 4 if transB == MUBLAS_OP_N
        - for transA == MUBLAS_OP_N or transB == MUBLAS_OP_T the matrices
   A and B must
          have each 4 consecutive values in the k dimension packed. This packing can be achieved
   with the following
          pseudo-code. The code assumes the original matrices are in A and B, and the packed
   matrices are A_packed
          and B_packed. The size of the A_packed matrix is the same as the size of the A matrix, and
   the size of
          the B_packed matrix is the same as the size of the B matrix.

    @code
    if(transA == MUBLAS_OP_N)
    {
        int nb = 4;
        for(int i_m = 0; i_m < m; i_m++)
        {
            for(int i_k = 0; i_k < k; i_k++)
            {
                A_packed[i_k % nb + (i_m + (i_k / nb) * lda) * nb] = A[i_m + i_k * lda];
            }
        }
    }
    else
    {
        A_packed = A;
    }
    if(transB == MUBLAS_OP_T)
    {
        int nb = 4;
        for(int i_n = 0; i_n < m; i_n++)
        {
            for(int i_k = 0; i_k < k; i_k++)
            {
                B_packed[i_k % nb + (i_n + (i_k / nb) * ldb) * nb] = B[i_n + i_k * ldb];
            }
        }
    }
    else
    {
        B_packed = B;
    }
    @endcode

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A ).
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B ).
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    k         [mublas_int]
              matrix dimension k.
    @param[in]
    alpha     [const void *]
              device pointer or host pointer specifying the scalar alpha. Same datatype as compute_type.
    @param[in]
    a         [void *]
              device pointer storing matrix A.
    @param[in]
    a_type    [musaDataType_t]
              specifies the datatype of matrix A.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of A.
    @param[in]
    b         [void *]
              device pointer storing matrix B.
    @param[in]
    b_type    [musaDataType_t]
              specifies the datatype of matrix B.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of B.
    @param[in]
    beta      [const void *]
              device pointer or host pointer specifying the scalar beta. Same datatype as compute_type.
    @param[in]
    c         [void *]
              device pointer storing matrix C.
    @param[in]
    c_type    [musaDataType_t]
              specifies the datatype of matrix C.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of C.
    @param[out]
    d         [void *]
              device pointer storing matrix D.
              If d and c pointers are to the same matrix then d_type must equal c_type and ldd must equal ldc
              or the respective invalid status will be returned.
    @param[in]
    d_type    [musaDataType_t]
              specifies the datatype of matrix D.
    @param[in]
    ldd       [mublas_int]
              specifies the leading dimension of D.
    @param[in]
    compute_type
              [musaDataType_t]
              specifies the datatype of computation.
    @param[in]
    algo      [mublasGemmAlgo_t]
              enumerant specifying the algorithm type.
    @param[in]
    solution_index
              [int32_t]
              reserved for future use.
    @param[in]
    flags     [uint32_t]
              optional gemm flags.

    ********************************************************************/

#ifdef __cplusplus
}
#endif

MUBLAS_EXPORT mublasStatus mublasGemmEx(mublasHandle_t    handle,
                                        mublasOperation_t transA,
                                        mublasOperation_t transB,
                                        mublas_int        m,
                                        mublas_int        n,
                                        mublas_int        k,
                                        const void*       alpha,
                                        const void*       a,
                                        musaDataType_t    a_type,
                                        mublas_int        lda,
                                        const void*       b,
                                        musaDataType_t    b_type,
                                        mublas_int        ldb,
                                        const void*       beta,
                                        void*             c,
                                        musaDataType_t    c_type,
                                        mublas_int        ldc,
                                        musaDataType_t    compute_type,
                                        mublasGemmAlgo_t  algo);

MUBLAS_EXPORT mublasStatus mublasGemmEx(mublasHandle_t      handle,
                                        mublasOperation_t   transA,
                                        mublasOperation_t   transB,
                                        mublas_int          m,
                                        mublas_int          n,
                                        mublas_int          k,
                                        const void*         alpha,
                                        const void*         a,
                                        musaDataType_t      a_type,
                                        mublas_int          lda,
                                        const void*         b,
                                        musaDataType_t      b_type,
                                        mublas_int          ldb,
                                        const void*         beta,
                                        void*               c,
                                        musaDataType_t      c_type,
                                        mublas_int          ldc,
                                        mublasComputeType_t compute_type,
                                        mublasGemmAlgo_t    algo);

/*! @{
    \brief BLAS EX API

    \details
    gemm_batched_ex performs one of the batched matrix-matrix operations
        D_i = alpha*op(A_i)*op(B_i) + beta*C_i, for i = 1, ..., batch_count.
    where op( X ) is one of
        op( X ) = X      or
        op( X ) = X**T   or
        op( X ) = X**H,
    alpha and beta are scalars, and A, B, C, and D are batched pointers to matrices, with
    op( A ) an m by k by batch_count batched matrix,
    op( B ) a k by n by batch_count batched matrix and
    C and D are m by n by batch_count batched matrices.
    The batched matrices are an array of pointers to matrices.
    The number of pointers to matrices is batch_count.
    C and D may point to the same matrices if their parameters are identical.

    Supported types are as follows:
        - MUSA_R_64F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_32F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_16F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_16F = a_type = b_type = c_type = d_type; MUSA_R_32F =
   compute_type
        - MUSA_R_16BF = a_type = b_type = c_type = d_type; MUSA_R_32F =
   compute_type
        - MUSA_R_8I = a_type = b_type; MUSA_R_32I = c_type = d_type =
   compute_type
        - MUSA_C_32F  = a_type = b_type = c_type = d_type = compute_type
        - MUSA_C_64F  = a_type = b_type = c_type = d_type = compute_type

    ROCm 4.2 supports two different versions of a = b = i8_r (in) and c = d = i32_r (out):
        - Both versions are MUSA_R_8I = a_type = b_type; MUSA_R_32I =
   c_type = d_type = compute_type, in addition to a last flag param indicating packing input or not.

        - Without setting the last param 'flags' (default=none), this is supported for gfx908 or
   later GPUs only. Input a/b won't be packed into int8x4. So the following size restrictions and
   packing pseudo-code is not neccessary.

        - Set the last param 'flags' |= MUBLAS_GEMM_FLAGS_PACK_INT8x4. Input a/b would be packed
   into int8x4, and this will impose some size restrictions on A or B (See below.) For GPUs before
   gfx908, only packed-int8 version is supported so this flag and packing is required, while
   gfx908 GPUs support both versions.

    Below are restrictions for MUSA_R_8I = a_type = b_type; MUSA_R_32I =
   c_type = d_type = compute_type; flags |= MUBLAS_GEMM_FLAGS_PACK_INT8x4:
        - k must be a multiple of 4
        - lda must be a multiple of 4 if transA == MUBLAS_OP_T
        - ldb must be a multiple of 4 if transB == MUBLAS_OP_N
        - for transA == MUBLAS_OP_N or transB == MUBLAS_OP_T the matrices
   A and B must
          have each 4 consecutive values in the k dimension packed. This packing can be achieved
   with the following
          pseudo-code. The code assumes the original matrices are in A and B, and the packed
   matrices are A_packed
          and B_packed. The size of the A_packed matrix is the same as the size of the A matrix, and
   the size of
          the B_packed matrix is the same as the size of the B matrix.

    @code
    if(transA == MUBLAS_OP_N)
    {
        int nb = 4;
        for(int i_m = 0; i_m < m; i_m++)
        {
            for(int i_k = 0; i_k < k; i_k++)
            {
                A_packed[i_k % nb + (i_m + (i_k / nb) * lda) * nb] = A[i_m + i_k * lda];
            }
        }
    }
    else
    {
        A_packed = A;
    }
    if(transB == MUBLAS_OP_T)
    {
        int nb = 4;
        for(int i_n = 0; i_n < m; i_n++)
        {
            for(int i_k = 0; i_k < k; i_k++)
            {
                B_packed[i_k % nb + (i_n + (i_k / nb) * ldb) * nb] = B[i_n + i_k * ldb];
            }
        }
    }
    else
    {
        B_packed = B;
    }
    @endcode
    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A ).
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B ).
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    k         [mublas_int]
              matrix dimension k.
    @param[in]
    alpha     [const void *]
              device pointer or host pointer specifying the scalar alpha. Same datatype as compute_type.
    @param[in]
    a         [void *]
              device pointer storing array of pointers to each matrix A_i.
    @param[in]
    a_type    [musaDataType_t]
              specifies the datatype of each matrix A_i.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    b         [void *]
              device pointer storing array of pointers to each matrix B_i.
    @param[in]
    b_type    [musaDataType_t]
              specifies the datatype of each matrix B_i.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of each B_i.
    @param[in]
    beta      [const void *]
              device pointer or host pointer specifying the scalar beta. Same datatype as compute_type.
    @param[in]
    c         [void *]
              device array of device pointers to each matrix C_i.
    @param[in]
    c_type    [musaDataType_t]
              specifies the datatype of each matrix C_i.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of each C_i.
    @param[out]
    d         [void *]
              device array of device pointers to each matrix D_i.
              If d and c are the same array of matrix pointers then d_type must equal c_type and ldd must equal ldc
              or the respective invalid status will be returned.
    @param[in]
    d_type    [musaDataType_t]
              specifies the datatype of each matrix D_i.
    @param[in]
    ldd       [mublas_int]
              specifies the leading dimension of each D_i.
    @param[in]
    batch_count
              [mublas_int]
              number of gemm operations in the batch.
    @param[in]
    compute_type
              [musaDataType_t]
              specifies the datatype of computation.
    @param[in]
    algo      [mublasGemmAlgo_t]
              enumerant specifying the algorithm type.
    @param[in]
    solution_index
              [int32_t]
              reserved for future use.
    @param[in]
    flags     [uint32_t]
              optional gemm flags.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasGemmBatchedEx(mublasHandle_t    handle,
                                               mublasOperation_t transA,
                                               mublasOperation_t transB,
                                               mublas_int        m,
                                               mublas_int        n,
                                               mublas_int        k,
                                               const void*       alpha,
                                               const void* const a[],
                                               musaDataType_t    a_type,
                                               mublas_int        lda,
                                               const void* const b[],
                                               musaDataType_t    b_type,
                                               mublas_int        ldb,
                                               const void*       beta,
                                               void* const       c[],
                                               musaDataType_t    c_type,
                                               mublas_int        ldc,
                                               mublas_int        batch_count,
                                               musaDataType_t    compute_type,
                                               mublasGemmAlgo_t  algo);

MUBLAS_EXPORT mublasStatus mublasGemmBatchedEx(mublasHandle_t      handle,
                                               mublasOperation_t   transA,
                                               mublasOperation_t   transB,
                                               mublas_int          m,
                                               mublas_int          n,
                                               mublas_int          k,
                                               const void*         alpha,
                                               const void* const   a[],
                                               musaDataType_t      a_type,
                                               mublas_int          lda,
                                               const void* const   b[],
                                               musaDataType_t      b_type,
                                               mublas_int          ldb,
                                               const void*         beta,
                                               void* const         c[],
                                               musaDataType_t      c_type,
                                               mublas_int          ldc,
                                               mublas_int          batch_count,
                                               mublasComputeType_t compute_type,
                                               mublasGemmAlgo_t    algo);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    gemm_strided_batched_ex performs one of the strided_batched matrix-matrix operations

        D_i = alpha*op(A_i)*op(B_i) + beta*C_i, for i = 1, ..., batch_count

    where op( X ) is one of

        op( X ) = X      or
        op( X ) = X**T   or
        op( X ) = X**H,

    alpha and beta are scalars, and A, B, C, and D are strided_batched matrices, with
    op( A ) an m by k by batch_count strided_batched matrix,
    op( B ) a k by n by batch_count strided_batched matrix and
    C and D are m by n by batch_count strided_batched matrices.
    C and D may point to the same matrices if their parameters are identical.

    The strided_batched matrices are multiple matrices separated by a constant stride.
    The number of matrices is batch_count.

    Supported types are as follows:
        - MUSA_R_64F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_32F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_16F = a_type = b_type = c_type = d_type = compute_type
        - MUSA_R_16F = a_type = b_type = c_type = d_type; MUSA_R_32F =
   compute_type
        - MUSA_R_16BF = a_type = b_type = c_type = d_type; MUSA_R_32F =
   compute_type
        - MUSA_R_8I = a_type = b_type; MUSA_R_32I = c_type = d_type =
   compute_type
        - MUSA_C_32F  = a_type = b_type = c_type = d_type = compute_type
        - MUSA_C_64F  = a_type = b_type = c_type = d_type = compute_type

    ROCm 4.2 supports two different versions of a = b = i8_r (in) and c = d = i32_r (out):
        - Both versions are MUSA_R_8I = a_type = b_type; MUSA_R_32I =
   c_type = d_type = compute_type, in addition to a last flag param indicating packing input or not.

        - Without setting the last param 'flags' (default=none), this is supported for gfx908 or
   later GPUs only. Input a/b won't be packed into int8x4. So the following size restrictions and
   packing pseudo-code is not neccessary.

        - Set the last param 'flags' |= MUBLAS_GEMM_FLAGS_PACK_INT8x4. Input a/b would be packed
   into int8x4, and this will impose some size restrictions on A or B (See below.) For GPUs before
   gfx908, only packed-int8 version is supported so this flag and packing is required, while
   gfx908 GPUs support both versions.

    Below are restrictions for MUSA_R_8I = a_type = b_type; MUSA_R_32I =
   c_type = d_type = compute_type; flags |= MUBLAS_GEMM_FLAGS_PACK_INT8x4:
        - k must be a multiple of 4
        - lda must be a multiple of 4 if transA == MUBLAS_OP_T
        - ldb must be a multiple of 4 if transB == MUBLAS_OP_N
        - for transA == MUBLAS_OP_N or transB == MUBLAS_OP_T the matrices
   A and B must
          have each 4 consecutive values in the k dimension packed. This packing can be achieved
   with the following
          pseudo-code. The code assumes the original matrices are in A and B, and the packed
   matrices are A_packed
          and B_packed. The size of the A_packed matrix is the same as the size of the A matrix, and
   the size of
          the B_packed matrix is the same as the size of the B matrix.

    @code
    if(transA == MUBLAS_OP_N)
    {
        int nb = 4;
        for(int i_m = 0; i_m < m; i_m++)
        {
            for(int i_k = 0; i_k < k; i_k++)
            {
                A_packed[i_k % nb + (i_m + (i_k / nb) * lda) * nb] = A[i_m + i_k * lda];
            }
        }
    }
    else
    {
        A_packed = A;
    }
    if(transB == MUBLAS_OP_T)
    {
        int nb = 4;
        for(int i_n = 0; i_n < m; i_n++)
        {
            for(int i_k = 0; i_k < k; i_k++)
            {
                B_packed[i_k % nb + (i_n + (i_k / nb) * ldb) * nb] = B[i_n + i_k * ldb];
            }
        }
    }
    else
    {
        B_packed = B;
    }
    @endcode

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    transA    [mublasOperation_t]
              specifies the form of op( A ).
    @param[in]
    transB    [mublasOperation_t]
              specifies the form of op( B ).
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    k         [mublas_int]
              matrix dimension k.
    @param[in]
    alpha     [const void *]
              device pointer or host pointer specifying the scalar alpha. Same datatype as compute_type.
    @param[in]
    a         [void *]
              device pointer pointing to first matrix A_1.
    @param[in]
    a_type    [musaDataType_t]
              specifies the datatype of each matrix A_i.
    @param[in]
    lda       [mublas_int]
              specifies the leading dimension of each A_i.
    @param[in]
    stride_a  [mublas_stride]
              specifies stride from start of one A_i matrix to the next A_(i + 1).
    @param[in]
    b         [void *]
              device pointer pointing to first matrix B_1.
    @param[in]
    b_type    [musaDataType_t]
              specifies the datatype of each matrix B_i.
    @param[in]
    ldb       [mublas_int]
              specifies the leading dimension of each B_i.
    @param[in]
    stride_b  [mublas_stride]
              specifies stride from start of one B_i matrix to the next B_(i + 1).
    @param[in]
    beta      [const void *]
              device pointer or host pointer specifying the scalar beta. Same datatype as compute_type.
    @param[in]
    c         [void *]
              device pointer pointing to first matrix C_1.
    @param[in]
    c_type    [musaDataType_t]
              specifies the datatype of each matrix C_i.
    @param[in]
    ldc       [mublas_int]
              specifies the leading dimension of each C_i.
    @param[in]
    stride_c  [mublas_stride]
              specifies stride from start of one C_i matrix to the next C_(i + 1).
    @param[out]
    d         [void *]
              device pointer storing each matrix D_i.
              If d and c pointers are to the same matrix then d_type must equal c_type and ldd must equal ldc
              and stride_d must equal stride_c or the respective invalid status will be returned.
    @param[in]
    d_type    [musaDataType_t]
              specifies the datatype of each matrix D_i.
    @param[in]
    ldd       [mublas_int]
              specifies the leading dimension of each D_i.
    @param[in]
    stride_d  [mublas_stride]
              specifies stride from start of one D_i matrix to the next D_(i + 1).
    @param[in]
    batch_count
              [mublas_int]
              number of gemm operations in the batch.
    @param[in]
    compute_type
              [musaDataType_t]
              specifies the datatype of computation.
    @param[in]
    algo      [mublasGemmAlgo_t]
              enumerant specifying the algorithm type.
    @param[in]
    solution_index
              [int32_t]
              reserved for future use.
    @param[in]
    flags     [uint32_t]
              optional gemm flags.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasGemmStridedBatchedEx(mublasHandle_t    handle,
                                                      mublasOperation_t transA,
                                                      mublasOperation_t transB,
                                                      mublas_int        m,
                                                      mublas_int        n,
                                                      mublas_int        k,
                                                      const void*       alpha,
                                                      const void*       a,
                                                      musaDataType_t    a_type,
                                                      mublas_int        lda,
                                                      mublas_stride     stride_a,
                                                      const void*       b,
                                                      musaDataType_t    b_type,
                                                      mublas_int        ldb,
                                                      mublas_stride     stride_b,
                                                      const void*       beta,
                                                      void*             c,
                                                      musaDataType_t    c_type,
                                                      mublas_int        ldc,
                                                      mublas_stride     stride_c,
                                                      mublas_int        batch_count,
                                                      musaDataType_t    compute_type,
                                                      mublasGemmAlgo_t  algo);

MUBLAS_EXPORT mublasStatus mublasGemmStridedBatchedEx(mublasHandle_t      handle,
                                                      mublasOperation_t   transA,
                                                      mublasOperation_t   transB,
                                                      mublas_int          m,
                                                      mublas_int          n,
                                                      mublas_int          k,
                                                      const void*         alpha,
                                                      const void*         a,
                                                      musaDataType_t      a_type,
                                                      mublas_int          lda,
                                                      mublas_stride       stride_a,
                                                      const void*         b,
                                                      musaDataType_t      b_type,
                                                      mublas_int          ldb,
                                                      mublas_stride       stride_b,
                                                      const void*         beta,
                                                      void*               c,
                                                      musaDataType_t      c_type,
                                                      mublas_int          ldc,
                                                      mublas_stride       stride_c,
                                                      mublas_int          batch_count,
                                                      mublasComputeType_t compute_type,
                                                      mublasGemmAlgo_t    algo);

#ifdef __cplusplus
extern "C" {
#endif
//! @}

/*! For backward compatiblity, unused workspace_size and workspace arguments are ignored */
// clang-format off
// #define mublasGemmStridedBatchedEx(handle,         \
//                                         transA,         \
//                                         transB,        \
//                                         m,              \
//                                         n,              \
//                                         k,              \
//                                         alpha,          \
//                                         a,              \
//                                         a_type,         \
//                                         lda,            \
//                                         stride_a,       \
//                                         b,              \
//                                         b_type,         \
//                                         ldb,            \
//                                         stride_b,       \
//                                         beta,           \
//                                         c,              \
//                                         c_type,         \
//                                         ldc,            \
//                                         stride_c,       \
//                                         batch_count,    \
//                                         compute_type,   \
//                                         algo,           \
//                                         ...)            \
//                                         MUBLAS_VA_OPT_PRAGMA(GCC warning "mublasGemmStridedBatchedEx: The workspace_size and workspace arguments are obsolete, and will be ignored", __VA_ARGS__) \
//         mublasGemmStridedBatchedEx(handle,         \
//                                         transA,         \
//                                         transB,        \
//                                         m,              \
//                                         n,              \
//                                         k,              \
//                                         alpha,          \
//                                         a,              \
//                                         a_type,         \
//                                         lda,            \
//                                         stride_a,       \
//                                         b,              \
//                                         b_type,         \
//                                         ldb,            \
//                                         stride_b,       \
//                                         beta,           \
//                                         c,              \
//                                         c_type,         \
//                                         ldc,            \
//                                         stride_c,       \
//                                         batch_count,    \
//                                         compute_type,   \
//                                         algo)

// clang-format on

/*! @{
    \brief BLAS EX API

    \details
    gemm_ext2 performs the matrix-matrix operations

        D = alpha * A * B  + beta * C,

    alpha and beta are scalars, and A, B, C, and D are matrices, with A a m by k
    matrtix, B a k by n matrix, and C and D are m by n matrices. Each matrix A, B, C, D
    has independent row and column strides.

    This is a beta feature.

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    m         [mublas_int]
              matrix dimension m.
    @param[in]
    n         [mublas_int]
              matrix dimension n.
    @param[in]
    k         [mublas_int]
              matrix dimension k.
    @param[in]
    alpha     [const void *]
              device pointer or host pointer specifying the scalar alpha. Same datatype as compute_type.
    @param[in]
    a         [void *]
              device pointer storing matrix A.
    @param[in]
    a_type    [musaDataType_t]
              specifies the datatype of matrix A.
    @param[in]
    row_stride_a [mublas_int]
              specifies the row stride of A.
    @param[in]
    col_stride_a [mublas_int]
              specifies the column stride of A.
    @param[in]
    b         [void *]
              device pointer storing matrix B.
    @param[in]
    b_type    [musaDataType_t]
              specifies the datatype of matrix B.
    @param[in]
    row_stride_b    [mublas_int]
              specifies the row stride of B.
    @param[in]
    col_stride_b    [mublas_int]
              specifies the column stride of B.
    @param[in]
    beta      [const void *]
              device pointer or host pointer specifying the scalar beta. Same datatype as compute_type.
    @param[in]
    c         [void *]
              device pointer storing matrix C.
    @param[in]
    c_type    [musaDataType_t]
              specifies the datatype of matrix C.
    @param[in]
    row_stride_c [mublas_int]
              specifies the row stride of C.
    @param[in]
    col_stride_c [mublas_int]
              specifies the column stride of C.
    @param[out]
    d         [void *]
              device pointer storing matrix D.
    @param[in]
    d_type    [musaDataType_t]
              specifies the datatype of matrix D.
    @param[in]
    row_stride_d [mublas_int]
              specifies the row stride of D.
    @param[in]
    col_stride_d [mublas_int]
              specifies the column stride of D.
    @param[in]
    compute_type
              [musaDataType_t]
              specifies the datatype of computation.
    @param[in]
    algo      [mublasGemmAlgo_t]
              enumerant specifying the algorithm type.
    @param[in]
    solution_index
              [int32_t]
              reserved for future use.
    @param[in]
    flags     [uint32_t]
              optional gemm flags.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasGemmExt2(mublasHandle_t   handle,
                                          mublas_int       m,
                                          mublas_int       n,
                                          mublas_int       k,
                                          const void*      alpha,
                                          const void*      a,
                                          musaDataType_t   a_type,
                                          mublas_stride    row_stride_a,
                                          mublas_stride    col_stride_a,
                                          const void*      b,
                                          musaDataType_t   b_type,
                                          mublas_stride    row_stride_b,
                                          mublas_stride    col_stride_b,
                                          const void*      beta,
                                          const void*      c,
                                          musaDataType_t   c_type,
                                          mublas_stride    row_stride_c,
                                          mublas_stride    col_stride_c,
                                          void*            d,
                                          musaDataType_t   d_type,
                                          mublas_stride    row_stride_d,
                                          mublas_stride    col_stride_d,
                                          musaDataType_t   compute_type,
                                          mublasGemmAlgo_t algo,
                                          int32_t          solution_index,
                                          uint32_t         flags);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    trsm_ex solves

        op(A)*X = alpha*B or X*op(A) = alpha*B,

    where alpha is a scalar, X and B are m by n matrices,
    A is triangular matrix and op(A) is one of

        op( A ) = A   or   op( A ) = A^T   or   op( A ) = A^H.

    The matrix X is overwritten on B.

    This function gives the user the ability to reuse the invA matrix between runs.
    If invA == NULL, mublas_trsm_ex will automatically calculate invA on every run.

    Setting up invA:
    The accepted invA matrix consists of the packed 128x128 inverses of the diagonal blocks of
    matrix A, followed by any smaller diagonal block that remains.
    To set up invA it is recommended that mublas_trtri_batched be used with matrix A as the input.

    Device memory of size 128 x k should be allocated for invA ahead of time, where k is m when
    MUBLAS_SIDE_LEFT and is n when MUBLAS_SIDE_RIGHT. The actual number of elements in invA
    should be passed as invA_size.

    To begin, mublas_trtri_batched must be called on the full 128x128 sized diagonal blocks of
    matrix A. Below are the restricted parameters:
      - n = 128
      - ldinvA = 128
      - stride_invA = 128x128
      - batch_count = k / 128,

    Then any remaining block may be added:
      - n = k % 128
      - invA = invA + stride_invA * previous_batch_count
      - ldinvA = 128
      - batch_count = 1

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:       op(A)*X = alpha*B.
            MUBLAS_SIDE_RIGHT:      X*op(A) = alpha*B.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  A is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  A is a lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            transB:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     A is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  A is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of B. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of B. n >= 0.

    @param[in]
    alpha   [void *]
            device pointer or host pointer specifying the scalar alpha. When alpha is
            &zero then A is not referenced, and B need not be set before
            entry.

    @param[in]
    A       [void *]
            device pointer storing matrix A.
            of dimension ( lda, k ), where k is m
            when MUBLAS_SIDE_LEFT and
            is n when MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side = MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in, out]
    B       [void *]
            device pointer storing matrix B.
            B is of dimension ( ldb, n ).
            Before entry, the leading m by n part of the array B must
            contain the right-hand side matrix B, and on exit is
            overwritten by the solution matrix X.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of B. ldb >= max( 1, m ).

    @param[in]
    invA    [void *]
            device pointer storing the inverse diagonal blocks of A.
            invA is of dimension ( ld_invA, k ), where k is m
            when MUBLAS_SIDE_LEFT and
            is n when MUBLAS_SIDE_RIGHT.
            ld_invA must be equal to 128.

    @param[in]
    invA_size [mublas_int]
            invA_size specifies the number of elements of device memory in invA.

    @param[in]
    compute_type [musaDataType_t]
            specifies the datatype of computation

    ********************************************************************/

MUBLAS_EXPORT mublasStatus mublas_trsm_ex(mublasHandle_t    handle,
                                          mublasSideMode_t  side,
                                          mublasFillMode_t  uplo,
                                          mublasOperation_t transA,
                                          mublasDiagType_t  diag,
                                          mublas_int        m,
                                          mublas_int        n,
                                          const void*       alpha,
                                          const void*       A,
                                          mublas_int        lda,
                                          void*             B,
                                          mublas_int        ldb,
                                          const void*       invA,
                                          mublas_int        invA_size,
                                          musaDataType_t    compute_type);
//! @}

/*! For backward compatiblity, option, x_temp_size and x_temp_workspace arguments are ignored */
// clang-format off
#define mublas_trsm_ex(handle,       \
                        side,         \
                        uplo,         \
                        transA,       \
                        diag,         \
                        m,            \
                        n,            \
                        alpha,        \
                        A,            \
                        lda,          \
                        B,            \
                        ldb,          \
                        invA,         \
                        invA_size,    \
                        compute_type, \
                        ...)          \
                        MUBLAS_VA_OPT_PRAGMA(GCC warning "mublas_trsm_ex: The option, x_temp_size and x_temp_workspace arguments are obsolete, and will be ignored", __VA_ARGS__) \
        mublas_trsm_ex(handle,       \
                        side,         \
                        uplo,         \
                        transA,       \
                        diag,         \
                        m,            \
                        n,            \
                        alpha,        \
                        A,            \
                        lda,          \
                        B,            \
                        ldb,          \
                        invA,         \
                        invA_size,    \
                        compute_type)
// clang-format on

/*! @{
    \brief BLAS EX API

    \details
    trsm_batched_ex solves

        op(A_i)*X_i = alpha*B_i or X_i*op(A_i) = alpha*B_i,

    for i = 1, ..., batch_count; and where alpha is a scalar, X and B are arrays of m by n matrices,
    A is an array of triangular matrix and each op(A_i) is one of

        op( A_i ) = A_i   or   op( A_i ) = A_i^T   or   op( A_i ) = A_i^H.

    Each matrix X_i is overwritten on B_i.

    This function gives the user the ability to reuse the invA matrix between runs.
    If invA == NULL, mublas_trsm_batched_ex will automatically calculate each invA_i on every run.

    Setting up invA:
    Each accepted invA_i matrix consists of the packed 128x128 inverses of the diagonal blocks of
    matrix A_i, followed by any smaller diagonal block that remains.
    To set up each invA_i it is recommended that mublas_trtri_batched be used with matrix A_i as the input.
    invA is an array of pointers of batch_count length holding each invA_i.

    Device memory of size 128 x k should be allocated for each invA_i ahead of time, where k is m when
    MUBLAS_SIDE_LEFT and is n when MUBLAS_SIDE_RIGHT. The actual number of elements in each invA_i
    should be passed as invA_size.

    To begin, mublas_trtri_batched must be called on the full 128x128 sized diagonal blocks of each
    matrix A_i. Below are the restricted parameters:
      - n = 128
      - ldinvA = 128
      - stride_invA = 128x128
      - batch_count = k / 128,

    Then any remaining block may be added:
      - n = k % 128
      - invA = invA + stride_invA * previous_batch_count
      - ldinvA = 128
      - batch_count = 1

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:       op(A)*X = alpha*B.
            MUBLAS_SIDE_RIGHT:      X*op(A) = alpha*B.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  each A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  each A_i is a lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            transB:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  each A_i is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of each B_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of each B_i. n >= 0.

    @param[in]
    alpha   [void *]
            device pointer or host pointer alpha specifying the scalar alpha. When alpha is
            &zero then A is not referenced, and B need not be set before
            entry.

    @param[in]
    A       [void *]
            device array of device pointers storing each matrix A_i.
            each A_i is of dimension ( lda, k ), where k is m
            when MUBLAS_SIDE_LEFT and
            is n when MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of each A_i.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side = MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in, out]
    B       [void *]
            device array of device pointers storing each matrix B_i.
            each B_i is of dimension ( ldb, n ).
            Before entry, the leading m by n part of the array B_i must
            contain the right-hand side matrix B_i, and on exit is
            overwritten by the solution matrix X_i

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of each B_i. ldb >= max( 1, m ).

    @param[in]
    batch_count [mublas_int]
            specifies how many batches.

    @param[in]
    invA    [void *]
            device array of device pointers storing the inverse diagonal blocks of each A_i.
            each invA_i is of dimension ( ld_invA, k ), where k is m
            when MUBLAS_SIDE_LEFT and
            is n when MUBLAS_SIDE_RIGHT.
            ld_invA must be equal to 128.

    @param[in]
    invA_size [mublas_int]
            invA_size specifies the number of elements of device memory in each invA_i.

    @param[in]
    compute_type [musaDataType_t]
            specifies the datatype of computation

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_trsm_batched_ex(mublasHandle_t    handle,
                                                  mublasSideMode_t  side,
                                                  mublasFillMode_t  uplo,
                                                  mublasOperation_t transA,
                                                  mublasDiagType_t  diag,
                                                  mublas_int        m,
                                                  mublas_int        n,
                                                  const void*       alpha,
                                                  const void*       A,
                                                  mublas_int        lda,
                                                  void*             B,
                                                  mublas_int        ldb,
                                                  mublas_int        batch_count,
                                                  const void*       invA,
                                                  mublas_int        invA_size,
                                                  musaDataType_t    compute_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    trsm_strided_batched_ex solves

        op(A_i)*X_i = alpha*B_i or X_i*op(A_i) = alpha*B_i,

    for i = 1, ..., batch_count; and where alpha is a scalar, X and B are strided batched m by n matrices,
    A is a strided batched triangular matrix and op(A_i) is one of

        op( A_i ) = A_i   or   op( A_i ) = A_i^T   or   op( A_i ) = A_i^H.

    Each matrix X_i is overwritten on B_i.

    This function gives the user the ability to reuse each invA_i matrix between runs.
    If invA == NULL, mublas_trsm_batched_ex will automatically calculate each invA_i on every run.

    Setting up invA:
    Each accepted invA_i matrix consists of the packed 128x128 inverses of the diagonal blocks of
    matrix A_i, followed by any smaller diagonal block that remains.
    To set up invA_i it is recommended that mublas_trtri_batched be used with matrix A_i as the input.
    invA is a contiguous piece of memory holding each invA_i.

    Device memory of size 128 x k should be allocated for each invA_i ahead of time, where k is m when
    MUBLAS_SIDE_LEFT and is n when MUBLAS_SIDE_RIGHT. The actual number of elements in each invA_i
    should be passed as invA_size.

    To begin, mublas_trtri_batched must be called on the full 128x128 sized diagonal blocks of each
    matrix A_i. Below are the restricted parameters:
      - n = 128
      - ldinvA = 128
      - stride_invA = 128x128
      - batch_count = k / 128,

    Then any remaining block may be added:
      - n = k % 128
      - invA = invA + stride_invA * previous_batch_count
      - ldinvA = 128
      - batch_count = 1

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.

    @param[in]
    side    [mublasSideMode_t]
            MUBLAS_SIDE_LEFT:       op(A)*X = alpha*B.
            MUBLAS_SIDE_RIGHT:      X*op(A) = alpha*B.

    @param[in]
    uplo    [mublasFillMode_t]
            MUBLAS_FILL_MODE_UPPER:  each A_i is an upper triangular matrix.
            MUBLAS_FILL_MODE_LOWER:  each A_i is a lower triangular matrix.

    @param[in]
    transA  [mublasOperation_t]
            transB:    op(A) = A.
            MUBLAS_OP_T:      op(A) = A^T.
            MUBLAS_OP_C:  op(A) = A^H.

    @param[in]
    diag    [mublasDiagType_t]
            MUBLAS_DIAG_UNIT:     each A_i is assumed to be unit triangular.
            MUBLAS_DIAG_NON_UNIT:  each A_i is not assumed to be unit triangular.

    @param[in]
    m       [mublas_int]
            m specifies the number of rows of each B_i. m >= 0.

    @param[in]
    n       [mublas_int]
            n specifies the number of columns of each B_i. n >= 0.

    @param[in]
    alpha   [void *]
            device pointer or host pointer specifying the scalar alpha. When alpha is
            &zero then A is not referenced, and B need not be set before
            entry.

    @param[in]
    A       [void *]
            device pointer storing matrix A.
            of dimension ( lda, k ), where k is m
            when MUBLAS_SIDE_LEFT and
            is n when MUBLAS_SIDE_RIGHT
            only the upper/lower triangular part is accessed.

    @param[in]
    lda     [mublas_int]
            lda specifies the first dimension of A.
            if side = MUBLAS_SIDE_LEFT,  lda >= max( 1, m ),
            if side = MUBLAS_SIDE_RIGHT, lda >= max( 1, n ).

    @param[in]
    stride_A [mublas_stride]
            The stride between each A matrix.

    @param[in, out]
    B       [void *]
            device pointer pointing to first matrix B_i.
            each B_i is of dimension ( ldb, n ).
            Before entry, the leading m by n part of each array B_i must
            contain the right-hand side of matrix B_i, and on exit is
            overwritten by the solution matrix X_i.

    @param[in]
    ldb    [mublas_int]
           ldb specifies the first dimension of each B_i. ldb >= max( 1, m ).

    @param[in]
    stride_B [mublas_stride]
            The stride between each B_i matrix.

    @param[in]
    batch_count [mublas_int]
            specifies how many batches.

    @param[in]
    invA    [void *]
            device pointer storing the inverse diagonal blocks of each A_i.
            invA points to the first invA_1.
            each invA_i is of dimension ( ld_invA, k ), where k is m
            when MUBLAS_SIDE_LEFT and
            is n when MUBLAS_SIDE_RIGHT.
            ld_invA must be equal to 128.

    @param[in]
    invA_size [mublas_int]
            invA_size specifies the number of elements of device memory in each invA_i.

    @param[in]
    stride_invA [mublas_stride]
            The stride between each invA matrix.

    @param[in]
    compute_type [musaDataType_t]
            specifies the datatype of computation

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_trsm_strided_batched_ex(mublasHandle_t    handle,
                                                          mublasSideMode_t  side,
                                                          mublasFillMode_t  uplo,
                                                          mublasOperation_t transA,
                                                          mublasDiagType_t  diag,
                                                          mublas_int        m,
                                                          mublas_int        n,
                                                          const void*       alpha,
                                                          const void*       A,
                                                          mublas_int        lda,
                                                          mublas_stride     stride_A,
                                                          void*             B,
                                                          mublas_int        ldb,
                                                          mublas_stride     stride_B,
                                                          mublas_int        batch_count,
                                                          const void*       invA,
                                                          mublas_int        invA_size,
                                                          mublas_stride     stride_invA,
                                                          musaDataType_t    compute_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    axpy_ex   computes constant alpha multiplied by vector x, plus vector y

        y := alpha * x + y

        Currently supported datatypes are as follows:

        -------------------------------------------------
        | alpha_type | x_type | y_type | execution_type |
        |------------|--------|--------|----------------|
        |  f16_r     | f16_r  |  f16_r |      f16_r     |
        |  f16_r     | f16_r  |  f16_r |      f32_r     |
        |  f32_r     | f16_r  |  f16_r |      f32_r     |
        |  f32_r     | f32_r  |  f32_r |      f32_r     |
        |  f64_r     | f64_r  |  f64_r |      f64_r     |
        |  f32_c     | f32_c  |  f32_c |      f32_c     |
        |  f64_c     | f64_c  |  f64_c |      f64_c     |
        -------------------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x and y.
    @param[in]
    alpha     device pointer or host pointer to specify the scalar alpha.
    @param[in]
    alpha_type [musaDataType_t]
              specifies the datatype of alpha.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[inout]
    y         device pointer storing vector y.
    @param[in]
    y_type [musaDataType_t]
          specifies the datatype of vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasAxpyEx(mublasHandle_t handle,
                                        mublas_int     n,
                                        const void*    alpha,
                                        musaDataType_t alpha_type,
                                        const void*    x,
                                        musaDataType_t x_type,
                                        mublas_int     incx,
                                        void*          y,
                                        musaDataType_t y_type,
                                        mublas_int     incy,
                                        musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    axpy_batched_ex   computes constant alpha multiplied by vector x, plus vector y over
                      a set of batched vectors.

        y := alpha * x + y

        Currently supported datatypes are as follows:

        -------------------------------------------------
        | alpha_type | x_type | y_type | execution_type |
        |------------|--------|--------|----------------|
        |  f16_r     | f16_r  |  f16_r |      f16_r     |
        |  f16_r     | f16_r  |  f16_r |      f32_r     |
        |  f32_r     | f16_r  |  f16_r |      f32_r     |
        |  f32_r     | f32_r  |  f32_r |      f32_r     |
        |  f64_r     | f64_r  |  f64_r |      f64_r     |
        |  f32_c     | f32_c  |  f32_c |      f32_c     |
        |  f64_c     | f64_c  |  f64_c |      f64_c     |
        -------------------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[in]
    alpha     device pointer or host pointer to specify the scalar alpha.
    @param[in]
    alpha_type [musaDataType_t]
              specifies the datatype of alpha.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[inout]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    y_type [musaDataType_t]
          specifies the datatype of each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_axpy_batched_ex(mublasHandle_t handle,
                                                  mublas_int     n,
                                                  const void*    alpha,
                                                  musaDataType_t alpha_type,
                                                  const void*    x,
                                                  musaDataType_t x_type,
                                                  mublas_int     incx,
                                                  void*          y,
                                                  musaDataType_t y_type,
                                                  mublas_int     incy,
                                                  mublas_int     batch_count,
                                                  musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    axpy_strided_batched_ex   computes constant alpha multiplied by vector x, plus vector y over
                      a set of strided batched vectors.

        y := alpha * x + y

        Currently supported datatypes are as follows:

        -------------------------------------------------
        | alpha_type | x_type | y_type | execution_type |
        |------------|--------|--------|----------------|
        |  f16_r     | f16_r  |  f16_r |      f16_r     |
        |  f16_r     | f16_r  |  f16_r |      f32_r     |
        |  f32_r     | f16_r  |  f16_r |      f32_r     |
        |  f32_r     | f32_r  |  f32_r |      f32_r     |
        |  f64_r     | f64_r  |  f64_r |      f64_r     |
        |  f32_c     | f32_c  |  f32_c |      f32_c     |
        |  f64_c     | f64_c  |  f64_c |      f64_c     |
        -------------------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[in]
    alpha     device pointer or host pointer to specify the scalar alpha.
    @param[in]
    alpha_type [musaDataType_t]
              specifies the datatype of alpha.
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stridex   [mublas_stride]
              stride from the start of one vector (x_i) to the next one (x_i+1).
              There are no restrictions placed on stridex, however the user should
              take care to ensure that stridex is of appropriate size, for a typical
              case this means stridex >= n * incx.
    @param[inout]
    y         device pointer to the first vector y_1.
    @param[in]
    y_type [musaDataType_t]
          specifies the datatype of each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    stridey   [mublas_stride]
              stride from the start of one vector (y_i) to the next one (y_i+1).
              There are no restrictions placed on stridey, however the user should
              take care to ensure that stridey is of appropriate size, for a typical
              case this means stridey >= n * incy.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_axpy_strided_batched_ex(mublasHandle_t handle,
                                                          mublas_int     n,
                                                          const void*    alpha,
                                                          musaDataType_t alpha_type,
                                                          const void*    x,
                                                          musaDataType_t x_type,
                                                          mublas_int     incx,
                                                          mublas_stride  stridex,
                                                          void*          y,
                                                          musaDataType_t y_type,
                                                          mublas_int     incy,
                                                          mublas_stride  stridey,
                                                          mublas_int     batch_count,
                                                          musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    dot_ex  performs the dot product of vectors x and y

        result = x * y;

    dotc_ex  performs the dot product of the conjugate of complex vector x and complex vector y

        result = conjugate (x) * y;

        Currently supported datatypes are as follows:

        --------------------------------------------------
        | x_type | y_type | result_type | execution_type |
        |--------|--------|-------------|----------------|
        | f16_r  | f16_r  |    f16_r    |     f16_r      |
        | f16_r  | f16_r  |    f16_r    |     f32_r      |
        | bf16_r | bf16_r |    bf16_r   |     f32_r      |
        | f32_r  | f32_r  |    f32_r    |     f32_r      |
        | f64_r  | f64_r  |    f64_r    |     f64_r      |
        | f32_c  | f32_c  |    f32_c    |     f32_c      |
        | f64_c  | f64_c  |    f64_c    |     f64_c      |
        --------------------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x and y.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of y.
    @param[in]
    y         device pointer storing vector y.
    @param[in]
    y_type [musaDataType_t]
          specifies the datatype of vector y.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    result
              device pointer or host pointer to store the dot product.
              return is 0.0 if n <= 0.
    @param[in]
    result_type [musaDataType_t]
                specifies the datatype of the result.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasDotEx(mublasHandle_t handle,
                                       mublas_int     n,
                                       const void*    x,
                                       musaDataType_t x_type,
                                       mublas_int     incx,
                                       const void*    y,
                                       musaDataType_t y_type,
                                       mublas_int     incy,
                                       void*          result,
                                       musaDataType_t result_type,
                                       musaDataType_t execution_type);

MUBLAS_EXPORT mublasStatus mublasDotcEx(mublasHandle_t handle,
                                        mublas_int     n,
                                        const void*    x,
                                        musaDataType_t x_type,
                                        mublas_int     incx,
                                        const void*    y,
                                        musaDataType_t y_type,
                                        mublas_int     incy,
                                        void*          result,
                                        musaDataType_t result_type,
                                        musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    dot_batched_ex performs a batch of dot products of vectors x and y

        result_i = x_i * y_i;

    dotc_batched_ex  performs a batch of dot products of the conjugate of complex vector x and complex vector y

        result_i = conjugate (x_i) * y_i;

    where (x_i, y_i) is the i-th instance of the batch.
    x_i and y_i are vectors, for i = 1, ..., batch_count

        Currently supported datatypes are as follows:

        --------------------------------------------------
        | x_type | y_type | result_type | execution_type |
        |--------|--------|-------------|----------------|
        | f16_r  | f16_r  |    f16_r    |     f16_r      |
        | f16_r  | f16_r  |    f16_r    |     f32_r      |
        | bf16_r | bf16_r |    bf16_r   |     f32_r      |
        | f32_r  | f32_r  |    f32_r    |     f32_r      |
        | f64_r  | f64_r  |    f64_r    |     f64_r      |
        | f32_c  | f32_c  |    f32_c    |     f32_c      |
        | f64_c  | f64_c  |    f64_c    |     f64_c      |
        --------------------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    y         device array of device pointers storing each vector y_i.
    @param[in]
    y_type [musaDataType_t]
          specifies the datatype of each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch
    @param[inout]
    result
              device array or host array of batch_count size to store the dot products of each batch.
              return 0.0 for each element if n <= 0.
    @param[in]
    result_type [musaDataType_t]
                specifies the datatype of the result.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_dot_batched_ex(mublasHandle_t handle,
                                                 mublas_int     n,
                                                 const void*    x,
                                                 musaDataType_t x_type,
                                                 mublas_int     incx,
                                                 const void*    y,
                                                 musaDataType_t y_type,
                                                 mublas_int     incy,
                                                 mublas_int     batch_count,
                                                 void*          result,
                                                 musaDataType_t result_type,
                                                 musaDataType_t execution_type);

MUBLAS_EXPORT mublasStatus mublas_dotc_batched_ex(mublasHandle_t handle,
                                                  mublas_int     n,
                                                  const void*    x,
                                                  musaDataType_t x_type,
                                                  mublas_int     incx,
                                                  const void*    y,
                                                  musaDataType_t y_type,
                                                  mublas_int     incy,
                                                  mublas_int     batch_count,
                                                  void*          result,
                                                  musaDataType_t result_type,
                                                  musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    dot_strided_batched_ex  performs a batch of dot products of vectors x and y

        result_i = x_i * y_i;

    dotc_strided_batched_ex  performs a batch of dot products of the conjugate of complex vector x and complex vector y

        result_i = conjugate (x_i) * y_i;

    where (x_i, y_i) is the i-th instance of the batch.
    x_i and y_i are vectors, for i = 1, ..., batch_count

        Currently supported datatypes are as follows:

        --------------------------------------------------
        | x_type | y_type | result_type | execution_type |
        |--------|--------|-------------|----------------|
        | f16_r  | f16_r  |    f16_r    |     f16_r      |
        | f16_r  | f16_r  |    f16_r    |     f32_r      |
        | bf16_r | bf16_r |    bf16_r   |     f32_r      |
        | f32_r  | f32_r  |    f32_r    |     f32_r      |
        | f64_r  | f64_r  |    f64_r    |     f64_r      |
        | f32_c  | f32_c  |    f32_c    |     f32_c      |
        | f64_c  | f64_c  |    f64_c    |     f64_c      |
        --------------------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in each x_i and y_i.
    @param[in]
    x         device pointer to the first vector (x_1) in the batch.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stride_x    [mublas_stride]
                stride from the start of one vector (x_i) and the next one (x_i+1)
    @param[in]
    y         device pointer to the first vector (y_1) in the batch.
    @param[in]
    y_type [musaDataType_t]
          specifies the datatype of each vector y_i.
    @param[in]
    incy      [mublas_int]
              specifies the increment for the elements of each y_i.
    @param[in]
    stride_y    [mublas_stride]
                stride from the start of one vector (y_i) and the next one (y_i+1)
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch
    @param[inout]
    result
              device array or host array of batch_count size to store the dot products of each batch.
              return 0.0 for each element if n <= 0.
    @param[in]
    result_type [musaDataType_t]
                specifies the datatype of the result.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_dot_strided_batched_ex(mublasHandle_t handle,
                                                         mublas_int     n,
                                                         const void*    x,
                                                         musaDataType_t x_type,
                                                         mublas_int     incx,
                                                         mublas_stride  stride_x,
                                                         const void*    y,
                                                         musaDataType_t y_type,
                                                         mublas_int     incy,
                                                         mublas_stride  stride_y,
                                                         mublas_int     batch_count,
                                                         void*          result,
                                                         musaDataType_t result_type,
                                                         musaDataType_t execution_type);

MUBLAS_EXPORT mublasStatus mublas_dotc_strided_batched_ex(mublasHandle_t handle,
                                                          mublas_int     n,
                                                          const void*    x,
                                                          musaDataType_t x_type,
                                                          mublas_int     incx,
                                                          mublas_stride  stride_x,
                                                          const void*    y,
                                                          musaDataType_t y_type,
                                                          mublas_int     incy,
                                                          mublas_stride  stride_y,
                                                          mublas_int     batch_count,
                                                          void*          result,
                                                          musaDataType_t result_type,
                                                          musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS_EX API

    \details
    nrm2_ex computes the euclidean norm of a real or complex vector

              result := sqrt( x'*x ) for real vectors
              result := sqrt( x**H*x ) for complex vectors

    Currently supported datatypes are as follows:

        -------------------------------------
        |  x_type | result | execution_type |
        |---------|--------|----------------|
        |  f16_r  |  f16_r |     f32_r      |
        |  f32_r  |  f32_r |     f32_r      |
        |  f64_r  |  f64_r |     f64_r      |
        |  f32_c  |  f32_r |     f32_r      |
        |  f64_c  |  f64_r |     f64_r      |
        -------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    x         device pointer storing vector x.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of the vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of y.
    @param[inout]
    results
              device pointer or host pointer to store the nrm2 product.
              return is 0.0 if n, incx<=0.
    @param[in]
    result_type [musaDataType_t]
                specifies the datatype of the result.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.
    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasNrm2Ex(mublasHandle_t handle,
                                        mublas_int     n,
                                        const void*    x,
                                        musaDataType_t x_type,
                                        mublas_int     incx,
                                        void*          results,
                                        musaDataType_t result_type,
                                        musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS_EX API

    \details
    nrm2_batched_ex computes the euclidean norm over a batch of real or complex vectors

              result := sqrt( x_i'*x_i ) for real vectors x, for i = 1, ..., batch_count
              result := sqrt( x_i**H*x_i ) for complex vectors x, for i = 1, ..., batch_count

    Currently supported datatypes are as follows:

        -------------------------------------
        |  x_type | result | execution_type |
        |---------|--------|----------------|
        |  f16_r  |  f16_r |     f32_r      |
        |  f32_r  |  f32_r |     f32_r      |
        |  f64_r  |  f64_r |     f64_r      |
        |  f32_c  |  f32_r |     f32_r      |
        |  f64_c  |  f64_r |     f64_r      |
        -------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each x_i.
    @param[in]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch
    @param[out]
    results
              device pointer or host pointer to array of batch_count size for nrm2 results.
              return is 0.0 for each element if n <= 0, incx<=0.
    @param[in]
    result_type [musaDataType_t]
                specifies the datatype of the result.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_nrm2_batched_ex(mublasHandle_t handle,
                                                  mublas_int     n,
                                                  const void*    x,
                                                  musaDataType_t x_type,
                                                  mublas_int     incx,
                                                  mublas_int     batch_count,
                                                  void*          results,
                                                  musaDataType_t result_type,
                                                  musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS_EX API

    \details
    nrm2_strided_batched_ex computes the euclidean norm over a batch of real or complex vectors

              := sqrt( x_i'*x_i ) for real vectors x, for i = 1, ..., batch_count
              := sqrt( x_i**H*x_i ) for complex vectors, for i = 1, ..., batch_count

    Currently supported datatypes are as follows:

        -------------------------------------
        |  x_type | result | execution_type |
        |---------|--------|----------------|
        |  f16_r  |  f16_r |     f32_r      |
        |  f32_r  |  f32_r |     f32_r      |
        |  f64_r  |  f64_r |     f64_r      |
        |  f32_c  |  f32_r |     f32_r      |
        |  f64_c  |  f64_r |     f64_r      |
        -------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              number of elements in each x_i.
    @param[in]
    x         device pointer to the first vector x_1.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i. incx must be > 0.
    @param[in]
    stride_x  [mublas_stride]
              stride from the start of one vector (x_i) and the next one (x_i+1).
              There are no restrictions placed on stride_x, however the user should
              take care to ensure that stride_x is of appropriate size, for a typical
              case this means stride_x >= n * incx.
    @param[in]
    batch_count [mublas_int]
              number of instances in the batch
    @param[out]
    results
              device pointer or host pointer to array for storing contiguous batch_count results.
              return is 0.0 for each element if n <= 0, incx<=0.
    @param[in]
    result_type [musaDataType_t]
                specifies the datatype of the result.
    @param[in]
    execution_type [musaDataType_t]
                  specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_nrm2_strided_batched_ex(mublasHandle_t handle,
                                                          mublas_int     n,
                                                          const void*    x,
                                                          musaDataType_t x_type,
                                                          mublas_int     incx,
                                                          mublas_stride  stride_x,
                                                          mublas_int     batch_count,
                                                          void*          results,
                                                          musaDataType_t result_type,
                                                          musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    rot_ex applies the Givens rotation matrix defined by c=cos(alpha) and s=sin(alpha) to vectors x and y.
        Scalars c and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    In the case where cs_type is real:
        x := c * x + s * y
            y := c * y - s * x

    In the case where cs_type is complex, the imaginary part of c is ignored:
        x := real(c) * x + s * y
            y := real(c) * y - conj(s) * x

    Currently supported datatypes are as follows:

        ------------------------------------------------
        |  x_type | y_type  | cs_type | execution_type |
        |---------|---------|---------|----------------|
        |  bf16_r |  bf16_r | bf16_r  |  f32_r         |
        |  f16_r  |  f16_r  | f16_r   |  f32_r         |
        |  f32_r  |  f32_r  | f32_r   |  f32_r         |
        |  f64_r  |  f64_r  | f64_r   |  f64_r         |
        |  f32_c  |  f32_c  | f32_c   |  f32_c         |
        |  f32_c  |  f32_c  | f32_r   |  f32_c         |
        |  f64_c  |  f64_c  | f64_c   |  f64_c         |
        |  f64_c  |  f64_c  | f64_r   |  f64_c         |
        ------------------------------------------------

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in the x and y vectors.
    @param[inout]
    x       device pointer storing vector x.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of vector x.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of x.
    @param[inout]
    y       device pointer storing vector y.
    @param[in]
    y_type [musaDataType_t]
           specifies the datatype of vector y.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of y.
    @param[in]
    c       device pointer or host pointer storing scalar cosine component of the rotation matrix.
    @param[in]
    s       device pointer or host pointer storing scalar sine component of the rotation matrix.
    @param[in]
    cs_type [musaDataType_t]
            specifies the datatype of c and s.
    @param[in]
    execution_type [musaDataType_t]
                   specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasRotEx(mublasHandle_t handle,
                                       mublas_int     n,
                                       void*          x,
                                       musaDataType_t x_type,
                                       mublas_int     incx,
                                       void*          y,
                                       musaDataType_t y_type,
                                       mublas_int     incy,
                                       const void*    c,
                                       const void*    s,
                                       musaDataType_t cs_type,
                                       musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    rot_batched_ex applies the Givens rotation matrix defined by c=cos(alpha) and s=sin(alpha) to batched vectors x_i and y_i, for i = 1, ..., batch_count.
        Scalars c and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    In the case where cs_type is real:
            x := c * x + s * y
            y := c * y - s * x

        In the case where cs_type is complex, the imaginary part of c is ignored:
            x := real(c) * x + s * y
            y := real(c) * y - conj(s) * x

    Currently supported datatypes are as follows:

        ------------------------------------------------
        |  x_type | y_type  | cs_type | execution_type |
        |---------|---------|---------|----------------|
        |  bf16_r |  bf16_r | bf16_r  |  f32_r         |
        |  f16_r  |  f16_r  | f16_r   |  f32_r         |
        |  f32_r  |  f32_r  | f32_r   |  f32_r         |
        |  f64_r  |  f64_r  | f64_r   |  f64_r         |
        |  f32_c  |  f32_c  | f32_c   |  f32_c         |
        |  f32_c  |  f32_c  | f32_r   |  f32_c         |
        |  f64_c  |  f64_c  | f64_c   |  f64_c         |
        |  f64_c  |  f64_c  | f64_r   |  f64_c         |
        ------------------------------------------------

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in each x_i and y_i vectors.
    @param[inout]
    x       device array of deivce pointers storing each vector x_i.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of each x_i.
    @param[inout]
    y       device array of device pointers storing each vector y_i.
    @param[in]
    y_type [musaDataType_t]
           specifies the datatype of each vector y_i.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of each y_i.
    @param[in]
    c       device pointer or host pointer to scalar cosine component of the rotation matrix.
    @param[in]
    s       device pointer or host pointer to scalar sine component of the rotation matrix.
    @param[in]
    cs_type [musaDataType_t]
            specifies the datatype of c and s.
    @param[in]
    batch_count [mublas_int]
                the number of x and y arrays, i.e. the number of batches.
    @param[in]
    execution_type [musaDataType_t]
                   specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_rot_batched_ex(mublasHandle_t handle,
                                                 mublas_int     n,
                                                 void*          x,
                                                 musaDataType_t x_type,
                                                 mublas_int     incx,
                                                 void*          y,
                                                 musaDataType_t y_type,
                                                 mublas_int     incy,
                                                 const void*    c,
                                                 const void*    s,
                                                 musaDataType_t cs_type,
                                                 mublas_int     batch_count,
                                                 musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS Level 1 API

    \details
    rot_strided_batched_ex applies the Givens rotation matrix defined by c=cos(alpha) and s=sin(alpha) to strided batched vectors x_i and y_i, for i = 1, ..., batch_count.
        Scalars c and s may be stored in either host or device memory, location is specified by calling mublasSetPointerMode.

    In the case where cs_type is real:
            x := c * x + s * y
            y := c * y - s * x

        In the case where cs_type is complex, the imaginary part of c is ignored:
            x := real(c) * x + s * y
            y := real(c) * y - conj(s) * x

    Currently supported datatypes are as follows:

        ------------------------------------------------
        |  x_type | y_type  | cs_type | execution_type |
        |---------|---------|---------|----------------|
        |  bf16_r |  bf16_r | bf16_r  |  f32_r         |
        |  f16_r  |  f16_r  | f16_r   |  f32_r         |
        |  f32_r  |  f32_r  | f32_r   |  f32_r         |
        |  f64_r  |  f64_r  | f64_r   |  f64_r         |
        |  f32_c  |  f32_c  | f32_c   |  f32_c         |
        |  f32_c  |  f32_c  | f32_r   |  f32_c         |
        |  f64_c  |  f64_c  | f64_c   |  f64_c         |
        |  f64_c  |  f64_c  | f64_r   |  f64_c         |
        ------------------------------------------------

    @param[in]
    handle  [mublasHandle_t]
            handle to the mublas library context queue.
    @param[in]
    n       [mublas_int]
            number of elements in each x_i and y_i vectors.
    @param[inout]
    x       device pointer to the first vector x_1.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx    [mublas_int]
            specifies the increment between elements of each x_i.
    @param[in]
    stride_x [mublas_stride]
             specifies the increment from the beginning of x_i to the beginning of x_(i+1)
    @param[inout]
    y       device pointer to the first vector y_1.
    @param[in]
    y_type [musaDataType_t]
           specifies the datatype of each vector y_i.
    @param[in]
    incy    [mublas_int]
            specifies the increment between elements of each y_i.
    @param[in]
    stride_y [mublas_stride]
             specifies the increment from the beginning of y_i to the beginning of y_(i+1)
    @param[in]
    c       device pointer or host pointer to scalar cosine component of the rotation matrix.
    @param[in]
    s       device pointer or host pointer to scalar sine component of the rotation matrix.
    @param[in]
    cs_type [musaDataType_t]
            specifies the datatype of c and s.
    @param[in]
    batch_count [mublas_int]
            the number of x and y arrays, i.e. the number of batches.
    @param[in]
    execution_type [musaDataType_t]
                   specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_rot_strided_batched_ex(mublasHandle_t handle,
                                                         mublas_int     n,
                                                         void*          x,
                                                         musaDataType_t x_type,
                                                         mublas_int     incx,
                                                         mublas_stride  stride_x,
                                                         void*          y,
                                                         musaDataType_t y_type,
                                                         mublas_int     incy,
                                                         mublas_stride  stride_y,
                                                         const void*    c,
                                                         const void*    s,
                                                         musaDataType_t cs_type,
                                                         mublas_int     batch_count,
                                                         musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    scal_ex  scales each element of vector x with scalar alpha.

        x := alpha * x

    Currently supported datatypes are as follows:

        ----------------------------------------
        | alpha_type | x_type | execution_type |
        |------------|--------|----------------|
        |  f16_r     | f16_r  |     f16_r      |
        |  f16_r     | f16_r  |     f32_r      |
        |  f32_r     | f16_r  |     f32_r      |
        |  f32_r     | f32_r  |     f32_r      |
        |  f64_r     | f64_r  |     f64_r      |
        |  f32_c     | f32_c  |     f32_c      |
        |  f64_c     | f64_c  |     f64_c      |
        |  f32_r     | f32_c  |     f32_c      |
        |  f64_r     | f64_c  |     f64_c      |
        ----------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    alpha     device pointer or host pointer for the scalar alpha.
    @param[in]
    alpha_type [musaDataType_t]
               specifies the datatype of alpha.
    @param[inout]
    x         device pointer storing vector x.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of vector x.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of x.
    @param[in]
    execution_type [musaDataType_t]
                   specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasScalEx(mublasHandle_t handle,
                                        mublas_int     n,
                                        const void*    alpha,
                                        musaDataType_t alpha_type,
                                        void*          x,
                                        musaDataType_t x_type,
                                        mublas_int     incx,
                                        musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    scal_batched_ex  scales each element of each vector x_i with scalar alpha.

        x_i := alpha * x_i

    Currently supported datatypes are as follows:

        ----------------------------------------
        | alpha_type | x_type | execution_type |
        |------------|--------|----------------|
        |  f16_r     | f16_r  |     f16_r      |
        |  f16_r     | f16_r  |     f32_r      |
        |  f32_r     | f16_r  |     f32_r      |
        |  f32_r     | f32_r  |     f32_r      |
        |  f64_r     | f64_r  |     f64_r      |
        |  f32_c     | f32_c  |     f32_c      |
        |  f64_c     | f64_c  |     f64_c      |
        |  f32_r     | f32_c  |     f32_c      |
        |  f64_r     | f64_c  |     f64_c      |
        ----------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    alpha     device pointer or host pointer for the scalar alpha.
    @param[in]
    alpha_type [musaDataType_t]
               specifies the datatype of alpha.
    @param[inout]
    x         device array of device pointers storing each vector x_i.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    @param[in]
    execution_type [musaDataType_t]
                   specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_scal_batched_ex(mublasHandle_t handle,
                                                  mublas_int     n,
                                                  const void*    alpha,
                                                  musaDataType_t alpha_type,
                                                  void*          x,
                                                  musaDataType_t x_type,
                                                  mublas_int     incx,
                                                  mublas_int     batch_count,
                                                  musaDataType_t execution_type);
//! @}

/*! @{
    \brief BLAS EX API

    \details
    scal_strided_batched_ex  scales each element of vector x with scalar alpha over a set
                             of strided batched vectors.

        x := alpha * x

    Currently supported datatypes are as follows:

        ----------------------------------------
        | alpha_type | x_type | execution_type |
        |------------|--------|----------------|
        |  f16_r     | f16_r  |     f16_r      |
        |  f16_r     | f16_r  |     f32_r      |
        |  f32_r     | f16_r  |     f32_r      |
        |  f32_r     | f32_r  |     f32_r      |
        |  f64_r     | f64_r  |     f64_r      |
        |  f32_c     | f32_c  |     f32_c      |
        |  f64_c     | f64_c  |     f64_c      |
        |  f32_r     | f32_c  |     f32_c      |
        |  f64_r     | f64_c  |     f64_c      |
        ----------------------------------------

    @param[in]
    handle    [mublasHandle_t]
              handle to the mublas library context queue.
    @param[in]
    n         [mublas_int]
              the number of elements in x.
    @param[in]
    alpha     device pointer or host pointer for the scalar alpha.
    @param[in]
    alpha_type [musaDataType_t]
               specifies the datatype of alpha.
    @param[inout]
    x         device pointer to the first vector x_1.
    @param[in]
    x_type [musaDataType_t]
           specifies the datatype of each vector x_i.
    @param[in]
    incx      [mublas_int]
              specifies the increment for the elements of each x_i.
    @param[in]
    stridex   [mublas_stride]
              stride from the start of one vector (x_i) to the next one (x_i+1).
              There are no restrictions placed on stridex, however the user should
              take care to ensure that stridex is of appropriate size, for a typical
              case this means stridex >= n * incx.
    @param[in]
    batch_count [mublas_int]
                number of instances in the batch.
    @param[in]
    execution_type [musaDataType_t]
                   specifies the datatype of computation.

    ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_scal_strided_batched_ex(mublasHandle_t handle,
                                                          mublas_int     n,
                                                          const void*    alpha,
                                                          musaDataType_t alpha_type,
                                                          void*          x,
                                                          musaDataType_t x_type,
                                                          mublas_int     incx,
                                                          mublas_stride  stridex,
                                                          mublas_int     batch_count,
                                                          musaDataType_t execution_type);
//! @}

/*! BLAS Auxiliary API

    \details
    mublasStatus_to_string

    Returns string representing mublasStatus value

    @param[in]
    status  [mublasStatus]
            muBLAS status to convert to string
 ******************************************************************************/
MUBLAS_EXPORT const char* mublasStatus_to_string(mublasStatus status);

/*! \brief Initialize muBLAS on the current HIP device, to avoid costly startup time at the first call on that device.
    \details

    Calling `mublas_initialize()`` allows upfront intialization including device specific kernel setup,
    otherwise this function is automatically called on the first function call that requires these initializations (mainly GEMM).

 ******************************************************************************/
MUBLAS_EXPORT void mublas_initialize(void);

/*
 * ===========================================================================
 *    build information
 * ===========================================================================
 */

/*! \brief   loads char* buf with the mublas library version. size_t len
    is the maximum length of char* buf.
    \details

    @param[in, out]
    buf             pointer to buffer for version string

    @param[in]
    len             length of buf

 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_get_version_string(char* buf, size_t len);

/*! \brief   Queries the minimum buffer size for a successful call to
    \ref mublas_get_version_string
    \details

    @param[out]
    len             pointer to size_t for storing the length

 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_get_version_string_size(size_t* len);

/*
 * ===========================================================================
 *    device memory allocation
 * ===========================================================================
 */

/*! \brief
    \details
    Indicates that subsequent muBLAS kernel calls should collect the optimal device memory size in bytes for their given kernel arguments,
    and keep track of the maximum.
    Each kernel call can reuse temporary device memory on the same stream, so the maximum is collected.
    Returns MUBLAS_STATUS_SIZE_QUERY_MISMATCH if another size query is already in progress; returns MUBLAS_STATUS_SUCCESS otherwise.
    @param[in]
    handle          mublas handle
 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_start_device_memory_size_query(mublasHandle_t handle);

/*! \brief
    \details
    Stops collecting optimal device memory size information
    Returns MUBLAS_STATUS_SIZE_QUERY_MISMATCH if a collection is not underway; MUBLAS_STATUS_INVALID_HANDLE if handle is nullptr;
    MUBLAS_STATUS_INVALID_POINTER if size is nullptr; MUBLAS_STATUS_SUCCESS otherwise
    @param[in]
    handle          mublas handle
    @param[out]
    size            maximum of the optimal sizes collected
 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_stop_device_memory_size_query(mublasHandle_t handle,
                                                                size_t*        size);

// Internal functions for managing device memory
MUBLAS_EXPORT bool         mublas_is_device_memory_size_query(mublasHandle_t handle);
MUBLAS_EXPORT mublasStatus mublas_set_optimal_device_memory_size_impl(mublasHandle_t handle,
                                                                      size_t         count,
                                                                      ...);
MUBLAS_EXPORT mublasStatus mublas_device_malloc__alloc(mublasHandle_t                     handle,
                                                       struct mublas_device_malloc_base** res,
                                                       size_t                             count,
                                                       ...);
MUBLAS_EXPORT bool         mublas_device_malloc_success(struct mublas_device_malloc_base* ptr);
MUBLAS_EXPORT mublasStatus mublas_device_malloc__ptr(struct mublas_device_malloc_base* ptr,
                                                     void**                            res);
MUBLAS_EXPORT mublasStatus mublas_device_malloc__get(struct mublas_device_malloc_base* ptr,
                                                     size_t                            index,
                                                     void**                            res);
MUBLAS_EXPORT mublasStatus mublas_device_malloc__free(struct mublas_device_malloc_base* ptr);
MUBLAS_EXPORT void         mublas_device_malloc__set_default_memory_size(size_t size);

/*! \brief
    \details
    Gets the current device memory size for the handle
    Returns MUBLAS_STATUS_INVALID_HANDLE if handle is nullptr; MUBLAS_STATUS_INVALID_POINTER if size is nullptr; MUBLAS_STATUS_SUCCESS otherwise
    @param[in]
    handle          mublas handle
    @param[out]
    size            current device memory size for the handle
 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_get_device_memory_size(mublasHandle_t handle, size_t* size);

/*! \brief
    \details
    Changes the size of allocated device memory at runtime.

    Any previously allocated device memory managed by the handle is freed.

    If size > 0 sets the device memory size to the specified size (in bytes)
    If size == 0 frees the memory allocated so far, and lets muBLAS manage device memory in the future, expanding it when necessary
    Returns MUBLAS_STATUS_INVALID_HANDLE if handle is nullptr; MUBLAS_STATUS_INVALID_POINTER if size is nullptr; MUBLAS_STATUS_SUCCESS otherwise
    @param[in]
    handle          mublas handle
    @param[in]
    size            size of allocated device memory
 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_set_device_memory_size(mublasHandle_t handle, size_t size);

/*! \brief
    \details
    Sets the device workspace for the handle to use.

    Any previously allocated device memory managed by the handle is freed.

    Returns MUBLAS_STATUS_INVALID_HANDLE if handle is nullptr; MUBLAS_STATUS_SUCCESS otherwise
    @param[in]
    handle          mublas handle
    @param[in]
    addr            address of workspace memory
    @param[in]
    size            size of workspace memory

 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_set_workspace(mublasHandle_t handle, void* addr, size_t size);

/*! \brief
    \details
    Returns true when device memory in handle is managed by muBLAS
    @param[in]
    handle          mublas handle
 ******************************************************************************/
MUBLAS_EXPORT bool mublas_is_managing_device_memory(mublasHandle_t handle);

/*! \brief
    \details
    Returns true when device memory in handle is managed by the user
    @param[in]
    handle          mublas handle
 ******************************************************************************/
MUBLAS_EXPORT bool mublas_is_user_managing_device_memory(mublasHandle_t handle);

/*! \brief
    \details
    Abort function which safely flushes all IO
 ******************************************************************************/
#ifndef _WIN32
MUBLAS_EXPORT void mublas_abort(void) __attribute__((__noreturn__));
#else
MUBLAS_EXPORT __declspec(noreturn) void mublas_abort(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* _MUBLAS_FUNCTIONS_H_ */
