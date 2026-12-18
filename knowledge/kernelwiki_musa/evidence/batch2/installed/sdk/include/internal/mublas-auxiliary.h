/* ************************************************************************
 * Copyright @2020-2023 Moore Threads Technology Co., Ltd("Moore Threads").
 * All rights reserved.
 * ************************************************************************ */

#ifndef _MUBLAS_AUXILIARY_H_
#define _MUBLAS_AUXILIARY_H_
#include "mublas-export.h"
#include "mublas-types.h"

/*!\file
 * \brief mublas-auxiliary.h provides auxilary functions in mublas
 */

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief create handle
 */
MUBLAS_EXPORT mublasStatus mublasCreate(mublasHandle_t* handle);

/*! \brief destroy handle
 */
MUBLAS_EXPORT mublasStatus mublasDestroy(mublasHandle_t handle);

/*! \brief get the value of the requested property
 */
MUBLAS_EXPORT mublasStatus mublasGetProperty(libraryPropertyType_t type, int* value);

/*! \brief set stream for handle
 */
MUBLAS_EXPORT mublasStatus mublasSetStream(mublasHandle_t handle, MUstream stream);

/*! \brief set stream for handle
 */
MUBLAS_EXPORT mublasStatus mublasSetKernelStream(mublasHandle_t handle, MUstream stream);

/*! \brief get stream [0] from handle
 */
MUBLAS_EXPORT mublasStatus mublasGetStream(mublasHandle_t handle, MUstream* stream);

/*! \brief configures logging during runtime
 */
extern "C" mublasStatus
    mublasLoggerConfigure(int logIsOn, int logToStdOut, int logToStdErr, const char* logFileName);

/*! \brief set mublasPointerMode_t
 */
MUBLAS_EXPORT mublasStatus mublasSetPointerMode(mublasHandle_t      handle,
                                                mublasPointerMode_t pointer_mode);

/*! \brief get mublasPointerMode_t
 */
MUBLAS_EXPORT mublasStatus mublasGetPointerMode(mublasHandle_t       handle,
                                                mublasPointerMode_t* pointer_mode);

/*! \brief set mublasMathMode_t
 */
MUBLAS_EXPORT mublasStatus mublasSetMathMode(mublasHandle_t handle, mublasMathMode_t math_mode);

/*! \brief get mublasMathMode_t
 */
MUBLAS_EXPORT mublasStatus mublasGetMathMode(mublasHandle_t handle, mublasMathMode_t* math_mode);

/*! \brief get mublasVersion
 */
MUBLAS_EXPORT mublasStatus mublasGetVersion(mublasHandle_t handle, int* version);

/*! \brief set mublasAtomicsMode_t
 */
MUBLAS_EXPORT mublasStatus mublasSetAtomicsMode(mublasHandle_t      handle,
                                                mublasAtomicsMode_t atomics_mode);

/*! \brief get mublasAtomicsMode_t
 */
MUBLAS_EXPORT mublasStatus mublasGetAtomicsMode(mublasHandle_t       handle,
                                                mublasAtomicsMode_t* atomics_mode);

/*! \brief query the preferable supported int8 input layout for gemm
     \details
    Indicates the supported int8 input layout for gemm according to the device.
    If the device supports packed-int8x4 (1) only, output flag is MUBLAS_GEMM_FLAGS_PACK_INT8x4
    and users must bitwise-or your flag with MUBLAS_GEMM_FLAGS_PACK_INT8x4.
    If output flag is MUBLAS_GEMM_FLAGS_NONE (0), then unpacked int8 is preferable and suggested.
    @param[in]
    handle      [mublasHandle_t]
                the handle of device
    @param[out]
    flag        pointer to mublas_gemm_flags
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_query_int8_layout_flag(mublasHandle_t     handle,
                                                         mublas_gemm_flags* flag);

/*! \brief  Indicates whether the pointer is on the host or device.
 */
MUBLAS_EXPORT mublasPointerMode_t mublas_pointer_to_mode(void* ptr);

/*! \brief copy vector from host to device
    @param[in]
    n           [mublas_int]
                number of elements in the vector
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    x           pointer to vector on the host
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of the vector
    @param[out]
    y           pointer to vector on the device
    @param[in]
    incy        [mublas_int]
                specifies the increment for the elements of the vector
 */

MUBLAS_EXPORT mublasStatus mublasSetVector(
    mublas_int n, mublas_int elem_size, const void* x, mublas_int incx, void* y, mublas_int incy);

/*! \brief copy vector from device to host
    @param[in]
    n           [mublas_int]
                number of elements in the vector
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    x           pointer to vector on the device
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of the vector
    @param[out]
    y           pointer to vector on the host
    @param[in]
    incy        [mublas_int]
                specifies the increment for the elements of the vector
 */
MUBLAS_EXPORT mublasStatus mublasGetVector(
    mublas_int n, mublas_int elem_size, const void* x, mublas_int incx, void* y, mublas_int incy);

/*! \brief copy matrix from host to device
    @param[in]
    rows        [mublas_int]
                number of rows in matrices
    @param[in]
    cols        [mublas_int]
                number of columns in matrices
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    a           pointer to matrix on the host
    @param[in]
    lda         [mublas_int]
                specifies the leading dimension of A, lda >= rows
    @param[out]
    b           pointer to matrix on the GPU
    @param[in]
    ldb         [mublas_int]
                specifies the leading dimension of B, ldb >= rows
 */
MUBLAS_EXPORT mublasStatus mublasSetMatrix(mublas_int  rows,
                                           mublas_int  cols,
                                           mublas_int  elem_size,
                                           const void* a,
                                           mublas_int  lda,
                                           void*       b,
                                           mublas_int  ldb);

/*! \brief copy matrix from device to host
    @param[in]
    rows        [mublas_int]
                number of rows in matrices
    @param[in]
    cols        [mublas_int]
                number of columns in matrices
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    a           pointer to matrix on the GPU
    @param[in]
    lda         [mublas_int]
                specifies the leading dimension of A, lda >= rows
    @param[out]
    b           pointer to matrix on the host
    @param[in]
    ldb         [mublas_int]
                specifies the leading dimension of B, ldb >= rows
 */
MUBLAS_EXPORT mublasStatus mublasGetMatrix(mublas_int  rows,
                                           mublas_int  cols,
                                           mublas_int  elem_size,
                                           const void* a,
                                           mublas_int  lda,
                                           void*       b,
                                           mublas_int  ldb);

/*! \brief asynchronously copy vector from host to device
     \details
    mublasSetVectorAsync copies a vector from pinned host memory to device memory asynchronously.
    Memory on the host must be allocated with hipHostMalloc or the transfer will be synchronous.
    @param[in]
    n           [mublas_int]
                number of elements in the vector
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    x           pointer to vector on the host
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of the vector
    @param[out]
    y           pointer to vector on the device
    @param[in]
    incy        [mublas_int]
                specifies the increment for the elements of the vector
    @param[in]
    stream      specifies the stream into which this transfer request is queued
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSetVectorAsync(mublas_int  n,
                                                mublas_int  elem_size,
                                                const void* x,
                                                mublas_int  incx,
                                                void*       y,
                                                mublas_int  incy,
                                                MUstream    stream);

/*! \brief asynchronously copy vector from device to host
     \details
    mublasGetVectorAsync copies a vector from pinned host memory to device memory asynchronously.
    Memory on the host must be allocated with hipHostMalloc or the transfer will be synchronous.
    @param[in]
    n           [mublas_int]
                number of elements in the vector
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    x           pointer to vector on the device
    @param[in]
    incx        [mublas_int]
                specifies the increment for the elements of the vector
    @param[out]
    y           pointer to vector on the host
    @param[in]
    incy        [mublas_int]
                specifies the increment for the elements of the vector
    @param[in]
    stream      specifies the stream into which this transfer request is queued
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasGetVectorAsync(mublas_int  n,
                                                mublas_int  elem_size,
                                                const void* x,
                                                mublas_int  incx,
                                                void*       y,
                                                mublas_int  incy,
                                                MUstream    stream);

/*! \brief asynchronously copy matrix from host to device
     \details
    mublasSetMatrixAsync copies a matrix from pinned host memory to device memory asynchronously.
    Memory on the host must be allocated with hipHostMalloc or the transfer will be synchronous.
    @param[in]
    rows        [mublas_int]
                number of rows in matrices
    @param[in]
    cols        [mublas_int]
                number of columns in matrices
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    a           pointer to matrix on the host
    @param[in]
    lda         [mublas_int]
                specifies the leading dimension of A, lda >= rows
    @param[out]
    b           pointer to matrix on the GPU
    @param[in]
    ldb         [mublas_int]
                specifies the leading dimension of B, ldb >= rows
    @param[in]
    stream      specifies the stream into which this transfer request is queued
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSetMatrixAsync(mublas_int  rows,
                                                mublas_int  cols,
                                                mublas_int  elem_size,
                                                const void* a,
                                                mublas_int  lda,
                                                void*       b,
                                                mublas_int  ldb,
                                                MUstream    stream);

/*! \brief asynchronously copy matrix from device to host
     \details
    mublasGetMatrixAsync copies a matrix from device memory to pinned host memory asynchronously.
    Memory on the host must be allocated with hipHostMalloc or the transfer will be synchronous.
    @param[in]
    rows        [mublas_int]
                number of rows in matrices
    @param[in]
    cols        [mublas_int]
                number of columns in matrices
    @param[in]
    elem_size   [mublas_int]
                number of bytes per element in the matrix
    @param[in]
    a           pointer to matrix on the GPU
    @param[in]
    lda         [mublas_int]
                specifies the leading dimension of A, lda >= rows
    @param[out]
    b           pointer to matrix on the host
    @param[in]
    ldb         [mublas_int]
                specifies the leading dimension of B, ldb >= rows
    @param[in]
    stream      specifies the stream into which this transfer request is queued
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasGetMatrixAsync(mublas_int  rows,
                                                mublas_int  cols,
                                                mublas_int  elem_size,
                                                const void* a,
                                                mublas_int  lda,
                                                void*       b,
                                                mublas_int  ldb,
                                                MUstream    stream);

/*******************************************************************************
 * Function to set start/stop event handlers (for internal use only)
 ******************************************************************************/
MUBLAS_EXPORT mublasStatus mublas_set_start_stop_events(mublasHandle_t handle,
                                                        MUevent        startEvent,
                                                        MUevent        stopEvent);
#define MUBLAS_INVOKE_START_STOP_EVENTS(handle, startEvent, stopEvent, call) \
    do                                                                       \
    {                                                                        \
        mublasHandle_t tmp_h = (handle);                                     \
        mublas_set_start_stop_events(tmp_h, (startEvent), (stopEvent));      \
        call;                                                                \
        mublas_set_start_stop_events(tmp_h, (MUevent)0, (MUevent)0);         \
    } while(0)

// For testing solution selection fitness -- for internal testing only
MUBLAS_EXPORT mublasStatus mublas_set_solution_fitness_query(mublasHandle_t handle,
                                                             double*        fitness);

/*! \brief specifies the performance metric that solution selection uses
     \details
    Determines which performance metric will be used by Tensile when selecting the optimal solution
    for gemm problems. If a valid solution benchmarked for this performance metric does not exist
    for a problem, Tensile will default to a solution benchmarked for overall performance instead.
    @param[in]
    handle      [mublasHandle_t]
                the handle of device
    @param[in]
    metric      [mublas_performance_metric]
                the performance metric to be used
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_set_performance_metric(mublasHandle_t            handle,
                                                         mublas_performance_metric metric);
/*! \brief returns the performance metric being used for solution selection
     \details
    Returns the performance metric used by Tensile to select the optimal solution for gemm problems.
    @param[in]
    handle      [mublasHandle_t]
                the handle of device
    @param[out]
    metric      [mublas_performance_metric*]
                pointer to where the metric will be stored
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublas_get_performance_metric(mublasHandle_t             handle,
                                                         mublas_performance_metric* metric);

/*! \brief Allocate memory on the device.
     \details
    mublas api Allocate memory on the device.
    @param[in]
    n          numeber of elemSize
    elemSize   size of element
    devicePtr  pointer to allocated device memory

     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasAlloc(int n, int elemSize, void** devicePtr);

/*! \brief Frees the memory space pointed to by devicePtr 
     \details
    @param[in]
    devicePtr      memory on device
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasFree(void* devicePtr);

/*! \brief returns the version number of the MUSA Runtime library
     \details
    @param[out]
    version number of the MUSA Runtime
     ********************************************************************/
MUBLAS_EXPORT size_t mublasGetCudartVersion(void);

typedef void (*mublasLogCallback)(const char* msg);
//static mublasLogCallback _loggerCallbackPtr = nullptr;

/*! \brief This function installs a custom user-defined callback function
     via muBLAS C public API. 
     \details
    @param[in]
    userCallback   Pointer to user defined callback function.
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasSetLoggerCallback(mublasLogCallback userCallback);

/*! \brief This function retrieves function pointer to previously installed 
     custom user defined callback function via mublasSetLoggerCallback() 
     or zero otherwise. 
     \details
    @param[out]
    userCallback  Pointer to user defined callback function. 
     ********************************************************************/
MUBLAS_EXPORT mublasStatus mublasGetLoggerCallback(mublasLogCallback* userCallback);

/*! \brief This function is deprecated.
 */
MUBLAS_EXPORT mublasStatus mublasGetError(void);

/*! \brief This function is deprecated.
 */
MUBLAS_EXPORT mublasStatus mublasInit(void);

/*! \brief This function is deprecated.
 */
MUBLAS_EXPORT mublasStatus mublasShutdown(void);

/*! \brief This function returns the version of MUSA runtime.
 */
MUBLAS_EXPORT mublasStatus mublasGetmusartVersion(int* musartversion);

MUBLAS_EXPORT musaDataType ComputeType2DataType(mublasComputeType_t computeType);

#ifdef __cplusplus
}
#endif

#endif /* _MUBLAS_AUXILIARY_H_ */
