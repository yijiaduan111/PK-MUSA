

#if !defined(__MUSA_RUNTIME_H__)
#define __MUSA_RUNTIME_H__

#if !defined(__MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#define __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_MUSA_RUNTIME_H__
#endif

#if !defined(__MUSACC_RTC__)
#if defined(__GNUC__)
#if defined(__clang__) || (!defined(__PGIC__) && (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)))
#pragma GCC diagnostic push
#endif
#if defined(__clang__) || (!defined(__PGIC__) && (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 2)))
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4820)
#endif
#endif

#ifdef __QNX__
#if (__GNUC__ == 4 && __GNUC_MINOR__ >= 7)
typedef unsigned size_t;
#endif
#endif
/*******************************************************************************
*                                                                              *
*                                                                              *
*                                                                              *
*******************************************************************************/

#include "crt/host_config.h"

/*******************************************************************************
*                                                                              *
*                                                                              *
*                                                                              *
*******************************************************************************/

#include "builtin_types.h"
#include "library_types.h"
#if !defined(__MUSACC_RTC__)
#define EXCLUDE_FROM_RTC
#include "channel_descriptor.h"
#include "musa_runtime_api.h"
#include "driver_functions.h"
#undef EXCLUDE_FROM_RTC
#endif /* !__MUSACC_RTC__ */
#include "crt/host_defines.h"
#include "vector_functions.h"

#if defined(__MUSACC__)

#if defined(__MUSACC_RTC__)
#include "nvrtc_device_runtime.h"
#include "crt/device_functions.h"
#include "crt/common_functions.h"
#include "musa_surface_types.h"
#include "musa_texture_types.h"
#include "device_launch_parameters.h"

#else /* !__MUSACC_RTC__ */
#define EXCLUDE_FROM_RTC
#include "crt/common_functions.h"
#include "musa_surface_types.h"
#include "musa_texture_types.h"
#include "crt/device_functions.h"
#include "device_launch_parameters.h"

#if defined(__MUSACC_EXTENDED_LAMBDA__)
#include <functional>
#include <utility>
struct  __device_builtin__ __mt_lambda_preheader_injection { };
#endif /* defined(__MUSACC_EXTENDED_LAMBDA__) */

#undef EXCLUDE_FROM_RTC
#endif /* __MUSACC_RTC__ */

#endif /* __MUSACC__ */

/** \cond impl_private */
#if defined(__DOXYGEN_ONLY__) || defined(MUSA_ENABLE_DEPRECATED)
#define __MUSA_DEPRECATED
#elif defined(_MSC_VER)
#define __MUSA_DEPRECATED __declspec(deprecated)
#elif defined(__GNUC__)
#define __MUSA_DEPRECATED __attribute__((deprecated))
#else
#define __MUSA_DEPRECATED
#endif
/** \endcond impl_private */

#if defined(__cplusplus) && !defined(__MUSACC_RTC__)

#if __cplusplus >= 201103
#include <utility>
#endif

/*******************************************************************************
*                                                                              *
*                                                                              *
*                                                                              *
*******************************************************************************/

/**
 * \addtogroup MUSART_HIGHLEVEL
 * @{
 */

/**
 *\brief Launches a device function
 *
 * The function invokes kernel \p func on \p gridDim (\p gridDim.x &times; \p gridDim.y
 * &times; \p gridDim.z) grid of blocks. Each block contains \p blockDim (\p blockDim.x &times;
 * \p blockDim.y &times; \p blockDim.z) threads.
 *
 * If the kernel has N parameters the \p args should point to array of N pointers.
 * Each pointer, from <tt>args[0]</tt> to <tt>args[N - 1]</tt>, point to the region
 * of memory from which the actual parameter will be copied.
 *
 * \p sharedMem sets the amount of dynamic shared memory that will be available to
 * each thread block.
 *
 * \p stream specifies a stream the invocation is associated to.
 *
 * \param func        - Device function symbol
 * \param gridDim     - Grid dimentions
 * \param blockDim    - Block dimentions
 * \param args        - Arguments
 * \param sharedMem   - Shared memory (defaults to 0)
 * \param stream      - Stream identifier (defaults to NULL)
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidConfiguration,
 * ::musaErrorLaunchFailure,
 * ::musaErrorLaunchTimeout,
 * ::musaErrorLaunchOutOfResources,
 * ::musaErrorSharedObjectInitFailed,
 * ::musaErrorInvalidPtx,
 * ::musaErrorUnsupportedPtxVersion,
 * ::musaErrorNoKernelImageForDevice,
 * ::musaErrorJitCompilerNotFound,
 * ::musaErrorJitCompilationDisabled
 * \notefnerr
 * \note_async
 * \note_null_stream
 * \note_init_rt
 * \note_callback
 *
 * \ref ::musaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, musaStream_t stream) "musaLaunchKernel (C API)"
 */
template<class T>
static __inline__ __host__ musaError_t musaLaunchKernel(
  const T *func,
  dim3 gridDim,
  dim3 blockDim,
  void **args,
  size_t sharedMem = 0,
  musaStream_t stream = 0
)
{
    return ::musaLaunchKernel((const void *)func, gridDim, blockDim, args, sharedMem, stream);
}

#if __cplusplus >= 201103 || defined(__DOXYGEN_ONLY__)
/**
 * \brief Launches a MUSA function with launch-time configuration
 *
 * Invokes the kernel \p func on \p config->gridDim (\p config->gridDim.x
 * &times; \p config->gridDim.y &times; \p config->gridDim.z) grid of blocks.
 * Each block contains \p config->blockDim (\p config->blockDim.x &times;
 * \p config->blockDim.y &times; \p config->blockDim.z) threads.
 *
 * \p config->dynamicSmemBytes sets the amount of dynamic shared memory that
 * will be available to each thread block.
 *
 * \p config->stream specifies a stream the invocation is associated to.
 *
 * Configuration beyond grid and block dimensions, dynamic shared memory size,
 * and stream can be provided with the following two fields of \p config:
 *
 * \p config->attrs is an array of \p config->numAttrs contiguous
 * ::musaLaunchAttribute elements. The value of this pointer is not considered
 * if \p config->numAttrs is zero. However, in that case, it is recommended to
 * set the pointer to NULL.
 * \p config->numAttrs is the number of attributes populating the first
 * \p config->numAttrs positions of the \p config->attrs array.
 *
 * The kernel arguments should be passed as arguments to this function via the
 * \p args parameter pack.
 *
 * The C API version of this function, \p musaLaunchKernelExC, is also available
 * for pre-C++11 compilers and for use cases where the ability to pass kernel
 * parameters via void* array is preferable.
 *
 * \param config - Launch configuration
 * \param func   - Kernel to launch
 * \param args   - Parameter pack of kernel parameters
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidConfiguration,
 * ::musaErrorLaunchFailure,
 * ::musaErrorLaunchTimeout,
 * ::musaErrorLaunchOutOfResources,
 * ::musaErrorSharedObjectInitFailed,
 * ::musaErrorInvalidPtx,
 * ::musaErrorUnsupportedPtxVersion,
 * ::musaErrorNoKernelImageForDevice,
 * ::musaErrorJitCompilerNotFound,
 * ::musaErrorJitCompilationDisabled
 * \note_null_stream
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa
 * \ref ::musaLaunchKernelExC(const musaLaunchConfig_t *config, const void *func, void **args) "musaLaunchKernelEx (C API)",
 * ::muLaunchKernelEx
 */
template<typename... ExpTypes, typename... ActTypes>
static __inline__ __host__ musaError_t musaLaunchKernelEx(
  const musaLaunchConfig_t *config,
  void (*kernel)(ExpTypes...),
  ActTypes &&... args
)
{
    return [&](ExpTypes... coercedArgs){
        void *pArgs[] = { &coercedArgs... };
        return ::musaLaunchKernelExC(config, (const void *)kernel, pArgs);
    }(std::forward<ActTypes>(args)...);
}
# endif

/**
 *\brief Launches a device function
 *
 * The function invokes kernel \p func on \p gridDim (\p gridDim.x &times; \p gridDim.y
 * &times; \p gridDim.z) grid of blocks. Each block contains \p blockDim (\p blockDim.x &times;
 * \p blockDim.y &times; \p blockDim.z) threads.
 *
 * The device on which this kernel is invoked must have a non-zero value for
 * the device attribute ::musaDevAttrCooperativeLaunch.
 *
 * The total number of blocks launched cannot exceed the maximum number of blocks per
 * multiprocessor as returned by ::musaOccupancyMaxActiveBlocksPerMultiprocessor (or
 * ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags) times the number of multiprocessors
 * as specified by the device attribute ::musaDevAttrMultiProcessorCount.
 *
 * The kernel cannot make use of MUSA dynamic parallelism.
 *
 * If the kernel has N parameters the \p args should point to array of N pointers.
 * Each pointer, from <tt>args[0]</tt> to <tt>args[N - 1]</tt>, point to the region
 * of memory from which the actual parameter will be copied.
 *
 * \p sharedMem sets the amount of dynamic shared memory that will be available to
 * each thread block.
 *
 * \p stream specifies a stream the invocation is associated to.
 *
 * \param func        - Device function symbol
 * \param gridDim     - Grid dimentions
 * \param blockDim    - Block dimentions
 * \param args        - Arguments
 * \param sharedMem   - Shared memory (defaults to 0)
 * \param stream      - Stream identifier (defaults to NULL)
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidConfiguration,
 * ::musaErrorLaunchFailure,
 * ::musaErrorLaunchTimeout,
 * ::musaErrorLaunchOutOfResources,
 * ::musaErrorSharedObjectInitFailed
 * \notefnerr
 * \note_async
 * \note_null_stream
 * \note_init_rt
 * \note_callback
 *
 * \ref ::musaLaunchCooperativeKernel(const void *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, musaStream_t stream) "musaLaunchCooperativeKernel (C API)"
 */
template<class T>
static __inline__ __host__ musaError_t musaLaunchCooperativeKernel(
  const T *func,
  dim3 gridDim,
  dim3 blockDim,
  void **args,
  size_t sharedMem = 0,
  musaStream_t stream = 0
)
{
    return ::musaLaunchCooperativeKernel((const void *)func, gridDim, blockDim, args, sharedMem, stream);
}

/**
 * \brief \hl Creates an event object with the specified flags
 *
 * Creates an event object with the specified flags. Valid flags include:
 * - ::musaEventDefault: Default event creation flag.
 * - ::musaEventBlockingSync: Specifies that event should use blocking
 *   synchronization. A host thread that uses ::musaEventSynchronize() to wait
 *   on an event created with this flag will block until the event actually
 *   completes.
 * - ::musaEventDisableTiming: Specifies that the created event does not need
 *   to record timing data.  Events created with this flag specified and
 *   the ::musaEventBlockingSync flag not specified will provide the best
 *   performance when used with ::musaStreamWaitEvent() and ::musaEventQuery().
 *
 * \param event - Newly created event
 * \param flags - Flags for new event
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorLaunchFailure,
 * ::musaErrorMemoryAllocation
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaEventCreate(musaEvent_t*) "musaEventCreate (C API)",
 * ::musaEventCreateWithFlags, ::musaEventRecord, ::musaEventQuery,
 * ::musaEventSynchronize, ::musaEventDestroy, ::musaEventElapsedTime,
 * ::musaStreamWaitEvent
 */
static __inline__ __host__ musaError_t musaEventCreate(
  musaEvent_t  *event,
  unsigned int  flags
)
{
  return ::musaEventCreateWithFlags(event, flags);
}

/**
 * \brief \hl Allocates page-locked memory on the host
 *
 * Allocates \p size bytes of host memory that is page-locked and accessible
 * to the device. The driver tracks the virtual memory ranges allocated with
 * this function and automatically accelerates calls to functions such as
 * ::musaMemcpy(). Since the memory can be accessed directly by the device, it
 * can be read or written with much higher bandwidth than pageable memory
 * obtained with functions such as ::malloc(). Allocating excessive amounts of
 * pinned memory may degrade system performance, since it reduces the amount
 * of memory available to the system for paging. As a result, this function is
 * best used sparingly to allocate staging areas for data exchange between host
 * and device.
 *
 * The \p flags parameter enables different options to be specified that affect
 * the allocation, as follows.
 * - ::musaHostAllocDefault: This flag's value is defined to be 0.
 * - ::musaHostAllocPortable: The memory returned by this call will be
 * considered as pinned memory by all MUSA contexts, not just the one that
 * performed the allocation.
 * - ::musaHostAllocMapped: Maps the allocation into the MUSA address space.
 * The device pointer to the memory may be obtained by calling
 * ::musaHostGetDevicePointer().
 * - ::musaHostAllocWriteCombined: Allocates the memory as write-combined (WC).
 * WC memory can be transferred across the PCI Express bus more quickly on some
 * system configurations, but cannot be read efficiently by most CPUs.  WC
 * memory is a good option for buffers that will be written by the CPU and read
 * by the device via mapped pinned memory or host->device transfers.
 *
 * All of these flags are orthogonal to one another: a developer may allocate
 * memory that is portable, mapped and/or write-combined with no restrictions.
 *
 * ::musaSetDeviceFlags() must have been called with the ::musaDeviceMapHost
 * flag in order for the ::musaHostAllocMapped flag to have any effect.
 *
 * The ::musaHostAllocMapped flag may be specified on MUSA contexts for devices
 * that do not support mapped pinned memory. The failure is deferred to
 * ::musaHostGetDevicePointer() because the memory may be mapped into other
 * MUSA contexts via the ::musaHostAllocPortable flag.
 *
 * Memory allocated by this function must be freed with ::musaFreeHost().
 *
 * \param ptr   - Device pointer to allocated memory
 * \param size  - Requested allocation size in bytes
 * \param flags - Requested properties of allocated memory
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorMemoryAllocation
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaSetDeviceFlags,
 * \ref ::musaMallocHost(void**, size_t) "musaMallocHost (C API)",
 * ::musaFreeHost, ::musaHostAlloc
 */
static __inline__ __host__ musaError_t musaMallocHost(
  void         **ptr,
  size_t         size,
  unsigned int   flags
)
{
  return ::musaHostAlloc(ptr, size, flags);
}

template<class T>
static __inline__ __host__ musaError_t musaHostAlloc(
  T            **ptr,
  size_t         size,
  unsigned int   flags
)
{
  return ::musaHostAlloc((void**)(void*)ptr, size, flags);
}

template<class T>
static __inline__ __host__ musaError_t musaHostGetDevicePointer(
  T            **pDevice,
  void          *pHost,
  unsigned int   flags
)
{
  return ::musaHostGetDevicePointer((void**)(void*)pDevice, pHost, flags);
}

/**
 * \brief Allocates memory that will be automatically managed by the Unified Memory system
 *
 * Allocates \p size bytes of managed memory on the device and returns in
 * \p *devPtr a pointer to the allocated memory. If the device doesn't support
 * allocating managed memory, ::musaErrorNotSupported is returned. Support
 * for managed memory can be queried using the device attribute
 * ::musaDevAttrManagedMemory. The allocated memory is suitably
 * aligned for any kind of variable. The memory is not cleared. If \p size
 * is 0, ::musaMallocManaged returns ::musaErrorInvalidValue. The pointer
 * is valid on the CPU and on all GPUs in the system that support managed memory.
 * All accesses to this pointer must obey the Unified Memory programming model.
 *
 * \p flags specifies the default stream association for this allocation.
 * \p flags must be one of ::musaMemAttachGlobal or ::musaMemAttachHost. The
 * default value for \p flags is ::musaMemAttachGlobal.
 * If ::musaMemAttachGlobal is specified, then this memory is accessible from
 * any stream on any device. If ::musaMemAttachHost is specified, then the
 * allocation should not be accessed from devices that have a zero value for the
 * device attribute ::musaDevAttrConcurrentManagedAccess; an explicit call to
 * ::musaStreamAttachMemAsync will be required to enable access on such devices.
 *
 * If the association is later changed via ::musaStreamAttachMemAsync to
 * a single stream, the default association, as specifed during ::musaMallocManaged,
 * is restored when that stream is destroyed. For __managed__ variables, the
 * default association is always ::musaMemAttachGlobal. Note that destroying a
 * stream is an asynchronous operation, and as a result, the change to default
 * association won't happen until all work in the stream has completed.
 *
 * Memory allocated with ::musaMallocManaged should be released with ::musaFree.
 *
 * Device memory oversubscription is possible for GPUs that have a non-zero value for the
 * device attribute ::musaDevAttrConcurrentManagedAccess. Managed memory on
 * such GPUs may be evicted from device memory to host memory at any time by the Unified
 * Memory driver in order to make room for other allocations.
 *
 * In a multi-GPU system where all GPUs have a non-zero value for the device attribute
 * ::musaDevAttrConcurrentManagedAccess, managed memory may not be populated when this
 * API returns and instead may be populated on access. In such systems, managed memory can
 * migrate to any processor's memory at any time. The Unified Memory driver will employ heuristics to
 * maintain data locality and prevent excessive page faults to the extent possible. The application
 * can also guide the driver about memory usage patterns via ::musaMemAdvise. The application
 * can also explicitly migrate memory to a desired processor's memory via
 * ::musaMemPrefetchAsync.
 *
 * In a multi-GPU system where all of the GPUs have a zero value for the device attribute
 * ::musaDevAttrConcurrentManagedAccess and all the GPUs have peer-to-peer support
 * with each other, the physical storage for managed memory is created on the GPU which is active
 * at the time ::musaMallocManaged is called. All other GPUs will reference the data at reduced
 * bandwidth via peer mappings over the PCIe bus. The Unified Memory driver does not migrate
 * memory among such GPUs.
 *
 * In a multi-GPU system where not all GPUs have peer-to-peer support with each other and
 * where the value of the device attribute ::musaDevAttrConcurrentManagedAccess
 * is zero for at least one of those GPUs, the location chosen for physical storage of managed
 * memory is system-dependent.
 * - On Linux, the location chosen will be device memory as long as the current set of active
 * contexts are on devices that either have peer-to-peer support with each other or have a
 * non-zero value for the device attribute ::musaDevAttrConcurrentManagedAccess.
 * If there is an active context on a GPU that does not have a non-zero value for that device
 * attribute and it does not have peer-to-peer support with the other devices that have active
 * contexts on them, then the location for physical storage will be 'zero-copy' or host memory.
 * Note that this means that managed memory that is located in device memory is migrated to
 * host memory if a new context is created on a GPU that doesn't have a non-zero value for
 * the device attribute and does not support peer-to-peer with at least one of the other devices
 * that has an active context. This in turn implies that context creation may fail if there is
 * insufficient host memory to migrate all managed allocations.
 * - On Windows, the physical storage is always created in 'zero-copy' or host memory.
 * All GPUs will reference the data at reduced bandwidth over the PCIe bus. In these
 * circumstances, use of the environment variable MUSA_VISIBLE_DEVICES is recommended to
 * restrict MUSA to only use those GPUs that have peer-to-peer support.
 * Alternatively, users can also set MUSA_MANAGED_FORCE_DEVICE_ALLOC to a non-zero
 * value to force the driver to always use device memory for physical storage.
 * When this environment variable is set to a non-zero value, all devices used in
 * that process that support managed memory have to be peer-to-peer compatible
 * with each other. The error ::musaErrorInvalidDevice will be returned if a device
 * that supports managed memory is used and it is not peer-to-peer compatible with
 * any of the other managed memory supporting devices that were previously used in
 * that process, even if ::musaDeviceReset has been called on those devices. These
 * environment variables are described in the MUSA programming guide under the
 * "MUSA environment variables" section.
 * - On ARM, managed memory is not available on discrete gpu with Drive PX-2.
 *
 * \param devPtr - Pointer to allocated device memory
 * \param size   - Requested allocation size in bytes
 * \param flags  - Must be either ::musaMemAttachGlobal or ::musaMemAttachHost (defaults to ::musaMemAttachGlobal)
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorMemoryAllocation,
 * ::musaErrorNotSupported,
 * ::musaErrorInvalidValue
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaMallocPitch, ::musaFree, ::musaMallocArray, ::musaFreeArray,
 * ::musaMalloc3D, ::musaMalloc3DArray,
 * \ref ::musaMallocHost(void**, size_t) "musaMallocHost (C API)",
 * ::musaFreeHost, ::musaHostAlloc, ::musaDeviceGetAttribute, ::musaStreamAttachMemAsync
 */
template<class T>
static __inline__ __host__ musaError_t musaMallocManaged(
  T            **devPtr,
  size_t         size,
  unsigned int   flags = musaMemAttachGlobal
)
{
  return ::musaMallocManaged((void**)(void*)devPtr, size, flags);
}

/**
 * \brief Attach memory to a stream asynchronously
 *
 * Enqueues an operation in \p stream to specify stream association of
 * \p length bytes of memory starting from \p devPtr. This function is a
 * stream-ordered operation, meaning that it is dependent on, and will
 * only take effect when, previous work in stream has completed. Any
 * previous association is automatically replaced.
 *
 * \p devPtr must point to an one of the following types of memories:
 * - managed memory declared using the __managed__ keyword or allocated with
 *   ::musaMallocManaged.
 * - a valid host-accessible region of system-allocated pageable memory. This
 *   type of memory may only be specified if the device associated with the
 *   stream reports a non-zero value for the device attribute
 *   ::musaDevAttrPageableMemoryAccess.
 *
 * For managed allocations, \p length must be either zero or the entire
 * allocation's size. Both indicate that the entire allocation's stream
 * association is being changed. Currently, it is not possible to change stream
 * association for a portion of a managed allocation.
 *
 * For pageable allocations, \p length must be non-zero.
 *
 * The stream association is specified using \p flags which must be
 * one of ::musaMemAttachGlobal, ::musaMemAttachHost or ::musaMemAttachSingle.
 * The default value for \p flags is ::musaMemAttachSingle
 * If the ::musaMemAttachGlobal flag is specified, the memory can be accessed
 * by any stream on any device.
 * If the ::musaMemAttachHost flag is specified, the program makes a guarantee
 * that it won't access the memory on the device from any stream on a device that
 * has a zero value for the device attribute ::musaDevAttrConcurrentManagedAccess.
 * If the ::musaMemAttachSingle flag is specified and \p stream is associated with
 * a device that has a zero value for the device attribute ::musaDevAttrConcurrentManagedAccess,
 * the program makes a guarantee that it will only access the memory on the device
 * from \p stream. It is illegal to attach singly to the NULL stream, because the
 * NULL stream is a virtual global stream and not a specific stream. An error will
 * be returned in this case.
 *
 * When memory is associated with a single stream, the Unified Memory system will
 * allow CPU access to this memory region so long as all operations in \p stream
 * have completed, regardless of whether other streams are active. In effect,
 * this constrains exclusive ownership of the managed memory region by
 * an active GPU to per-stream activity instead of whole-GPU activity.
 *
 * Accessing memory on the device from streams that are not associated with
 * it will produce undefined results. No error checking is performed by the
 * Unified Memory system to ensure that kernels launched into other streams
 * do not access this region.
 *
 * It is a program's responsibility to order calls to ::musaStreamAttachMemAsync
 * via events, synchronization or other means to ensure legal access to memory
 * at all times. Data visibility and coherency will be changed appropriately
 * for all kernels which follow a stream-association change.
 *
 * If \p stream is destroyed while data is associated with it, the association is
 * removed and the association reverts to the default visibility of the allocation
 * as specified at ::musaMallocManaged. For __managed__ variables, the default
 * association is always ::musaMemAttachGlobal. Note that destroying a stream is an
 * asynchronous operation, and as a result, the change to default association won't
 * happen until all work in the stream has completed.
 *
 * \param stream  - Stream in which to enqueue the attach operation
 * \param devPtr  - Pointer to memory (must be a pointer to managed memory or
 *                  to a valid host-accessible region of system-allocated
 *                  memory)
 * \param length  - Length of memory (defaults to zero)
 * \param flags   - Must be one of ::musaMemAttachGlobal, ::musaMemAttachHost or ::musaMemAttachSingle (defaults to ::musaMemAttachSingle)
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorNotReady,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidResourceHandle
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaStreamCreate, ::musaStreamCreateWithFlags, ::musaStreamWaitEvent, ::musaStreamSynchronize, ::musaStreamAddCallback, ::musaStreamDestroy, ::musaMallocManaged
 */
template<class T>
static __inline__ __host__ musaError_t musaStreamAttachMemAsync(
  musaStream_t   stream,
  T              *devPtr,
  size_t         length = 0,
  unsigned int   flags  = musaMemAttachSingle
)
{
  return ::musaStreamAttachMemAsync(stream, (void*)devPtr, length, flags);
}

template<class T>
static __inline__ __host__ musaError_t musaMalloc(
  T      **devPtr,
  size_t   size
)
{
  return ::musaMalloc((void**)(void*)devPtr, size);
}

template<class T>
static __inline__ __host__ musaError_t musaMallocHost(
  T            **ptr,
  size_t         size,
  unsigned int   flags = 0
)
{
  return musaMallocHost((void**)(void*)ptr, size, flags);
}

template<class T>
static __inline__ __host__ musaError_t musaMallocPitch(
  T      **devPtr,
  size_t  *pitch,
  size_t   width,
  size_t   height
)
{
  return ::musaMallocPitch((void**)(void*)devPtr, pitch, width, height);
}

/**
 * \brief Allocate from a pool
 *
 * This is an alternate spelling for musaMallocFromPoolAsync
 * made available through operator overloading.
 *
 * \sa ::musaMallocFromPoolAsync,
 * \ref ::musaMallocAsync(void** ptr, size_t size, musaStream_t hStream)  "musaMallocAsync (C API)"
 */
static __inline__ __host__ musaError_t musaMallocAsync(
  void        **ptr,
  size_t        size,
  musaMemPool_t memPool,
  musaStream_t  stream
)
{
  return ::musaMallocFromPoolAsync(ptr, size, memPool, stream);
}

template<class T>
static __inline__ __host__ musaError_t musaMallocAsync(
  T           **ptr,
  size_t        size,
  musaMemPool_t memPool,
  musaStream_t  stream
)
{
  return ::musaMallocFromPoolAsync((void**)(void*)ptr, size, memPool, stream);
}

template<class T>
static __inline__ __host__ musaError_t musaMallocAsync(
  T           **ptr,
  size_t        size,
  musaStream_t  stream
)
{
  return ::musaMallocAsync((void**)(void*)ptr, size, stream);
}

template<class T>
static __inline__ __host__ musaError_t musaMallocFromPoolAsync(
  T           **ptr,
  size_t        size,
  musaMemPool_t memPool,
  musaStream_t  stream
)
{
  return ::musaMallocFromPoolAsync((void**)(void*)ptr, size, memPool, stream);
}

#if defined(__MUSACC__)

/**
 * \brief \hl Copies data to the given symbol on the device
 *
 * Copies \p count bytes from the memory area pointed to by \p src
 * to the memory area \p offset bytes from the start of symbol
 * \p symbol. The memory areas may not overlap. \p symbol is a variable that
 * resides in global or constant memory space. \p kind can be either
 * ::musaMemcpyHostToDevice or ::musaMemcpyDeviceToDevice.
 *
 * \param symbol - Device symbol reference
 * \param src    - Source memory address
 * \param count  - Size in bytes to copy
 * \param offset - Offset from start of symbol in bytes
 * \param kind   - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidSymbol,
 * ::musaErrorInvalidMemcpyDirection,
 * ::musaErrorNoKernelImageForDevice
 * \notefnerr
 * \note_sync
 * \note_string_api_deprecation
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaMemcpy, ::musaMemcpy2D,
 * ::musaMemcpy2DToArray, ::musaMemcpy2DFromArray,
 * ::musaMemcpy2DArrayToArray,
 * ::musaMemcpyFromSymbol, ::musaMemcpyAsync, ::musaMemcpy2DAsync,
 * ::musaMemcpy2DToArrayAsync,
 * ::musaMemcpy2DFromArrayAsync,
 * ::musaMemcpyToSymbolAsync, ::musaMemcpyFromSymbolAsync
 */
template<class T>
static __inline__ __host__ musaError_t musaMemcpyToSymbol(
  const T                   &symbol,
  const void                *src,
        size_t               count,
        size_t               offset = 0,
        enum musaMemcpyKind  kind   = musaMemcpyHostToDevice
)
{
  return ::musaMemcpyToSymbol((const void*)&symbol, src, count, offset, kind);
}

/**
 * \brief \hl Copies data to the given symbol on the device
 *
 * Copies \p count bytes from the memory area pointed to by \p src
 * to the memory area \p offset bytes from the start of symbol
 * \p symbol. The memory areas may not overlap. \p symbol is a variable that
 * resides in global or constant memory space. \p kind can be either
 * ::musaMemcpyHostToDevice or ::musaMemcpyDeviceToDevice.
 *
 * ::musaMemcpyToSymbolAsync() is asynchronous with respect to the host, so
 * the call may return before the copy is complete. The copy can optionally
 * be associated to a stream by passing a non-zero \p stream argument. If
 * \p kind is ::musaMemcpyHostToDevice and \p stream is non-zero, the copy
 * may overlap with operations in other streams.
 *
 * \param symbol - Device symbol reference
 * \param src    - Source memory address
 * \param count  - Size in bytes to copy
 * \param offset - Offset from start of symbol in bytes
 * \param kind   - Type of transfer
 * \param stream - Stream identifier
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidSymbol,
 * ::musaErrorInvalidMemcpyDirection,
 * ::musaErrorNoKernelImageForDevice
 * \notefnerr
 * \note_async
 * \note_string_api_deprecation
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaMemcpy, ::musaMemcpy2D,
 * ::musaMemcpy2DToArray, ::musaMemcpy2DFromArray,
 * ::musaMemcpy2DArrayToArray, ::musaMemcpyToSymbol,
 * ::musaMemcpyFromSymbol, ::musaMemcpyAsync, ::musaMemcpy2DAsync,
 * ::musaMemcpy2DToArrayAsync,
 * ::musaMemcpy2DFromArrayAsync,
 * ::musaMemcpyFromSymbolAsync
 */
template<class T>
static __inline__ __host__ musaError_t musaMemcpyToSymbolAsync(
  const T                   &symbol,
  const void                *src,
        size_t               count,
        size_t               offset = 0,
        enum musaMemcpyKind  kind   = musaMemcpyHostToDevice,
        musaStream_t         stream = 0
)
{
  return ::musaMemcpyToSymbolAsync((const void*)&symbol, src, count, offset, kind, stream);
}

/**
 * \brief \hl Copies data from the given symbol on the device
 *
 * Copies \p count bytes from the memory area \p offset bytes
 * from the start of symbol \p symbol to the memory area pointed to by \p dst.
 * The memory areas may not overlap. \p symbol is a variable that
 * resides in global or constant memory space. \p kind can be either
 * ::musaMemcpyDeviceToHost or ::musaMemcpyDeviceToDevice.
 *
 * \param dst    - Destination memory address
 * \param symbol - Device symbol reference
 * \param count  - Size in bytes to copy
 * \param offset - Offset from start of symbol in bytes
 * \param kind   - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidSymbol,
 * ::musaErrorInvalidMemcpyDirection,
 * ::musaErrorNoKernelImageForDevice
 * \notefnerr
 * \note_sync
 * \note_string_api_deprecation
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaMemcpy, ::musaMemcpy2D,
 * ::musaMemcpy2DToArray, ::musaMemcpy2DFromArray,
 * ::musaMemcpy2DArrayToArray, ::musaMemcpyToSymbol,
 * ::musaMemcpyAsync, ::musaMemcpy2DAsync,
 * ::musaMemcpy2DToArrayAsync,
 * ::musaMemcpy2DFromArrayAsync,
 * ::musaMemcpyToSymbolAsync, ::musaMemcpyFromSymbolAsync
 */
template<class T>
static __inline__ __host__ musaError_t musaMemcpyFromSymbol(
        void                *dst,
  const T                   &symbol,
        size_t               count,
        size_t               offset = 0,
        enum musaMemcpyKind  kind   = musaMemcpyDeviceToHost
)
{
  return ::musaMemcpyFromSymbol(dst, (const void*)&symbol, count, offset, kind);
}

/**
 * \brief \hl Copies data from the given symbol on the device
 *
 * Copies \p count bytes from the memory area \p offset bytes
 * from the start of symbol \p symbol to the memory area pointed to by \p dst.
 * The memory areas may not overlap. \p symbol is a variable that resides in
 * global or constant memory space. \p kind can be either
 * ::musaMemcpyDeviceToHost or ::musaMemcpyDeviceToDevice.
 *
 * ::musaMemcpyFromSymbolAsync() is asynchronous with respect to the host, so
 * the call may return before the copy is complete. The copy can optionally be
 * associated to a stream by passing a non-zero \p stream argument. If \p kind
 * is ::musaMemcpyDeviceToHost and \p stream is non-zero, the copy may overlap
 * with operations in other streams.
 *
 * \param dst    - Destination memory address
 * \param symbol - Device symbol reference
 * \param count  - Size in bytes to copy
 * \param offset - Offset from start of symbol in bytes
 * \param kind   - Type of transfer
 * \param stream - Stream identifier
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidSymbol,
 * ::musaErrorInvalidMemcpyDirection,
 * ::musaErrorNoKernelImageForDevice
 * \notefnerr
 * \note_async
 * \note_string_api_deprecation
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaMemcpy, ::musaMemcpy2D,
 * ::musaMemcpy2DToArray, ::musaMemcpy2DFromArray,
 * ::musaMemcpy2DArrayToArray, ::musaMemcpyToSymbol,
 * ::musaMemcpyFromSymbol, ::musaMemcpyAsync, ::musaMemcpy2DAsync,
 * ::musaMemcpy2DToArrayAsync,
 * ::musaMemcpy2DFromArrayAsync,
 * ::musaMemcpyToSymbolAsync
 */
template<class T>
static __inline__ __host__ musaError_t musaMemcpyFromSymbolAsync(
        void                *dst,
  const T                   &symbol,
        size_t               count,
        size_t               offset = 0,
        enum musaMemcpyKind  kind   = musaMemcpyDeviceToHost,
        musaStream_t         stream = 0
)
{
  return ::musaMemcpyFromSymbolAsync(dst, (const void*)&symbol, count, offset, kind, stream);
}

/**
 * \brief Creates a memcpy node to copy to a symbol on the device and adds it to a graph
 *
 * Creates a new memcpy node to copy to \p symbol and adds it to \p graph with
 * \p numDependencies dependencies specified via \p pDependencies.
 * It is possible for \p numDependencies to be 0, in which case the node will be placed
 * at the root of the graph. \p pDependencies may not have any duplicate entries.
 * A handle to the new node will be returned in \p pGraphNode.
 *
 * When the graph is launched, the node will copy \p count bytes from the memory area
 * pointed to by \p src to the memory area pointed to by \p offset bytes from the start
 * of symbol \p symbol. The memory areas may not overlap. \p symbol is a variable that
 * resides in global or constant memory space. \p kind can be either
 * ::musaMemcpyHostToDevice, ::musaMemcpyDeviceToDevice, or ::musaMemcpyDefault.
 * Passing ::musaMemcpyDefault is recommended, in which case the type of
 * transfer is inferred from the pointer values. However, ::musaMemcpyDefault
 * is only allowed on systems that support unified virtual addressing.
 *
 * Memcpy nodes have some additional restrictions with regards to managed memory, if the
 * system contains at least one device which has a zero value for the device attribute
 * ::musaDevAttrConcurrentManagedAccess.
 *
 * \param pGraphNode      - Returns newly created node
 * \param graph           - Graph to which to add the node
 * \param pDependencies   - Dependencies of the node
 * \param numDependencies - Number of dependencies
 * \param symbol          - Device symbol address
 * \param src             - Source memory address
 * \param count           - Size in bytes to copy
 * \param offset          - Offset from start of symbol in bytes
 * \param kind            - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue
 * \note_graph_thread_safety
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa
 * ::musaMemcpyToSymbol,
 * ::musaGraphAddMemcpyNode,
 * ::musaGraphAddMemcpyNodeFromSymbol,
 * ::musaGraphMemcpyNodeGetParams,
 * ::musaGraphMemcpyNodeSetParams,
 * ::musaGraphMemcpyNodeSetParamsToSymbol,
 * ::musaGraphMemcpyNodeSetParamsFromSymbol,
 * ::musaGraphCreate,
 * ::musaGraphDestroyNode,
 * ::musaGraphAddChildGraphNode,
 * ::musaGraphAddEmptyNode,
 * ::musaGraphAddKernelNode,
 * ::musaGraphAddHostNode,
 * ::musaGraphAddMemsetNode
 */
template<class T>
static __inline__ __host__ musaError_t musaGraphAddMemcpyNodeToSymbol(
    musaGraphNode_t *pGraphNode,
    musaGraph_t graph,
    const musaGraphNode_t *pDependencies,
    size_t numDependencies,
    const T &symbol,
    const void* src,
    size_t count,
    size_t offset,
    enum musaMemcpyKind kind)
{
  return ::musaGraphAddMemcpyNodeToSymbol(pGraphNode, graph, pDependencies, numDependencies, (const void*)&symbol, src, count, offset, kind);
}

/**
 * \brief Creates a memcpy node to copy from a symbol on the device and adds it to a graph
 *
 * Creates a new memcpy node to copy from \p symbol and adds it to \p graph with
 * \p numDependencies dependencies specified via \p pDependencies.
 * It is possible for \p numDependencies to be 0, in which case the node will be placed
 * at the root of the graph. \p pDependencies may not have any duplicate entries.
 * A handle to the new node will be returned in \p pGraphNode.
 *
 * When the graph is launched, the node will copy \p count bytes from the memory area
 * pointed to by \p offset bytes from the start of symbol \p symbol to the memory area
 *  pointed to by \p dst. The memory areas may not overlap. \p symbol is a variable
 *  that resides in global or constant memory space. \p kind can be either
 * ::musaMemcpyDeviceToHost, ::musaMemcpyDeviceToDevice, or ::musaMemcpyDefault.
 * Passing ::musaMemcpyDefault is recommended, in which case the type of transfer
 * is inferred from the pointer values. However, ::musaMemcpyDefault is only
 * allowed on systems that support unified virtual addressing.
 *
 * Memcpy nodes have some additional restrictions with regards to managed memory, if the
 * system contains at least one device which has a zero value for the device attribute
 * ::musaDevAttrConcurrentManagedAccess.
 *
 * \param pGraphNode      - Returns newly created node
 * \param graph           - Graph to which to add the node
 * \param pDependencies   - Dependencies of the node
 * \param numDependencies - Number of dependencies
 * \param dst             - Destination memory address
 * \param symbol          - Device symbol address
 * \param count           - Size in bytes to copy
 * \param offset          - Offset from start of symbol in bytes
 * \param kind            - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue
 * \note_graph_thread_safety
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa
 * ::musaMemcpyFromSymbol,
 * ::musaGraphAddMemcpyNode,
 * ::musaGraphAddMemcpyNodeToSymbol,
 * ::musaGraphMemcpyNodeGetParams,
 * ::musaGraphMemcpyNodeSetParams,
 * ::musaGraphMemcpyNodeSetParamsFromSymbol,
 * ::musaGraphMemcpyNodeSetParamsToSymbol,
 * ::musaGraphCreate,
 * ::musaGraphDestroyNode,
 * ::musaGraphAddChildGraphNode,
 * ::musaGraphAddEmptyNode,
 * ::musaGraphAddKernelNode,
 * ::musaGraphAddHostNode,
 * ::musaGraphAddMemsetNode
 */
template<class T>
static __inline__ __host__ musaError_t musaGraphAddMemcpyNodeFromSymbol(
    musaGraphNode_t* pGraphNode,
    musaGraph_t graph,
    const musaGraphNode_t* pDependencies,
    size_t numDependencies,
    void* dst,
    const T &symbol,
    size_t count,
    size_t offset,
    enum musaMemcpyKind kind)
{
  return ::musaGraphAddMemcpyNodeFromSymbol(pGraphNode, graph, pDependencies, numDependencies, dst, (const void*)&symbol, count, offset, kind);
}

/**
 * \brief Sets a memcpy node's parameters to copy to a symbol on the device
 *
 * Sets the parameters of memcpy node \p node to the copy described by the provided parameters.
 *
 * When the graph is launched, the node will copy \p count bytes from the memory area
 * pointed to by \p src to the memory area pointed to by \p offset bytes from the start
 * of symbol \p symbol. The memory areas may not overlap. \p symbol is a variable that
 * resides in global or constant memory space. \p kind can be either
 * ::musaMemcpyHostToDevice, ::musaMemcpyDeviceToDevice, or ::musaMemcpyDefault.
 * Passing ::musaMemcpyDefault is recommended, in which case the type of
 * transfer is inferred from the pointer values. However, ::musaMemcpyDefault
 * is only allowed on systems that support unified virtual addressing.
 *
 * \param node            - Node to set the parameters for
 * \param symbol          - Device symbol address
 * \param src             - Source memory address
 * \param count           - Size in bytes to copy
 * \param offset          - Offset from start of symbol in bytes
 * \param kind            - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue
 * \note_graph_thread_safety
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa
 * ::musaMemcpyToSymbol,
 * ::musaGraphMemcpyNodeSetParams,
 * ::musaGraphMemcpyNodeSetParamsFromSymbol,
 * ::musaGraphAddMemcpyNode,
 * ::musaGraphMemcpyNodeGetParams
 */
template<class T>
static __inline__ __host__ musaError_t musaGraphMemcpyNodeSetParamsToSymbol(
    musaGraphNode_t node,
    const T &symbol,
    const void* src,
    size_t count,
    size_t offset,
    enum musaMemcpyKind kind)
{
  return ::musaGraphMemcpyNodeSetParamsToSymbol(node, (const void*)&symbol, src, count, offset, kind);
}

/**
 * \brief Sets a memcpy node's parameters to copy from a symbol on the device
 *
 * Sets the parameters of memcpy node \p node to the copy described by the provided parameters.
 *
 * When the graph is launched, the node will copy \p count bytes from the memory area
 * pointed to by \p offset bytes from the start of symbol \p symbol to the memory area
 *  pointed to by \p dst. The memory areas may not overlap. \p symbol is a variable
 *  that resides in global or constant memory space. \p kind can be either
 * ::musaMemcpyDeviceToHost, ::musaMemcpyDeviceToDevice, or ::musaMemcpyDefault.
 * Passing ::musaMemcpyDefault is recommended, in which case the type of transfer
 * is inferred from the pointer values. However, ::musaMemcpyDefault is only
 * allowed on systems that support unified virtual addressing.
 *
 * \param node            - Node to set the parameters for
 * \param dst             - Destination memory address
 * \param symbol          - Device symbol address
 * \param count           - Size in bytes to copy
 * \param offset          - Offset from start of symbol in bytes
 * \param kind            - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue
 * \note_graph_thread_safety
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa
 * ::musaMemcpyFromSymbol,
 * ::musaGraphMemcpyNodeSetParams,
 * ::musaGraphMemcpyNodeSetParamsToSymbol,
 * ::musaGraphAddMemcpyNode,
 * ::musaGraphMemcpyNodeGetParams
 */
template<class T>
static __inline__ __host__ musaError_t musaGraphMemcpyNodeSetParamsFromSymbol(
    musaGraphNode_t node,
    void* dst,
    const T &symbol,
    size_t count,
    size_t offset,
    enum musaMemcpyKind kind)
{
  return ::musaGraphMemcpyNodeSetParamsFromSymbol(node, dst, (const void*)&symbol, count, offset, kind);
}

/**
 * \brief Sets the parameters for a memcpy node in the given graphExec to copy to a symbol on the device
 *
 * Updates the work represented by \p node in \p hGraphExec as though \p node had 
 * contained the given params at instantiation.  \p node must remain in the graph which was 
 * used to instantiate \p hGraphExec.  Changed edges to and from \p node are ignored.
 *
 * \p src and \p symbol must be allocated from the same contexts as the original source and
 * destination memory.  The instantiation-time memory operands must be 1-dimensional.
 * Zero-length operations are not supported.
 *
 * The modifications only affect future launches of \p hGraphExec.  Already enqueued 
 * or running launches of \p hGraphExec are not affected by this call.  \p node is also 
 * not modified by this call.
 *
 * Returns ::musaErrorInvalidValue if the memory operands' mappings changed or
 * the original memory operands are multidimensional.
 *
 * \param hGraphExec      - The executable graph in which to set the specified node
 * \param node            - Memcpy node from the graph which was used to instantiate graphExec
 * \param symbol          - Device symbol address
 * \param src             - Source memory address
 * \param count           - Size in bytes to copy
 * \param offset          - Offset from start of symbol in bytes
 * \param kind            - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue
 * \note_graph_thread_safety
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa
 * ::musaGraphAddMemcpyNode,
 * ::musaGraphAddMemcpyNodeToSymbol,
 * ::musaGraphMemcpyNodeSetParams,
 * ::musaGraphMemcpyNodeSetParamsToSymbol,
 * ::musaGraphInstantiate,
 * ::musaGraphExecMemcpyNodeSetParams,
 * ::musaGraphExecMemcpyNodeSetParamsFromSymbol,
 * ::musaGraphExecKernelNodeSetParams,
 * ::musaGraphExecMemsetNodeSetParams,
 * ::musaGraphExecHostNodeSetParams
 */
template<class T>
static __inline__ __host__ musaError_t musaGraphExecMemcpyNodeSetParamsToSymbol(
    musaGraphExec_t hGraphExec,
    musaGraphNode_t node,
    const T &symbol,
    const void* src,
    size_t count,
    size_t offset,
    enum musaMemcpyKind kind)
{
    return ::musaGraphExecMemcpyNodeSetParamsToSymbol(hGraphExec, node, (const void*)&symbol, src, count, offset, kind);
}

/**
 * \brief Sets the parameters for a memcpy node in the given graphExec to copy from a symbol on the device
 *
 * Updates the work represented by \p node in \p hGraphExec as though \p node had 
 * contained the given params at instantiation.  \p node must remain in the graph which was 
 * used to instantiate \p hGraphExec.  Changed edges to and from \p node are ignored.
 *
 * \p symbol and \p dst must be allocated from the same contexts as the original source and
 * destination memory.  The instantiation-time memory operands must be 1-dimensional.
 * Zero-length operations are not supported.
 *
 * The modifications only affect future launches of \p hGraphExec.  Already enqueued 
 * or running launches of \p hGraphExec are not affected by this call.  \p node is also 
 * not modified by this call.
 *
 * Returns ::musaErrorInvalidValue if the memory operands' mappings changed or
 * the original memory operands are multidimensional.
 *
 * \param hGraphExec      - The executable graph in which to set the specified node
 * \param node            - Memcpy node from the graph which was used to instantiate graphExec
 * \param dst             - Destination memory address
 * \param symbol          - Device symbol address
 * \param count           - Size in bytes to copy
 * \param offset          - Offset from start of symbol in bytes
 * \param kind            - Type of transfer
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue
 * \note_graph_thread_safety
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa
 * ::musaGraphAddMemcpyNode,
 * ::musaGraphAddMemcpyNodeFromSymbol,
 * ::musaGraphMemcpyNodeSetParams,
 * ::musaGraphMemcpyNodeSetParamsFromSymbol,
 * ::musaGraphInstantiate,
 * ::musaGraphExecMemcpyNodeSetParams,
 * ::musaGraphExecMemcpyNodeSetParamsToSymbol,
 * ::musaGraphExecKernelNodeSetParams,
 * ::musaGraphExecMemsetNodeSetParams,
 * ::musaGraphExecHostNodeSetParams
 */
template<class T>
static __inline__ __host__ musaError_t musaGraphExecMemcpyNodeSetParamsFromSymbol(
    musaGraphExec_t hGraphExec,
    musaGraphNode_t node,
    void* dst,
    const T &symbol,
    size_t count,
    size_t offset,
    enum musaMemcpyKind kind)
{
  return ::musaGraphExecMemcpyNodeSetParamsFromSymbol(hGraphExec, node, dst, (const void*)&symbol, count, offset, kind);
}

#if __cplusplus >= 201103

/**
 * \brief Creates a user object by wrapping a C++ object
 *
 * TODO detail
 *
 * \param object_out      - Location to return the user object handle
 * \param objectToWrap    - This becomes the \ptr argument to ::musaUserObjectCreate. A
 *                          lambda will be passed for the \p destroy argument, which calls
 *                          delete on this object pointer.
 * \param initialRefcount - The initial refcount to create the object with, typically 1. The
 *                          initial references are owned by the calling thread.
 * \param flags           - Currently it is required to pass musaUserObjectNoDestructorSync,
 *                          which is the only defined flag. This indicates that the destroy
 *                          callback cannot be waited on by any MUSA API. Users requiring
 *                          synchronization of the callback should signal its completion
 *                          manually.
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue
 *
 * \sa
 * ::musaUserObjectCreate
 */
template<class T>
static __inline__ __host__ musaError_t musaUserObjectCreate(
    musaUserObject_t *object_out,
    T *objectToWrap,
    unsigned int initialRefcount,
    unsigned int flags)
{
    return ::musaUserObjectCreate(
            object_out,
            objectToWrap,
            [](void *vpObj) { delete reinterpret_cast<T *>(vpObj); },
            initialRefcount,
            flags);
}

template<class T>
static __inline__ __host__ musaError_t musaUserObjectCreate(
    musaUserObject_t *object_out,
    T *objectToWrap,
    unsigned int initialRefcount,
    musaUserObjectFlags flags)
{
    return musaUserObjectCreate(object_out, objectToWrap, initialRefcount, (unsigned int)flags);
}

#endif

/**
 * \brief \hl Finds the address associated with a MUSA symbol
 *
 * Returns in \p *devPtr the address of symbol \p symbol on the device.
 * \p symbol can either be a variable that resides in global or constant memory space.
 * If \p symbol cannot be found, or if \p symbol is not declared
 * in the global or constant memory space, \p *devPtr is unchanged and the error
 * ::musaErrorInvalidSymbol is returned.
 *
 * \param devPtr - Return device pointer associated with symbol
 * \param symbol - Device symbol reference
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidSymbol,
 * ::musaErrorNoKernelImageForDevice
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaGetSymbolAddress(void**, const void*) "musaGetSymbolAddress (C API)",
 * \ref ::musaGetSymbolSize(size_t*, const T&) "musaGetSymbolSize (C++ API)"
 */
template<class T>
static __inline__ __host__ musaError_t musaGetSymbolAddress(
        void **devPtr,
  const T     &symbol
)
{
  return ::musaGetSymbolAddress(devPtr, (const void*)&symbol);
}

/**
 * \brief \hl Finds the size of the object associated with a MUSA symbol
 *
 * Returns in \p *size the size of symbol \p symbol. \p symbol must be a
 * variable that resides in global or constant memory space.
 * If \p symbol cannot be found, or if \p symbol is not declared
 * in global or constant memory space, \p *size is unchanged and the error
 * ::musaErrorInvalidSymbol is returned.
 *
 * \param size   - Size of object associated with symbol
 * \param symbol - Device symbol reference
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidSymbol,
 * ::musaErrorNoKernelImageForDevice
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaGetSymbolAddress(void**, const T&) "musaGetSymbolAddress (C++ API)",
 * \ref ::musaGetSymbolSize(size_t*, const void*) "musaGetSymbolSize (C API)"
 */
template<class T>
static __inline__ __host__ musaError_t musaGetSymbolSize(
        size_t *size,
  const T      &symbol
)
{
  return ::musaGetSymbolSize(size, (const void*)&symbol);
}

/**
 * \brief \hl Binds a memory area to a texture
 *
 * Binds \p size bytes of the memory area pointed to by \p devPtr to texture
 * reference \p tex. \p desc describes how the memory is interpreted when
 * fetching values from the texture. The \p offset parameter is an optional
 * byte offset as with the low-level
 * \ref ::musaBindTexture(size_t*, const struct textureReference*, const void*, const struct musaChannelFormatDesc*, size_t) "musaBindTexture()"
 * function. Any memory previously bound to \p tex is unbound.
 *
 * \param offset - Offset in bytes
 * \param tex    - Texture to bind
 * \param devPtr - Memory area on device
 * \param desc   - Channel format
 * \param size   - Size of the memory area pointed to by devPtr
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct textureReference*, const void*, const struct musaChannelFormatDesc*, size_t) "musaBindTexture (C API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode>&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTexture(
        size_t                           *offset,
  const struct texture<T, dim, readMode> &tex,
  const void                             *devPtr,
  const struct musaChannelFormatDesc     &desc,
        size_t                            size = UINT_MAX
)
{
  return ::musaBindTexture(offset, &tex, devPtr, &desc, size);
}

/**
 * \brief \hl Binds a memory area to a texture
 *
 * Binds \p size bytes of the memory area pointed to by \p devPtr to texture
 * reference \p tex. The channel descriptor is inherited from the texture
 * reference type. The \p offset parameter is an optional byte offset as with
 * the low-level
 * ::musaBindTexture(size_t*, const struct textureReference*, const void*, const struct musaChannelFormatDesc*, size_t)
 * function. Any memory previously bound to \p tex is unbound.
 *
 * \param offset - Offset in bytes
 * \param tex    - Texture to bind
 * \param devPtr - Memory area on device
 * \param size   - Size of the memory area pointed to by devPtr
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct textureReference*, const void*, const struct musaChannelFormatDesc*, size_t) "musaBindTexture (C API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode>&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTexture(
        size_t                           *offset,
  const struct texture<T, dim, readMode> &tex,
  const void                             *devPtr,
        size_t                            size = UINT_MAX
)
{
  return musaBindTexture(offset, tex, devPtr, tex.channelDesc, size);
}

/**
 * \brief \hl Binds a 2D memory area to a texture
 *
 * Binds the 2D memory area pointed to by \p devPtr to the
 * texture reference \p tex. The size of the area is constrained by
 * \p width in texel units, \p height in texel units, and \p pitch in byte
 * units. \p desc describes how the memory is interpreted when fetching values
 * from the texture. Any memory previously bound to \p tex is unbound.
 *
 * Since the hardware enforces an alignment requirement on texture base
 * addresses,
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D()"
 * returns in \p *offset a byte offset that
 * must be applied to texture fetches in order to read from the desired memory.
 * This offset must be divided by the texel size and passed to kernels that
 * read from the texture so they can be applied to the ::tex2D() function.
 * If the device memory pointer was returned from ::musaMalloc(), the offset is
 * guaranteed to be 0 and NULL may be passed as the \p offset parameter.
 *
 * \param offset - Offset in bytes
 * \param tex    - Texture reference to bind
 * \param devPtr - 2D memory area on device
 * \param desc   - Channel format
 * \param width  - Width in texel units
 * \param height - Height in texel units
 * \param pitch  - Pitch in bytes
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct textureReference*, const void*, const struct musaChannelFormatDesc*, size_t, size_t, size_t) "musaBindTexture2D (C API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode>&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTexture2D(
        size_t                           *offset,
  const struct texture<T, dim, readMode> &tex,
  const void                             *devPtr,
  const struct musaChannelFormatDesc     &desc,
  size_t                                  width,
  size_t                                  height,
  size_t                                  pitch
)
{
  return ::musaBindTexture2D(offset, &tex, devPtr, &desc, width, height, pitch);
}

/**
 * \brief \hl Binds a 2D memory area to a texture
 *
 * Binds the 2D memory area pointed to by \p devPtr to the
 * texture reference \p tex. The size of the area is constrained by
 * \p width in texel units, \p height in texel units, and \p pitch in byte
 * units. The channel descriptor is inherited from the texture reference
 * type. Any memory previously bound to \p tex is unbound.
 *
 * Since the hardware enforces an alignment requirement on texture base
 * addresses,
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D()"
 * returns in \p *offset a byte offset that
 * must be applied to texture fetches in order to read from the desired memory.
 * This offset must be divided by the texel size and passed to kernels that
 * read from the texture so they can be applied to the ::tex2D() function.
 * If the device memory pointer was returned from ::musaMalloc(), the offset is
 * guaranteed to be 0 and NULL may be passed as the \p offset parameter.
 *
 * \param offset - Offset in bytes
 * \param tex    - Texture reference to bind
 * \param devPtr - 2D memory area on device
 * \param width  - Width in texel units
 * \param height - Height in texel units
 * \param pitch  - Pitch in bytes
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct textureReference*, const void*, const struct musaChannelFormatDesc*, size_t, size_t, size_t) "musaBindTexture2D (C API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode>&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTexture2D(
        size_t                           *offset,
  const struct texture<T, dim, readMode> &tex,
  const void                             *devPtr,
  size_t                                  width,
  size_t                                  height,
  size_t                                  pitch
)
{
  return ::musaBindTexture2D(offset, &tex, devPtr, &tex.channelDesc, width, height, pitch);
}

/**
 * \brief \hl Binds an array to a texture
 *
 * Binds the MUSA array \p array to the texture reference \p tex.
 * \p desc describes how the memory is interpreted when fetching values from
 * the texture. Any MUSA array previously bound to \p tex is unbound.
 *
 * \param tex   - Texture to bind
 * \param array - Memory array on device
 * \param desc  - Channel format
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct textureReference*, musaArray_const_t, const struct musaChannelFormatDesc*) "musaBindTextureToArray (C API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode >&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTextureToArray(
  const struct texture<T, dim, readMode> &tex,
  musaArray_const_t                       array,
  const struct musaChannelFormatDesc     &desc
)
{
  return ::musaBindTextureToArray(&tex, array, &desc);
}

/**
 * \brief \hl Binds an array to a texture
 *
 * Binds the MUSA array \p array to the texture reference \p tex.
 * The channel descriptor is inherited from the MUSA array. Any MUSA array
 * previously bound to \p tex is unbound.
 *
 * \param tex   - Texture to bind
 * \param array - Memory array on device
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct textureReference*, musaArray_const_t, const struct musaChannelFormatDesc*) "musaBindTextureToArray (C API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode >&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTextureToArray(
  const struct texture<T, dim, readMode> &tex,
  musaArray_const_t                       array
)
{
  struct musaChannelFormatDesc desc;
  musaError_t                  err = ::musaGetChannelDesc(&desc, array);

  return err == musaSuccess ? musaBindTextureToArray(tex, array, desc) : err;
}

/**
 * \brief \hl Binds a mipmapped array to a texture
 *
 * Binds the MUSA mipmapped array \p mipmappedArray to the texture reference \p tex.
 * \p desc describes how the memory is interpreted when fetching values from
 * the texture. Any MUSA mipmapped array previously bound to \p tex is unbound.
 *
 * \param tex            - Texture to bind
 * \param mipmappedArray - Memory mipmapped array on device
 * \param desc           - Channel format
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct textureReference*, musaArray_const_t, const struct musaChannelFormatDesc*) "musaBindTextureToArray (C API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode >&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTextureToMipmappedArray(
  const struct texture<T, dim, readMode> &tex,
  musaMipmappedArray_const_t              mipmappedArray,
  const struct musaChannelFormatDesc     &desc
)
{
  return ::musaBindTextureToMipmappedArray(&tex, mipmappedArray, &desc);
}

/**
 * \brief \hl Binds a mipmapped array to a texture
 *
 * Binds the MUSA mipmapped array \p mipmappedArray to the texture reference \p tex.
 * The channel descriptor is inherited from the MUSA array. Any MUSA mipmapped array
 * previously bound to \p tex is unbound.
 *
 * \param tex            - Texture to bind
 * \param mipmappedArray - Memory mipmapped array on device
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct textureReference*, musaArray_const_t, const struct musaChannelFormatDesc*) "musaBindTextureToArray (C API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode >&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindTextureToMipmappedArray(
  const struct texture<T, dim, readMode> &tex,
  musaMipmappedArray_const_t              mipmappedArray
)
{
  struct musaChannelFormatDesc desc;
  musaArray_t                  levelArray;
  musaError_t                  err = ::musaGetMipmappedArrayLevel(&levelArray, mipmappedArray, 0);
  
  if (err != musaSuccess) {
      return err;
  }
  err = ::musaGetChannelDesc(&desc, levelArray);

  return err == musaSuccess ? musaBindTextureToMipmappedArray(tex, mipmappedArray, desc) : err;
}

/**
 * \brief \hl Unbinds a texture
 *
 * Unbinds the texture bound to \p tex. If \p texref is not currently bound, no operation is performed.
 *
 * \param tex - Texture to unbind
 *
 * \return 
 * ::musaSuccess,
 * ::musaErrorInvalidTexture
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct textureReference*) "musaUnbindTexture (C API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct texture<T, dim, readMode >&) "musaGetTextureAlignmentOffset (C++ API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaUnbindTexture(
  const struct texture<T, dim, readMode> &tex
)
{
  return ::musaUnbindTexture(&tex);
}

/**
 * \brief \hl Get the alignment offset of a texture
 *
 * Returns in \p *offset the offset that was returned when texture reference
 * \p tex was bound.
 *
 * \param offset - Offset of texture reference in bytes
 * \param tex    - Texture to get offset of
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidTexture,
 * ::musaErrorInvalidTextureBinding
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaCreateChannelDesc(void) "musaCreateChannelDesc (C++ API)",
 * ::musaGetChannelDesc, ::musaGetTextureReference,
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t) "musaBindTexture (C++ API)",
 * \ref ::musaBindTexture(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t) "musaBindTexture (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, const struct musaChannelFormatDesc&, size_t, size_t, size_t) "musaBindTexture2D (C++ API)",
 * \ref ::musaBindTexture2D(size_t*, const struct texture<T, dim, readMode>&, const void*, size_t, size_t, size_t) "musaBindTexture2D (C++ API, inherited channel descriptor)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindTextureToArray (C++ API)",
 * \ref ::musaBindTextureToArray(const struct texture<T, dim, readMode>&, musaArray_const_t) "musaBindTextureToArray (C++ API, inherited channel descriptor)",
 * \ref ::musaUnbindTexture(const struct texture<T, dim, readMode>&) "musaUnbindTexture (C++ API)",
 * \ref ::musaGetTextureAlignmentOffset(size_t*, const struct textureReference*) "musaGetTextureAlignmentOffset (C API)"
 */
template<class T, int dim, enum musaTextureReadMode readMode>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaGetTextureAlignmentOffset(
        size_t                           *offset,
  const struct texture<T, dim, readMode> &tex
)
{
  return ::musaGetTextureAlignmentOffset(offset, &tex);
}

/**
 * \brief \hl Sets the preferred cache configuration for a device function
 *
 * On devices where the L1 cache and shared memory use the same hardware
 * resources, this sets through \p cacheConfig the preferred cache configuration
 * for the function specified via \p func. This is only a preference. The
 * runtime will use the requested configuration if possible, but it is free to
 * choose a different configuration if required to execute \p func.
 *
 * \p func must be a pointer to a function that executes on the device.
 * The parameter specified by \p func must be declared as a \p __global__
 * function. If the specified function does not exist,
 * then ::musaErrorInvalidDeviceFunction is returned.
 *
 * This setting does nothing on devices where the size of the L1 cache and
 * shared memory are fixed.
 *
 * Launching a kernel with a different preference than the most recent
 * preference setting may insert a device-side synchronization point.
 *
 * The supported cache configurations are:
 * - ::musaFuncCachePreferNone: no preference for shared memory or L1 (default)
 * - ::musaFuncCachePreferShared: prefer larger shared memory and smaller L1 cache
 * - ::musaFuncCachePreferL1: prefer larger L1 cache and smaller shared memory
 *
 * \param func        - device function pointer
 * \param cacheConfig - Requested cache configuration
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDeviceFunction
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \ref ::musaLaunchKernel(const T *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, musaStream_t stream) "musaLaunchKernel (C++ API)",
 * \ref ::musaFuncSetCacheConfig(const void*, enum musaFuncCache) "musaFuncSetCacheConfig (C API)",
 * \ref ::musaFuncGetAttributes(struct musaFuncAttributes*, T*) "musaFuncGetAttributes (C++ API)",
 * ::musaSetDoubleForDevice,
 * ::musaSetDoubleForHost,
 * ::musaThreadGetCacheConfig,
 * ::musaThreadSetCacheConfig
 */
template<class T>
static __inline__ __host__ musaError_t musaFuncSetCacheConfig(
  T                  *func,
  enum musaFuncCache  cacheConfig
)
{
  return ::musaFuncSetCacheConfig((const void*)func, cacheConfig);
}

template<class T>
static __inline__ __host__ musaError_t musaFuncSetSharedMemConfig(
  T                        *func,
  enum musaSharedMemConfig  config
)
{
  return ::musaFuncSetSharedMemConfig((const void*)func, config);
}

#endif // __MUSACC__

/**
 * \brief Returns occupancy for a device function
 *
 * Returns in \p *numBlocks the maximum number of active blocks per
 * streaming multiprocessor for the device function.
 *
 * \param numBlocks       - Returned occupancy
 * \param func            - Kernel function for which occupancy is calulated
 * \param blockSize       - Block size the kernel is intended to be launched with
 * \param dynamicSMemSize - Per-block dynamic shared memory usage intended, in bytes
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDevice,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue,
 * ::musaErrorUnknown,
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSize
 * \sa ::musaOccupancyMaxPotentialBlockSizeWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
 * \sa ::musaOccupancyAvailableDynamicSMemPerBlock
 */
template<class T>
static __inline__ __host__ musaError_t musaOccupancyMaxActiveBlocksPerMultiprocessor(
    int   *numBlocks,
    T      func,
    int    blockSize,
    size_t dynamicSMemSize)
{
    return ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, (const void*)func, blockSize, dynamicSMemSize, musaOccupancyDefault);
}

/**
 * \brief Returns occupancy for a device function with the specified flags
 *
 * Returns in \p *numBlocks the maximum number of active blocks per
 * streaming multiprocessor for the device function.
 *
 * The \p flags parameter controls how special cases are handled. Valid flags include:
 *
 * - ::musaOccupancyDefault: keeps the default behavior as
 *   ::musaOccupancyMaxActiveBlocksPerMultiprocessor
 *
 * - ::musaOccupancyDisableCachingOverride: suppresses the default behavior
 *   on platform where global caching affects occupancy. On such platforms, if caching
 *   is enabled, but per-block SM resource usage would result in zero occupancy, the
 *   occupancy calculator will calculate the occupancy as if caching is disabled.
 *   Setting this flag makes the occupancy calculator to return 0 in such cases.
 *   More information can be found about this feature in the "Unified L1/Texture Cache"
 *   section of the Maxwell tuning guide.
 *
 * \param numBlocks       - Returned occupancy
 * \param func            - Kernel function for which occupancy is calulated
 * \param blockSize       - Block size the kernel is intended to be launched with
 * \param dynamicSMemSize - Per-block dynamic shared memory usage intended, in bytes
 * \param flags           - Requested behavior for the occupancy calculator
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDevice,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue,
 * ::musaErrorUnknown,
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessor
 * \sa ::musaOccupancyMaxPotentialBlockSize
 * \sa ::musaOccupancyMaxPotentialBlockSizeWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
 * \sa ::musaOccupancyAvailableDynamicSMemPerBlock
 */
template<class T>
static __inline__ __host__ musaError_t musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int         *numBlocks,
    T            func,
    int          blockSize,
    size_t       dynamicSMemSize,
    unsigned int flags)
{
    return ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, (const void*)func, blockSize, dynamicSMemSize, flags);
}

/**
 * Helper functor for musaOccupancyMaxPotentialBlockSize
 */
class __musaOccupancyB2DHelper {
  size_t n;
public:
  inline __host__ MUSART_DEVICE __musaOccupancyB2DHelper(size_t n_) : n(n_) {}
  inline __host__ MUSART_DEVICE size_t operator()(int)
  {
      return n;
  }
};

/**
 * \brief Returns grid and block size that achieves maximum potential occupancy for a device function
 *
 * Returns in \p *minGridSize and \p *blocksize a suggested grid /
 * block size pair that achieves the best potential occupancy
 * (i.e. the maximum number of active warps with the smallest number
 * of blocks).
 *
 * The \p flags parameter controls how special cases are handled. Valid flags include:
 *
 * - ::musaOccupancyDefault: keeps the default behavior as
 *   ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
 *
 * - ::musaOccupancyDisableCachingOverride: This flag suppresses the default behavior
 *   on platform where global caching affects occupancy. On such platforms, if caching
 *   is enabled, but per-block SM resource usage would result in zero occupancy, the
 *   occupancy calculator will calculate the occupancy as if caching is disabled.
 *   Setting this flag makes the occupancy calculator to return 0 in such cases.
 *   More information can be found about this feature in the "Unified L1/Texture Cache"
 *   section of the Maxwell tuning guide.
 *
 * \param minGridSize - Returned minimum grid size needed to achieve the best potential occupancy
 * \param blockSize   - Returned block size
 * \param func        - Device function symbol
 * \param blockSizeToDynamicSMemSize - A unary function / functor that takes block size, and returns the size, in bytes, of dynamic shared memory needed for a block
 * \param blockSizeLimit  - The maximum block size \p func is designed to work with. 0 means no limit.
 * \param flags       - Requested behavior for the occupancy calculator
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDevice,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue,
 * ::musaErrorUnknown,
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessor
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSize
 * \sa ::musaOccupancyMaxPotentialBlockSizeWithFlags
 * \sa ::musaOccupancyAvailableDynamicSMemPerBlock
 */

template<typename UnaryFunction, class T>
static __inline__ __host__ MUSART_DEVICE musaError_t musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(
    int           *minGridSize,
    int           *blockSize,
    T              func,
    UnaryFunction  blockSizeToDynamicSMemSize,
    int            blockSizeLimit = 0,
    unsigned int   flags = 0)
{
    musaError_t status;

    // Device and function properties
    int                       device;
    struct musaFuncAttributes attr;

    // Limits
    int maxThreadsPerMultiProcessor;
    int warpSize;
    int devMaxThreadsPerBlock;
    int multiProcessorCount;
    int funcMaxThreadsPerBlock;
    int occupancyLimit;
    int granularity;

    // Recorded maximum
    int maxBlockSize = 0;
    int numBlocks    = 0;
    int maxOccupancy = 0;

    // Temporary
    int blockSizeToTryAligned;
    int blockSizeToTry;
    int blockSizeLimitAligned;
    int occupancyInBlocks;
    int occupancyInThreads;
    size_t dynamicSMemSize;

    ///////////////////////////
    // Check user input
    ///////////////////////////

    if (!minGridSize || !blockSize || !func) {
        return musaErrorInvalidValue;
    }

    //////////////////////////////////////////////
    // Obtain device and function properties
    //////////////////////////////////////////////

    status = ::musaGetDevice(&device);
    if (status != musaSuccess) {
        return status;
    }

    status = musaDeviceGetAttribute(
        &maxThreadsPerMultiProcessor,
        musaDevAttrMaxThreadsPerMultiProcessor,
        device);
    if (status != musaSuccess) {
        return status;
    }

    status = musaDeviceGetAttribute(
        &warpSize,
        musaDevAttrWarpSize,
        device);
    if (status != musaSuccess) {
        return status;
    }

    status = musaDeviceGetAttribute(
        &devMaxThreadsPerBlock,
        musaDevAttrMaxThreadsPerBlock,
        device);
    if (status != musaSuccess) {
        return status;
    }

    status = musaDeviceGetAttribute(
        &multiProcessorCount,
        musaDevAttrMultiProcessorCount,
        device);
    if (status != musaSuccess) {
        return status;
    }

    status = musaFuncGetAttributes(&attr, func);
    if (status != musaSuccess) {
        return status;
    }
    
    funcMaxThreadsPerBlock = attr.maxThreadsPerBlock;

    /////////////////////////////////////////////////////////////////////////////////
    // Try each block size, and pick the block size with maximum occupancy
    /////////////////////////////////////////////////////////////////////////////////

    occupancyLimit = maxThreadsPerMultiProcessor;
    granularity    = warpSize;

    if (blockSizeLimit == 0) {
        blockSizeLimit = devMaxThreadsPerBlock;
    }

    if (devMaxThreadsPerBlock < blockSizeLimit) {
        blockSizeLimit = devMaxThreadsPerBlock;
    }

    if (funcMaxThreadsPerBlock < blockSizeLimit) {
        blockSizeLimit = funcMaxThreadsPerBlock;
    }

    blockSizeLimitAligned = ((blockSizeLimit + (granularity - 1)) / granularity) * granularity;

    for (blockSizeToTryAligned = blockSizeLimitAligned; blockSizeToTryAligned > 0; blockSizeToTryAligned -= granularity) {
        // This is needed for the first iteration, because
        // blockSizeLimitAligned could be greater than blockSizeLimit
        //
        if (blockSizeLimit < blockSizeToTryAligned) {
            blockSizeToTry = blockSizeLimit;
        } else {
            blockSizeToTry = blockSizeToTryAligned;
        }
        
        dynamicSMemSize = blockSizeToDynamicSMemSize(blockSizeToTry);

        status = musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            &occupancyInBlocks,
            func,
            blockSizeToTry,
            dynamicSMemSize,
            flags);

        if (status != musaSuccess) {
            return status;
        }

        occupancyInThreads = blockSizeToTry * occupancyInBlocks;

        if (occupancyInThreads > maxOccupancy) {
            maxBlockSize = blockSizeToTry;
            numBlocks    = occupancyInBlocks;
            maxOccupancy = occupancyInThreads;
        }

        // Early out if we have reached the maximum
        //
        if (occupancyLimit == maxOccupancy) {
            break;
        }
    }

    ///////////////////////////
    // Return best available
    ///////////////////////////

    // Suggested min grid size to achieve a full machine launch
    //
    *minGridSize = numBlocks * multiProcessorCount;
    *blockSize = maxBlockSize;

    return status;
}

/**
 * \brief Returns grid and block size that achieves maximum potential occupancy for a device function
 *
 * Returns in \p *minGridSize and \p *blocksize a suggested grid /
 * block size pair that achieves the best potential occupancy
 * (i.e. the maximum number of active warps with the smallest number
 * of blocks).
 *
 * \param minGridSize - Returned minimum grid size needed to achieve the best potential occupancy
 * \param blockSize   - Returned block size
 * \param func        - Device function symbol
 * \param blockSizeToDynamicSMemSize - A unary function / functor that takes block size, and returns the size, in bytes, of dynamic shared memory needed for a block
 * \param blockSizeLimit  - The maximum block size \p func is designed to work with. 0 means no limit.
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDevice,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue,
 * ::musaErrorUnknown,
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessor
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSize
 * \sa ::musaOccupancyMaxPotentialBlockSizeWithFlags
 * \sa ::musaOccupancyAvailableDynamicSMemPerBlock
 */

template<typename UnaryFunction, class T>
static __inline__ __host__ MUSART_DEVICE musaError_t musaOccupancyMaxPotentialBlockSizeVariableSMem(
    int           *minGridSize,
    int           *blockSize,
    T              func,
    UnaryFunction  blockSizeToDynamicSMemSize,
    int            blockSizeLimit = 0)
{
    return musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(minGridSize, blockSize, func, blockSizeToDynamicSMemSize, blockSizeLimit, musaOccupancyDefault);
}

/**
 * \brief Returns grid and block size that achieves maximum potential occupancy for a device function
 *
 * Returns in \p *minGridSize and \p *blocksize a suggested grid /
 * block size pair that achieves the best potential occupancy
 * (i.e. the maximum number of active warps with the smallest number
 * of blocks).
 *
 * Use \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem if the
 * amount of per-block dynamic shared memory changes with different
 * block sizes.
 *
 * \param minGridSize - Returned minimum grid size needed to achieve the best potential occupancy
 * \param blockSize   - Returned block size
 * \param func        - Device function symbol
 * \param dynamicSMemSize - Per-block dynamic shared memory usage intended, in bytes
 * \param blockSizeLimit  - The maximum block size \p func is designed to work with. 0 means no limit.
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDevice,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue,
 * ::musaErrorUnknown,
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaOccupancyMaxPotentialBlockSizeWithFlags
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessor
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
 * \sa ::musaOccupancyAvailableDynamicSMemPerBlock
 */
template<class T>
static __inline__ __host__ MUSART_DEVICE musaError_t musaOccupancyMaxPotentialBlockSize(
    int    *minGridSize,
    int    *blockSize,
    T       func,
    size_t  dynamicSMemSize = 0,
    int     blockSizeLimit = 0)
{
  return musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(minGridSize, blockSize, func, __musaOccupancyB2DHelper(dynamicSMemSize), blockSizeLimit, musaOccupancyDefault);
}

/**
 * \brief Returns dynamic shared memory available per block when launching \p numBlocks blocks on SM.
 *
 * Returns in \p *dynamicSmemSize the maximum size of dynamic shared memory to allow \p numBlocks blocks per SM. 
 *
 * \param dynamicSmemSize - Returned maximum dynamic shared memory 
 * \param func            - Kernel function for which occupancy is calculated
 * \param numBlocks       - Number of blocks to fit on SM 
 * \param blockSize       - Size of the block
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDevice,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue,
 * ::musaErrorUnknown,
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaOccupancyMaxPotentialBlockSize
 * \sa ::musaOccupancyMaxPotentialBlockSizeWithFlags
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessor
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
 */
template<class T>
static __inline__ __host__ musaError_t musaOccupancyAvailableDynamicSMemPerBlock(
    size_t *dynamicSmemSize,
    T      func,
    int    numBlocks,
    int    blockSize)
{
    return ::musaOccupancyAvailableDynamicSMemPerBlock(dynamicSmemSize, (const void*)func, numBlocks, blockSize);
}

/**
 * \brief Returns grid and block size that achived maximum potential occupancy for a device function with the specified flags
 *
 * Returns in \p *minGridSize and \p *blocksize a suggested grid /
 * block size pair that achieves the best potential occupancy
 * (i.e. the maximum number of active warps with the smallest number
 * of blocks).
 *
 * The \p flags parameter controls how special cases are handle. Valid flags include:
 *
 * - ::musaOccupancyDefault: keeps the default behavior as
 *   ::musaOccupancyMaxPotentialBlockSize
 *
 * - ::musaOccupancyDisableCachingOverride: This flag suppresses the default behavior
 *   on platform where global caching affects occupancy. On such platforms, if caching
 *   is enabled, but per-block SM resource usage would result in zero occupancy, the
 *   occupancy calculator will calculate the occupancy as if caching is disabled.
 *   Setting this flag makes the occupancy calculator to return 0 in such cases.
 *   More information can be found about this feature in the "Unified L1/Texture Cache"
 *   section of the Maxwell tuning guide.
 *
 * Use \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem if the
 * amount of per-block dynamic shared memory changes with different
 * block sizes.
 *
 * \param minGridSize - Returned minimum grid size needed to achieve the best potential occupancy
 * \param blockSize   - Returned block size
 * \param func        - Device function symbol
 * \param dynamicSMemSize - Per-block dynamic shared memory usage intended, in bytes
 * \param blockSizeLimit  - The maximum block size \p func is designed to work with. 0 means no limit.
 * \param flags       - Requested behavior for the occupancy calculator
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDevice,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue,
 * ::musaErrorUnknown,
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa ::musaOccupancyMaxPotentialBlockSize
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessor
 * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem
 * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
 * \sa ::musaOccupancyAvailableDynamicSMemPerBlock
 */
template<class T>
static __inline__ __host__ MUSART_DEVICE musaError_t musaOccupancyMaxPotentialBlockSizeWithFlags(
    int    *minGridSize,
    int    *blockSize,
    T      func,
    size_t dynamicSMemSize = 0,
    int    blockSizeLimit = 0,
    unsigned int flags = 0)
{
    return musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(minGridSize, blockSize, func, __musaOccupancyB2DHelper(dynamicSMemSize), blockSizeLimit, flags);
}

#if defined __MUSACC__

/**
 * \brief \hl Find out attributes for a given function
 *
 * This function obtains the attributes of a function specified via \p entry.
 * The parameter \p entry must be a pointer to a function that executes
 * on the device. The parameter specified by \p entry must be declared as a \p __global__
 * function. The fetched attributes are placed in \p attr. If the specified
 * function does not exist, then ::musaErrorInvalidDeviceFunction is returned.
 *
 * Note that some function attributes such as
 * \ref ::musaFuncAttributes::maxThreadsPerBlock "maxThreadsPerBlock"
 * may vary based on the device that is currently being used.
 *
 * \param attr  - Return pointer to function's attributes
 * \param entry - Function to get attributes of
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDeviceFunction
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \ref ::musaLaunchKernel(const T *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, musaStream_t stream) "musaLaunchKernel (C++ API)",
 * \ref ::musaFuncSetCacheConfig(T*, enum musaFuncCache) "musaFuncSetCacheConfig (C++ API)",
 * \ref ::musaFuncGetAttributes(struct musaFuncAttributes*, const void*) "musaFuncGetAttributes (C API)",
 * ::musaSetDoubleForDevice,
 * ::musaSetDoubleForHost
 */
template<class T>
static __inline__ __host__ musaError_t musaFuncGetAttributes(
  struct musaFuncAttributes *attr,
  T                         *entry
)
{
  return ::musaFuncGetAttributes(attr, (const void*)entry);
}

/**
 * \brief \hl Set attributes for a given function
 *
 * This function sets the attributes of a function specified via \p entry.
 * The parameter \p entry must be a pointer to a function that executes
 * on the device. The parameter specified by \p entry must be declared as a \p __global__
 * function. The enumeration defined by \p attr is set to the value defined by \p value.
 * If the specified function does not exist, then ::musaErrorInvalidDeviceFunction is returned.
 * If the specified attribute cannot be written, or if the value is incorrect, 
 * then ::musaErrorInvalidValue is returned.
 *
 * Valid values for \p attr are:
 * - ::musaFuncAttributeMaxDynamicSharedMemorySize - The requested maximum size in bytes of dynamically-allocated shared memory. The sum of this value and the function attribute ::sharedSizeBytes
 *   cannot exceed the device attribute ::musaDevAttrMaxSharedMemoryPerBlockOptin. The maximal size of requestable dynamic shared memory may differ by GPU architecture.
 * - ::musaFuncAttributePreferredSharedMemoryCarveout - On devices where the L1 cache and shared memory use the same hardware resources, 
 *   this sets the shared memory carveout preference, in percent of the total shared memory. See ::musaDevAttrMaxSharedMemoryPerMultiprocessor.
 *   This is only a hint, and the driver can choose a different ratio if required to execute the function.
 *
 * \param entry - Function to get attributes of
 * \param attr  - Attribute to set
 * \param value - Value to set
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidDeviceFunction,
 * ::musaErrorInvalidValue
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \ref ::musaLaunchKernel(const T *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, musaStream_t stream) "musaLaunchKernel (C++ API)",
 * \ref ::musaFuncSetCacheConfig(T*, enum musaFuncCache) "musaFuncSetCacheConfig (C++ API)",
 * \ref ::musaFuncGetAttributes(struct musaFuncAttributes*, const void*) "musaFuncGetAttributes (C API)",
 * ::musaSetDoubleForDevice,
 * ::musaSetDoubleForHost
 */
template<class T>
static __inline__ __host__ musaError_t musaFuncSetAttribute(
  T                         *entry,
  enum musaFuncAttribute    attr,
  int                       value
)
{
  return ::musaFuncSetAttribute((const void*)entry, attr, value);
}

/**
 * \brief \hl Binds an array to a surface
 *
 * Binds the MUSA array \p array to the surface reference \p surf.
 * \p desc describes how the memory is interpreted when dealing with
 * the surface. Any MUSA array previously bound to \p surf is unbound.
 *
 * \param surf  - Surface to bind
 * \param array - Memory array on device
 * \param desc  - Channel format
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidSurface
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaBindSurfaceToArray(const struct surfaceReference*, musaArray_const_t, const struct musaChannelFormatDesc*) "musaBindSurfaceToArray (C API)",
 * \ref ::musaBindSurfaceToArray(const struct surface<T, dim>&, musaArray_const_t) "musaBindSurfaceToArray (C++ API, inherited channel descriptor)"
 */
template<class T, int dim>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindSurfaceToArray(
  const struct surface<T, dim>       &surf,
  musaArray_const_t                   array,
  const struct musaChannelFormatDesc &desc
)
{
  return ::musaBindSurfaceToArray(&surf, array, &desc);
}

/**
 * \brief \hl Binds an array to a surface
 *
 * Binds the MUSA array \p array to the surface reference \p surf.
 * The channel descriptor is inherited from the MUSA array. Any MUSA array
 * previously bound to \p surf is unbound.
 *
 * \param surf  - Surface to bind
 * \param array - Memory array on device
 *
 * \return
 * ::musaSuccess,
 * ::musaErrorInvalidValue,
 * ::musaErrorInvalidSurface
 * \notefnerr
 * \note_init_rt
 * \note_callback
 *
 * \sa \ref ::musaBindSurfaceToArray(const struct surfaceReference*, musaArray_const_t, const struct musaChannelFormatDesc*) "musaBindSurfaceToArray (C API)",
 * \ref ::musaBindSurfaceToArray(const struct surface<T, dim>&, musaArray_const_t, const struct musaChannelFormatDesc&) "musaBindSurfaceToArray (C++ API)"
 */
template<class T, int dim>
static __MUSA_DEPRECATED __inline__ __host__ musaError_t musaBindSurfaceToArray(
  const struct surface<T, dim> &surf,
  musaArray_const_t             array
)
{
  struct musaChannelFormatDesc desc;
  musaError_t                  err = ::musaGetChannelDesc(&desc, array);

  return err == musaSuccess ? musaBindSurfaceToArray(surf, array, desc) : err;
}

#endif /* __MUSACC__ */

/** @} */ /* END MUSART_HIGHLEVEL */

#endif /* __cplusplus && !__MUSACC_RTC__ */

#if !defined(__MUSACC_RTC__)
#if defined(__GNUC__)
#if defined(__clang__) || (!defined(__PGIC__) && (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 6)))
#pragma GCC diagnostic pop
#endif
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
#endif

#undef __MUSA_DEPRECATED

#if defined(__UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_MUSA_RUNTIME_H__)
#undef __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#undef __UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_MUSA_RUNTIME_H__
#endif

#endif /* !__MUSA_RUNTIME_H__ */
