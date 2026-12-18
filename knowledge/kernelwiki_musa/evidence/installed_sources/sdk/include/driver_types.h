

#if !defined(__DRIVER_TYPES_H__)
#define __DRIVER_TYPES_H__

#if !defined(__MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#define __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_DRIVER_TYPES_H__
#endif

#ifndef __DOXYGEN_ONLY__
#include "crt/host_defines.h"
#endif
#include "vector_types.h"

/**
 * \defgroup MUSART_TYPES Data types used by MUSA Runtime
 * \ingroup MUSART
 *
 * @{
 */

/*******************************************************************************
*                                                                              *
*  TYPE DEFINITIONS USED BY RUNTIME API                                        *
*                                                                              *
*******************************************************************************/

#if !defined(__MUSA_INTERNAL_COMPILATION__)

#if !defined(__MUSACC_RTC__)
#include <limits.h>
#include <stddef.h>
#endif /* !defined(__MUSACC_RTC__) */

#define musaHostAllocDefault                 0x00  /**< Default page-locked allocation flag */
#define musaHostAllocPortable                0x01  /**< Pinned memory accessible by all MUSA contexts */
#define musaHostAllocMapped                  0x02  /**< Map allocation into device space */
#define musaHostAllocWriteCombined           0x04  /**< Write-combined memory */

#define musaHostRegisterDefault              0x00  /**< Default host memory registration flag */
#define musaHostRegisterPortable             0x01  /**< Pinned memory accessible by all MUSA contexts */
#define musaHostRegisterMapped               0x02  /**< Map registered memory into device space */
#define musaHostRegisterIoMemory             0x04  /**< Memory-mapped I/O space */
#define musaHostRegisterReadOnly             0x08  /**< Memory-mapped read-only */

#define musaPeerAccessDefault                0x00  /**< Default peer addressing enable flag */
#define musaPeerAccessUnidirInterleaved      0x01  /**< Interleaved peer addressing enable flag for the unidirectional algorithm (e.g. mtlink/pcie ratio 9:55) */
#define musaPeerAccessBidirInterleaved       0x02  /**< Interleaved peer addressing enable flag for the bidirectional algorithm (e.g. mtlink/pcie ratio 1:3) */
#define musaPeerAccessHeteroInterleaved      0x03  /**< Interleaved peer addressing enable flag for the heterogeneous algorithm (e.g. mtlink/pcie ratio 1:3) */
#define musaPeerAccessHeteroBidirInterleaved 0x04  /**< Interleaved peer addressing enable flag for the heterogeneous bidirectional algorithm (e.g. mtlink/pcie ratio 2:3) */
#define musaPeerAccessHalfBidirInterleaved   0x05  /**< Interleaved peer addressing enable flag for the half bidirectional algorithm (e.g. mtlink/pcie ratio 3:5) */
#define musaPeerAccessPcieOnly               0x06  /**< Pcie peer addressing enable flag */
#define musaPeerAccessPolicyMax              0x06  /**< Peer addressing enable policy max flag */

#define musaStreamDefault                    0x00  /**< Default stream flag */
#define musaStreamNonBlocking                0x01  /**< Stream does not synchronize with stream 0 (the NULL stream) */

 /**
 * Legacy stream handle
 *
 * Stream handle that can be passed as a musaStream_t to use an implicit stream
 * with legacy synchronization behavior.
 *
 * See details of the \link_sync_behavior
 */
#define musaStreamLegacy                    ((musaStream_t)0x1)

/**
 * Per-thread stream handle
 *
 * Stream handle that can be passed as a musaStream_t to use an implicit stream
 * with per-thread synchronization behavior.
 *
 * See details of the \link_sync_behavior
 */
#define musaStreamPerThread                 ((musaStream_t)0x2)

#define musaEventDefault                    0x00  /**< Default event flag */
#define musaEventBlockingSync               0x01  /**< Event uses blocking synchronization */
#define musaEventDisableTiming              0x02  /**< Event will not record timing data */
#define musaEventInterprocess               0x04  /**< Event is suitable for interprocess use. musaEventDisableTiming must be set */

#define musaEventRecordDefault              0x00  /**< Default event record flag */
#define musaEventRecordExternal             0x01  /**< Event is captured in the graph as an external event node when performing stream capture */

#define musaEventWaitDefault                0x00  /**< Default event wait flag */
#define musaEventWaitExternal               0x01  /**< Event is captured in the graph as an external event node when performing stream capture */

#define musaDeviceScheduleAuto              0x00  /**< Device flag - Automatic scheduling */
#define musaDeviceScheduleSpin              0x01  /**< Device flag - Spin default scheduling */
#define musaDeviceScheduleYield             0x02  /**< Device flag - Yield default scheduling */
#define musaDeviceScheduleBlockingSync      0x04  /**< Device flag - Use blocking synchronization */
#define musaDeviceBlockingSync              0x04  /**< Device flag - Use blocking synchronization 
                                                    *  \deprecated This flag was deprecated as of MUSA 4.0 and
                                                    *  replaced with ::musaDeviceScheduleBlockingSync. */
#define musaDeviceScheduleMask              0x07  /**< Device schedule flags mask */
#define musaDeviceMapHost                   0x08  /**< Device flag - Support mapped pinned allocations */
#define musaDeviceLmemResizeToMax           0x10  /**< Device flag - Keep local memory allocation after launch */
#define musaDeviceMask                      0x1f  /**< Device flags mask */

#define musaArrayDefault                    0x00  /**< Default MUSA array allocation flag */
#define musaArrayLayered                    0x01  /**< Must be set in musaMalloc3DArray to create a layered MUSA array */
#define musaArraySurfaceLoadStore           0x02  /**< Must be set in musaMallocArray or musaMalloc3DArray in order to bind surfaces to the MUSA array */
#define musaArrayCubemap                    0x04  /**< Must be set in musaMalloc3DArray to create a cubemap MUSA array */
#define musaArrayTextureGather              0x08  /**< Must be set in musaMallocArray or musaMalloc3DArray in order to perform texture gather operations on the MUSA array */
#define musaArrayColorAttachment            0x20  /**< Must be set in musaExternalMemoryGetMappedMipmappedArray if the mipmapped array is used as a color target in a graphics API */
#define musaArraySparse                     0x40  /**< Must be set in musaMallocArray, musaMalloc3DArray or musaMallocMipmappedArray in order to create a sparse MUSA array or MUSA mipmapped array */

#define musaIpcMemLazyEnablePeerAccess                0x01  /**< Automatically enable peer access between remote devices as needed */
#define musaIpcMemLazyUnidirInterleavePeerAccess      0x02  /**< Automatically enable peer access through MTlink-PCIe unidirectional interleaved path between devices using an adaptive ratio (e.g. mtlink/pcie ratio 9:55) */
#define musaIpcMemLazyBidirInterleavePeerAccess       0x03  /**< Automatically enable peer access through MTlink-PCIe bidirectional interleaved path between devices using an adaptive ratio (e.g. mtlink/pcie ratio 1:3) */
#define musaIpcMemLazyHeteroInterleavePeerAccess      0x04  /**< Automatically enable peer access through MTlink-PCIe heterogeneous interleaved path between devices using an adaptive ratio (e.g. mtlink/pcie ratio 1:3) */
#define musaIpcMemLazyHeteroBidirInterleavePeerAccess 0x05  /**< Automatically enable peer access through MTlink-PCIe heterogeneous directional interleaved path between devices using an adaptive ratio (e.g. mtlink/pcie ratio 2:3) */
#define musaIpcMemLazyHalfInterleavePeerAccess        0x06  /**< Automatically enable peer access through MTlink-PCIe half bidirectional interleaved path between devices using an adaptive ratio (e.g. mtlink/pcie ratio 3:5) */
#define musaIpcMemLazyPciePeerAccess                  0x07  /**< Automatically enable peer PCIe access between remote devices as needed */
#define musaIpcMemLazyPolicyMax                       0x07  /**< IPC memory policy max flag */

#define musaMemAttachGlobal                 0x01  /**< Memory can be accessed by any stream on any device*/
#define musaMemAttachHost                   0x02  /**< Memory cannot be accessed by any stream on any device */
#define musaMemAttachSingle                 0x04  /**< Memory can only be accessed by a single stream on the associated device */

#define musaOccupancyDefault                0x00  /**< Default behavior */
#define musaOccupancyDisableCachingOverride 0x01  /**< Assume global caching is enabled and cannot be automatically turned off */

#define musaCpuDeviceId                     ((int)-1) /**< Device id that represents the CPU */
#define musaInvalidDeviceId                 ((int)-2) /**< Device id that represents an invalid device */

/**
 * If set, each kernel launched as part of ::musaLaunchCooperativeKernelMultiDevice only
 * waits for prior work in the stream corresponding to that GPU to complete before the
 * kernel begins execution.
 */
#define musaCooperativeLaunchMultiDeviceNoPreSync  0x01

/**
 * If set, any subsequent work pushed in a stream that participated in a call to
 * ::musaLaunchCooperativeKernelMultiDevice will only wait for the kernel launched on
 * the GPU corresponding to that stream to complete before it begins execution.
 */
#define musaCooperativeLaunchMultiDeviceNoPostSync 0x02

#endif /* !__MUSA_INTERNAL_COMPILATION__ */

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

/*******************************************************************************
*                                                                              *
*                                                                              *
*                                                                              *
*******************************************************************************/

/**
 * MUSA error types
 */
enum __device_builtin__ musaError
{
    /**
     * The API call returned with no errors. In the case of query calls, this
     * also means that the operation being queried is complete (see
     * ::musaEventQuery() and ::musaStreamQuery()).
     */
    musaSuccess                           =      0,
  
    /**
     * This indicates that one or more of the parameters passed to the API call
     * is not within an acceptable range of values.
     */
    musaErrorInvalidValue                 =     1,
  
    /**
     * The API call failed because it was unable to allocate enough memory to
     * perform the requested operation.
     */
    musaErrorMemoryAllocation             =      2,
  
    /**
     * The API call failed because the MUSA driver and runtime could not be
     * initialized.
     */
    musaErrorInitializationError          =      3,
  
    /**
     * This indicates that a MUSA Runtime API call cannot be executed because
     * it is being called during process shut down, at a point in time after
     * MUSA driver has been unloaded.
     */
    musaErrorMusartUnloading              =     4,

    /**
     * This indicates profiler is not initialized for this run. This can
     * happen when the application is running with external profiling tools
     * like visual profiler.
     */
    musaErrorProfilerDisabled             =     5,

    /**
     * \deprecated
     * This error return is deprecated as of MUSA 5.0. It is no longer an error
     * to attempt to enable/disable the profiling via ::musaProfilerStart or
     * ::musaProfilerStop without initialization.
     */
    musaErrorProfilerNotInitialized       =     6,

    /**
     * \deprecated
     * This error return is deprecated as of MUSA 5.0. It is no longer an error
     * to call musaProfilerStart() when profiling is already enabled.
     */
    musaErrorProfilerAlreadyStarted       =     7,

    /**
     * \deprecated
     * This error return is deprecated as of MUSA 5.0. It is no longer an error
     * to call musaProfilerStop() when profiling is already disabled.
     */
     musaErrorProfilerAlreadyStopped       =    8,
  
    /**
     * This indicates that a kernel launch is requesting resources that can
     * never be satisfied by the current device. Requesting more shared memory
     * per block than the device supports will trigger this error, as will
     * requesting too many threads or blocks. See ::musaDeviceProp for more
     * device limitations.
     */
    musaErrorInvalidConfiguration         =      9,
  
    /**
     * This indicates that one or more of the pitch-related parameters passed
     * to the API call is not within the acceptable range for pitch.
     */
    musaErrorInvalidPitchValue            =     12,
  
    /**
     * This indicates that the symbol name/identifier passed to the API call
     * is not a valid name or identifier.
     */
    musaErrorInvalidSymbol                =     13,
  
    /**
     * This indicates that at least one host pointer passed to the API call is
     * not a valid host pointer.
     * \deprecated
     * This error return is deprecated as of MUSA 10.1.
     */
    musaErrorInvalidHostPointer           =     16,
  
    /**
     * This indicates that at least one device pointer passed to the API call is
     * not a valid device pointer.
     * \deprecated
     * This error return is deprecated as of MUSA 10.1.
     */
    musaErrorInvalidDevicePointer         =     17,
  
    /**
     * This indicates that the texture passed to the API call is not a valid
     * texture.
     */
    musaErrorInvalidTexture               =     18,
  
    /**
     * This indicates that the texture binding is not valid. This occurs if you
     * call ::musaGetTextureAlignmentOffset() with an unbound texture.
     */
    musaErrorInvalidTextureBinding        =     19,
  
    /**
     * This indicates that the channel descriptor passed to the API call is not
     * valid. This occurs if the format is not one of the formats specified by
     * ::musaChannelFormatKind, or if one of the dimensions is invalid.
     */
    musaErrorInvalidChannelDescriptor     =     20,
  
    /**
     * This indicates that the direction of the memcpy passed to the API call is
     * not one of the types specified by ::musaMemcpyKind.
     */
    musaErrorInvalidMemcpyDirection       =     21,
  
    /**
     * This indicated that the user has taken the address of a constant variable,
     * which was forbidden up until the MUSA 3.1 release.
     * \deprecated
     * This error return is deprecated as of MUSA 3.1. Variables in constant
     * memory may now have their address taken by the runtime via
     * ::musaGetSymbolAddress().
     */
    musaErrorAddressOfConstant            =     22,
  
    /**
     * This indicated that a texture fetch was not able to be performed.
     * This was previously used for device emulation of texture operations.
     * \deprecated
     * This error return is deprecated as of MUSA 3.1. Device emulation mode was
     * removed with the MUSA 3.1 release.
     */
    musaErrorTextureFetchFailed           =     23,
  
    /**
     * This indicated that a texture was not bound for access.
     * This was previously used for device emulation of texture operations.
     * \deprecated
     * This error return is deprecated as of MUSA 3.1. Device emulation mode was
     * removed with the MUSA 3.1 release.
     */
    musaErrorTextureNotBound              =     24,
  
    /**
     * This indicated that a synchronization operation had failed.
     * This was previously used for some device emulation functions.
     * \deprecated
     * This error return is deprecated as of MUSA 3.1. Device emulation mode was
     * removed with the MUSA 3.1 release.
     */
    musaErrorSynchronizationError         =     25,
  
    /**
     * This indicates that a non-float texture was being accessed with linear
     * filtering. This is not supported by MUSA.
     */
    musaErrorInvalidFilterSetting         =     26,
  
    /**
     * This indicates that an attempt was made to read a non-float texture as a
     * normalized float. This is not supported by MUSA.
     */
    musaErrorInvalidNormSetting           =     27,
  
    /**
     * Mixing of device and device emulation code was not allowed.
     * \deprecated
     * This error return is deprecated as of MUSA 3.1. Device emulation mode was
     * removed with the MUSA 3.1 release.
     */
    musaErrorMixedDeviceExecution         =     28,

    /**
     * This indicates that the API call is not yet implemented. Production
     * releases of MUSA will never return this error.
     * \deprecated
     * This error return is deprecated as of MUSA 4.1.
     */
    musaErrorNotYetImplemented            =     31,
  
    /**
     * This indicated that an emulated device pointer exceeded the 32-bit address
     * range.
     * \deprecated
     * This error return is deprecated as of MUSA 3.1. Device emulation mode was
     * removed with the MUSA 3.1 release.
     */
    musaErrorMemoryValueTooLarge          =     32,
  
    /**
     * This indicates that the MUSA driver that the application has loaded is a
     * stub library. Applications that run with the stub rather than a real
     * driver loaded will result in MUSA API returning this error.
     */
    musaErrorStubLibrary                  =     34,

    /**
     * This indicates that the installed MOORE THREADS MUSA driver is older than the
     * MUSA runtime library. This is not a supported configuration. Users should
     * install an updated MOORE THREADS display driver to allow the application to run.
     */
    musaErrorInsufficientDriver           =     35,

    /**
     * This indicates that the API call requires a newer MUSA driver than the one
     * currently installed. Users should install an updated MOORE THREADS MUSA driver
     * to allow the API call to succeed.
     */
    musaErrorCallRequiresNewerDriver      =     36,
  
    /**
     * This indicates that the surface passed to the API call is not a valid
     * surface.
     */
    musaErrorInvalidSurface               =     37,
  
    /**
     * This indicates that multiple global or constant variables (across separate
     * MUSA source files in the application) share the same string name.
     */
    musaErrorDuplicateVariableName        =     43,
  
    /**
     * This indicates that multiple textures (across separate MUSA source
     * files in the application) share the same string name.
     */
    musaErrorDuplicateTextureName         =     44,
  
    /**
     * This indicates that multiple surfaces (across separate MUSA source
     * files in the application) share the same string name.
     */
    musaErrorDuplicateSurfaceName         =     45,
  
    /**
     * This indicates that all MUSA devices are busy or unavailable at the current
     * time. Devices are often busy/unavailable due to use of
     * ::musaComputeModeExclusive, ::musaComputeModeProhibited or when long
     * running MUSA kernels have filled up the GPU and are blocking new work
     * from starting. They can also be unavailable due to memory constraints
     * on a device that already has active MUSA work being performed.
     */
    musaErrorDevicesUnavailable           =     46,
  
    /**
     * This indicates that the current context is not compatible with this
     * the MUSA Runtime. This can only occur if you are using MUSA
     * Runtime/Driver interoperability and have created an existing Driver
     * context using the driver API. The Driver context may be incompatible
     * either because the Driver context was created using an older version 
     * of the API, because the Runtime API call expects a primary driver 
     * context and the Driver context is not primary, or because the Driver 
     * context has been destroyed. Please see \ref MUSART_DRIVER "Interactions 
     * with the MUSA Driver API" for more information.
     */
    musaErrorIncompatibleDriverContext    =     49,
    
    /**
     * The device function being invoked (usually via ::musaLaunchKernel()) was not
     * previously configured via the ::musaConfigureCall() function.
     */
    musaErrorMissingConfiguration         =      52,
  
    /**
     * This indicated that a previous kernel launch failed. This was previously
     * used for device emulation of kernel launches.
     * \deprecated
     * This error return is deprecated as of MUSA 3.1. Device emulation mode was
     * removed with the MUSA 3.1 release.
     */
    musaErrorPriorLaunchFailure           =      53,

    /**
     * This error indicates that a device runtime grid launch did not occur 
     * because the depth of the child grid would exceed the maximum supported
     * number of nested grid launches. 
     */
    musaErrorLaunchMaxDepthExceeded       =     65,

    /**
     * This error indicates that a grid launch did not occur because the kernel 
     * uses file-scoped textures which are unsupported by the device runtime. 
     * Kernels launched via the device runtime only support textures created with 
     * the Texture Object API's.
     */
    musaErrorLaunchFileScopedTex          =     66,

    /**
     * This error indicates that a grid launch did not occur because the kernel 
     * uses file-scoped surfaces which are unsupported by the device runtime.
     * Kernels launched via the device runtime only support surfaces created with
     * the Surface Object API's.
     */
    musaErrorLaunchFileScopedSurf         =     67,

    /**
     * This error indicates that a call to ::musaDeviceSynchronize made from
     * the device runtime failed because the call was made at grid depth greater
     * than than either the default (2 levels of grids) or user specified device 
     * limit ::musaLimitDevRuntimeSyncDepth. To be able to synchronize on 
     * launched grids at a greater depth successfully, the maximum nested 
     * depth at which ::musaDeviceSynchronize will be called must be specified 
     * with the ::musaLimitDevRuntimeSyncDepth limit to the ::musaDeviceSetLimit
     * api before the host-side launch of a kernel using the device runtime. 
     * Keep in mind that additional levels of sync depth require the runtime 
     * to reserve large amounts of device memory that cannot be used for 
     * user allocations.
     */
    musaErrorSyncDepthExceeded            =     68,

    /**
     * This error indicates that a device runtime grid launch failed because
     * the launch would exceed the limit ::musaLimitDevRuntimePendingLaunchCount.
     * For this launch to proceed successfully, ::musaDeviceSetLimit must be
     * called to set the ::musaLimitDevRuntimePendingLaunchCount to be higher 
     * than the upper bound of outstanding launches that can be issued to the
     * device runtime. Keep in mind that raising the limit of pending device
     * runtime launches will require the runtime to reserve device memory that
     * cannot be used for user allocations.
     */
    musaErrorLaunchPendingCountExceeded   =     69,
  
    /**
     * The requested device function does not exist or is not compiled for the
     * proper device architecture.
     */
    musaErrorInvalidDeviceFunction        =      98,
  
    /**
     * This indicates that no MUSA-capable devices were detected by the installed
     * MUSA driver.
     */
    musaErrorNoDevice                     =     100,
  
    /**
     * This indicates that the device ordinal supplied by the user does not
     * correspond to a valid MUSA device or that the action requested is
     * invalid for the specified device.
     */
    musaErrorInvalidDevice                =     101,

    /**
     * This indicates that the device doesn't have a valid Grid License.
     */
    musaErrorDeviceNotLicensed            =     102,

   /**
    * By default, the MUSA runtime may perform a minimal set of self-tests,
    * as well as MUSA driver tests, to establish the validity of both.
    * Introduced in MUSA 11.2, this error return indicates that at least one
    * of these tests has failed and the validity of either the runtime
    * or the driver could not be established.
    */
   musaErrorSoftwareValidityNotEstablished  =     103,

    /**
     * This indicates an internal startup failure in the MUSA runtime.
     */
    musaErrorStartupFailure               =    127,
  
    /**
     * This indicates that the device kernel image is invalid.
     */
    musaErrorInvalidKernelImage           =     200,

    /**
     * This most frequently indicates that there is no context bound to the
     * current thread. This can also be returned if the context passed to an
     * API call is not a valid handle (such as a context that has had
     * ::muCtxDestroy() invoked on it). This can also be returned if a user
     * mixes different API versions (i.e. 3010 context with 3020 API calls).
     * See ::muCtxGetApiVersion() for more details.
     */
    musaErrorDeviceUninitialized          =     201,

    /**
     * This indicates that the buffer object could not be mapped.
     */
    musaErrorMapBufferObjectFailed        =     205,
  
    /**
     * This indicates that the buffer object could not be unmapped.
     */
    musaErrorUnmapBufferObjectFailed      =     206,

    /**
     * This indicates that the specified array is currently mapped and thus
     * cannot be destroyed.
     */
    musaErrorArrayIsMapped                =     207,

    /**
     * This indicates that the resource is already mapped.
     */
    musaErrorAlreadyMapped                =     208,
  
    /**
     * This indicates that there is no kernel image available that is suitable
     * for the device. This can occur when a user specifies code generation
     * options for a particular MUSA source file that do not include the
     * corresponding device configuration.
     */
    musaErrorNoKernelImageForDevice       =     209,

    /**
     * This indicates that a resource has already been acquired.
     */
    musaErrorAlreadyAcquired              =     210,

    /**
     * This indicates that a resource is not mapped.
     */
    musaErrorNotMapped                    =     211,

    /**
     * This indicates that a mapped resource is not available for access as an
     * array.
     */
    musaErrorNotMappedAsArray             =     212,

    /**
     * This indicates that a mapped resource is not available for access as a
     * pointer.
     */
    musaErrorNotMappedAsPointer           =     213,
  
    /**
     * This indicates that an uncorrectable ECC error was detected during
     * execution.
     */
    musaErrorECCUncorrectable             =     214,
  
    /**
     * This indicates that the ::musaLimit passed to the API call is not
     * supported by the active device.
     */
    musaErrorUnsupportedLimit             =     215,
    
    /**
     * This indicates that a call tried to access an exclusive-thread device that 
     * is already in use by a different thread.
     */
    musaErrorDeviceAlreadyInUse           =     216,

    /**
     * This error indicates that P2P access is not supported across the given
     * devices.
     */
    musaErrorPeerAccessUnsupported        =     217,

    /**
     * A PTX compilation failed. The runtime may fall back to compiling PTX if
     * an application does not contain a suitable binary for the current device.
     */
    musaErrorInvalidPtx                   =     218,

    /**
     * This indicates an error with the OpenGL or DirectX context.
     */
    musaErrorInvalidGraphicsContext       =     219,

    /**
     * This indicates that an uncorrectable NVLink error was detected during the
     * execution.
     */
    musaErrorMtlinkUncorrectable          =     220,

    /**
     * This indicates that the PTX JIT compiler library was not found. The JIT Compiler
     * library is used for PTX compilation. The runtime may fall back to compiling PTX
     * if an application does not contain a suitable binary for the current device.
     */
    musaErrorJitCompilerNotFound          =     221,

    /**
     * This indicates that the provided PTX was compiled with an unsupported toolchain.
     * The most common reason for this, is the PTX was generated by a compiler newer
     * than what is supported by the MUSA driver and PTX JIT compiler.
     */
    musaErrorUnsupportedPtxVersion        =     222,

    /**
     * This indicates that the JIT compilation was disabled. The JIT compilation compiles
     * PTX. The runtime may fall back to compiling PTX if an application does not contain
     * a suitable binary for the current device.
     */
    musaErrorJitCompilationDisabled       =     223,

    /**
     * This indicates that the provided execution affinity is not supported by the device.
     */
    musaErrorUnsupportedExecAffinity      =     224,

    /**
     * This indicates that the device kernel source is invalid.
     */
    musaErrorInvalidSource                =     300,

    /**
     * This indicates that the file specified was not found.
     */
    musaErrorFileNotFound                 =     301,
  
    /**
     * This indicates that a link to a shared object failed to resolve.
     */
    musaErrorSharedObjectSymbolNotFound   =     302,
  
    /**
     * This indicates that initialization of a shared object failed.
     */
    musaErrorSharedObjectInitFailed       =     303,

    /**
     * This error indicates that an OS call failed.
     */
    musaErrorOperatingSystem              =     304,
  
    /**
     * This indicates that a resource handle passed to the API call was not
     * valid. Resource handles are opaque types like ::musaStream_t and
     * ::musaEvent_t.
     */
    musaErrorInvalidResourceHandle        =     400,

    /**
     * This indicates that a resource required by the API call is not in a
     * valid state to perform the requested operation.
     */
    musaErrorIllegalState                 =     401,

    /**
     * This indicates that a named symbol was not found. Examples of symbols
     * are global/constant variable names, driver function names, texture names,
     * and surface names.
     */
    musaErrorSymbolNotFound               =     500,
  
    /**
     * This indicates that asynchronous operations issued previously have not
     * completed yet. This result is not actually an error, but must be indicated
     * differently than ::musaSuccess (which indicates completion). Calls that
     * may return this value include ::musaEventQuery() and ::musaStreamQuery().
     */
    musaErrorNotReady                     =     600,

    /**
     * The device encountered a load or store instruction on an invalid memory address.
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorIllegalAddress               =     700,
  
    /**
     * This indicates that a launch did not occur because it did not have
     * appropriate resources. Although this error is similar to
     * ::musaErrorInvalidConfiguration, this error usually indicates that the
     * user has attempted to pass too many arguments to the device kernel, or the
     * kernel launch specifies too many threads for the kernel's register count.
     */
    musaErrorLaunchOutOfResources         =      701,
  
    /**
     * This indicates that the device kernel took too long to execute. This can
     * only occur if timeouts are enabled - see the device property
     * \ref ::musaDeviceProp::kernelExecTimeoutEnabled "kernelExecTimeoutEnabled"
     * for more information.
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorLaunchTimeout                =      702,

    /**
     * This error indicates a kernel launch that uses an incompatible texturing
     * mode.
     */
    musaErrorLaunchIncompatibleTexturing  =     703,
      
    /**
     * This error indicates that a call to ::musaDeviceEnablePeerAccess() is
     * trying to re-enable peer addressing on from a context which has already
     * had peer addressing enabled.
     */
    musaErrorPeerAccessAlreadyEnabled     =     704,
    
    /**
     * This error indicates that ::musaDeviceDisablePeerAccess() is trying to 
     * disable peer addressing which has not been enabled yet via 
     * ::musaDeviceEnablePeerAccess().
     */
    musaErrorPeerAccessNotEnabled         =     705,
  
    /**
     * This indicates that the user has called ::musaSetValidDevices(),
     * ::musaSetDeviceFlags(), ::musaD3D9SetDirect3DDevice(),
     * ::musaD3D10SetDirect3DDevice, ::musaD3D11SetDirect3DDevice(), or
     * ::musaVDPAUSetVDPAUDevice() after initializing the MUSA runtime by
     * calling non-device management operations (allocating memory and
     * launching kernels are examples of non-device management operations).
     * This error can also be returned if using runtime/driver
     * interoperability and there is an existing ::MUcontext active on the
     * host thread.
     */
    musaErrorSetOnActiveProcess           =     708,

    /**
     * This error indicates that the context current to the calling thread
     * has been destroyed using ::muCtxDestroy, or is a primary context which
     * has not yet been initialized.
     */
    musaErrorContextIsDestroyed           =     709,

    /**
     * An assert triggered in device code during kernel execution. The device
     * cannot be used again. All existing allocations are invalid. To continue
     * using MUSA, the process must be terminated and relaunched.
     */
    musaErrorAssert                        =    710,
  
    /**
     * This error indicates that the hardware resources required to enable
     * peer access have been exhausted for one or more of the devices 
     * passed to ::musaEnablePeerAccess().
     */
    musaErrorTooManyPeers                 =     711,
  
    /**
     * This error indicates that the memory range passed to ::musaHostRegister()
     * has already been registered.
     */
    musaErrorHostMemoryAlreadyRegistered  =     712,
        
    /**
     * This error indicates that the pointer passed to ::musaHostUnregister()
     * does not correspond to any currently registered memory region.
     */
    musaErrorHostMemoryNotRegistered      =     713,

    /**
     * Device encountered an error in the call stack during kernel execution,
     * possibly due to stack corruption or exceeding the stack size limit.
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorHardwareStackError           =     714,

    /**
     * The device encountered an illegal instruction during kernel execution
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorIllegalInstruction           =     715,

    /**
     * The device encountered a load or store instruction
     * on a memory address which is not aligned.
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorMisalignedAddress            =     716,

    /**
     * While executing a kernel, the device encountered an instruction
     * which can only operate on memory locations in certain address spaces
     * (global, shared, or local), but was supplied a memory address not
     * belonging to an allowed address space.
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorInvalidAddressSpace          =     717,

    /**
     * The device encountered an invalid program counter.
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorInvalidPc                    =     718,
  
    /**
     * An exception occurred on the device while executing a kernel. Common
     * causes include dereferencing an invalid device pointer and accessing
     * out of bounds shared memory. Less common cases can be system specific - more
     * information about these cases can be found in the system specific user guide.
     * This leaves the process in an inconsistent state and any further MUSA work
     * will return the same error. To continue using MUSA, the process must be terminated
     * and relaunched.
     */
    musaErrorLaunchFailure                =      719,

    /**
     * This error indicates that the number of blocks launched per grid for a kernel that was
     * launched via either ::musaLaunchCooperativeKernel or ::musaLaunchCooperativeKernelMultiDevice
     * exceeds the maximum number of blocks as allowed by ::musaOccupancyMaxActiveBlocksPerMultiprocessor
     * or ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags times the number of multiprocessors
     * as specified by the device attribute ::musaDevAttrMultiProcessorCount.
     */
    musaErrorCooperativeLaunchTooLarge    =     720,
    
    /**
     * This error indicates the attempted operation is not permitted.
     */
    musaErrorNotPermitted                 =     800,

    /**
     * This error indicates the attempted operation is not supported
     * on the current system or device.
     */
    musaErrorNotSupported                 =     801,

    /**
     * This error indicates that the system is not yet ready to start any MUSA
     * work.  To continue using MUSA, verify the system configuration is in a
     * valid state and all required driver daemons are actively running.
     * More information about this error can be found in the system specific
     * user guide.
     */
    musaErrorSystemNotReady               =     802,

    /**
     * This error indicates that there is a mismatch between the versions of
     * the display driver and the MUSA driver. Refer to the compatibility documentation
     * for supported versions.
     */
    musaErrorSystemDriverMismatch         =     803,

    /**
     * This error indicates that the system was upgraded to run with forward compatibility
     * but the visible hardware detected by MUSA does not support this configuration.
     * Refer to the compatibility documentation for the supported hardware matrix or ensure
     * that only supported hardware is visible during initialization via the MUSA_VISIBLE_DEVICES
     * environment variable.
     */
    musaErrorCompatNotSupportedOnDevice   =     804,

    /**
     * This error indicates that the MPS client failed to connect to the MPS control daemon or the MPS server.
     */
    musaErrorMpsConnectionFailed          =     805,

    /**
     * This error indicates that the remote procedural call between the MPS server and the MPS client failed.
     */
    musaErrorMpsRpcFailure                =     806,

    /**
     * This error indicates that the MPS server is not ready to accept new MPS client requests.
     * This error can be returned when the MPS server is in the process of recovering from a fatal failure.
     */
    musaErrorMpsServerNotReady            =     807,

    /**
     * This error indicates that the hardware resources required to create MPS client have been exhausted.
     */
    musaErrorMpsMaxClientsReached         =     808,

    /**
     * This error indicates the the hardware resources required to device connections have been exhausted.
     */
    musaErrorMpsMaxConnectionsReached     =     809,

    /**
     * The operation is not permitted when the stream is capturing.
     */
    musaErrorStreamCaptureUnsupported     =    900,

    /**
     * The current capture sequence on the stream has been invalidated due to
     * a previous error.
     */
    musaErrorStreamCaptureInvalidated     =    901,

    /**
     * The operation would have resulted in a merge of two independent capture
     * sequences.
     */
    musaErrorStreamCaptureMerge           =    902,

    /**
     * The capture was not initiated in this stream.
     */
    musaErrorStreamCaptureUnmatched       =    903,

    /**
     * The capture sequence contains a fork that was not joined to the primary
     * stream.
     */
    musaErrorStreamCaptureUnjoined        =    904,

    /**
     * A dependency would have been created which crosses the capture sequence
     * boundary. Only implicit in-stream ordering dependencies are allowed to
     * cross the boundary.
     */
    musaErrorStreamCaptureIsolation       =    905,

    /**
     * The operation would have resulted in a disallowed implicit dependency on
     * a current capture sequence from musaStreamLegacy.
     */
    musaErrorStreamCaptureImplicit        =    906,

    /**
     * The operation is not permitted on an event which was last recorded in a
     * capturing stream.
     */
    musaErrorCapturedEvent                =    907,
  
    /**
     * A stream capture sequence not initiated with the ::musaStreamCaptureModeRelaxed
     * argument to ::musaStreamBeginCapture was passed to ::musaStreamEndCapture in a
     * different thread.
     */
    musaErrorStreamCaptureWrongThread     =    908,

    /**
     * This indicates that the wait operation has timed out.
     */
    musaErrorTimeout                      =    909,

    /**
     * This error indicates that the graph update was not performed because it included 
     * changes which violated constraints specific to instantiated graph update.
     */
    musaErrorGraphExecUpdateFailure       =    910,

    /**
     * This indicates that an async error has occurred in a device outside of MUSA.
     * If MUSA was waiting for an external device's signal before consuming shared data,
     * the external device signaled an error indicating that the data is not valid for
     * consumption. This leaves the process in an inconsistent state and any further MUSA
     * work will return the same error. To continue using MUSA, the process must be
     * terminated and relaunched.
     */
    musaErrorExternalDevice               =    911,

    /**
     * This indicates that a kernel launch error has occurred due to cluster
     * misconfiguration.
     */
    musaErrorInvalidClusterSize           =    912,

    /**
     * This indicates that an unknown internal error has occurred.
     */
    musaErrorUnknown                      =    999,

    /**
     * Any unhandled MUSA driver error is added to this value and returned via
     * the runtime. Production releases of MUSA should not return such errors.
     * \deprecated
     * This error return is deprecated as of MUSA 4.1.
     */
    musaErrorApiFailureBase               =  10000
};

/**
 * Channel format kind
 */
enum __device_builtin__ musaChannelFormatKind
{
    musaChannelFormatKindSigned                 =   0,      /**< Signed channel format */
    musaChannelFormatKindUnsigned               =   1,      /**< Unsigned channel format */
    musaChannelFormatKindFloat                  =   2,      /**< Float channel format */
    musaChannelFormatKindNone                   =   3,      /**< No channel format */
    musaChannelFormatKindNV12                   =   4,      /**< Unsigned 8-bit integers, planar 4:2:0 YUV format */
    musaChannelFormatKindUnsignedNormalized8X1  =   5,      /**< 1 channel unsigned 8-bit normalized integer */
    musaChannelFormatKindUnsignedNormalized8X2  =   6,      /**< 2 channel unsigned 8-bit normalized integer */
    musaChannelFormatKindUnsignedNormalized8X4  =   7,      /**< 4 channel unsigned 8-bit normalized integer */
    musaChannelFormatKindUnsignedNormalized16X1 =   8,      /**< 1 channel unsigned 16-bit normalized integer */
    musaChannelFormatKindUnsignedNormalized16X2 =   9,      /**< 2 channel unsigned 16-bit normalized integer */
    musaChannelFormatKindUnsignedNormalized16X4 =   10,     /**< 4 channel unsigned 16-bit normalized integer */
    musaChannelFormatKindSignedNormalized8X1    =   11,     /**< 1 channel signed 8-bit normalized integer */
    musaChannelFormatKindSignedNormalized8X2    =   12,     /**< 2 channel signed 8-bit normalized integer */
    musaChannelFormatKindSignedNormalized8X4    =   13,     /**< 4 channel signed 8-bit normalized integer */
    musaChannelFormatKindSignedNormalized16X1   =   14,     /**< 1 channel signed 16-bit normalized integer */
    musaChannelFormatKindSignedNormalized16X2   =   15,     /**< 2 channel signed 16-bit normalized integer */
    musaChannelFormatKindSignedNormalized16X4   =   16      /**< 4 channel signed 16-bit normalized integer */
};

/**
 * MUSA Channel format descriptor
 */
struct __device_builtin__ musaChannelFormatDesc
{
    int                        x; /**< x */
    int                        y; /**< y */
    int                        z; /**< z */
    int                        w; /**< w */
    enum musaChannelFormatKind f; /**< Channel format kind */
};

/**
 * MUSA array
 */
typedef struct musaArray *musaArray_t;

/**
 * MUSA array (as source copy argument)
 */
typedef const struct musaArray *musaArray_const_t;

struct musaArray;

/**
 * MUSA mipmapped array
 */
typedef struct musaMipmappedArray *musaMipmappedArray_t;

/**
 * MUSA mipmapped array (as source argument)
 */
typedef const struct musaMipmappedArray *musaMipmappedArray_const_t;

struct musaMipmappedArray;

/**
 * Indicates that the layered sparse MUSA array or MUSA mipmapped array has a single mip tail region for all layers
 */
#define musaArraySparsePropertiesSingleMipTail   0x1

/**
 * Sparse MUSA array and MUSA mipmapped array properties
 */
struct __device_builtin__ musaArraySparseProperties {
    struct {
        unsigned int width;             /**< Tile width in elements */
        unsigned int height;            /**< Tile height in elements */
        unsigned int depth;             /**< Tile depth in elements */
    } tileExtent;
    unsigned int miptailFirstLevel;     /**< First mip level at which the mip tail begins */   
    unsigned long long miptailSize;     /**< Total size of the mip tail. */
    unsigned int flags;                 /**< Flags will either be zero or ::musaArraySparsePropertiesSingleMipTail */
    unsigned int reserved[4];
};

/**
 * MUSA memory types
 */
enum __device_builtin__ musaMemoryType
{
    musaMemoryTypeUnregistered = 0, /**< Unregistered memory */
    musaMemoryTypeHost         = 1, /**< Host memory */
    musaMemoryTypeDevice       = 2, /**< Device memory */
    musaMemoryTypeManaged      = 3  /**< Managed memory */
};

/**
 * MUSA memory copy types
 */
enum __device_builtin__ musaMemcpyKind
{
    musaMemcpyHostToHost          =   0,      /**< Host   -> Host */
    musaMemcpyHostToDevice        =   1,      /**< Host   -> Device */
    musaMemcpyDeviceToHost        =   2,      /**< Device -> Host */
    musaMemcpyDeviceToDevice      =   3,      /**< Device -> Device */
    musaMemcpyDefault             =   4       /**< Direction of the transfer is inferred from the pointer values. Requires unified virtual addressing */
};

/**
 * MUSA Pitched memory pointer
 *
 * \sa ::make_musaPitchedPtr
 */
struct __device_builtin__ musaPitchedPtr
{
    void   *ptr;      /**< Pointer to allocated memory */
    size_t  pitch;    /**< Pitch of allocated memory in bytes */
    size_t  xsize;    /**< Logical width of allocation in elements */
    size_t  ysize;    /**< Logical height of allocation in elements */
};

/**
 * MUSA extent
 *
 * \sa ::make_musaExtent
 */
struct __device_builtin__ musaExtent
{
    size_t width;     /**< Width in elements when referring to array memory, in bytes when referring to linear memory */
    size_t height;    /**< Height in elements */
    size_t depth;     /**< Depth in elements */
};

/**
 * MUSA 3D position
 *
 * \sa ::make_musaPos
 */
struct __device_builtin__ musaPos
{
    size_t x;     /**< x */
    size_t y;     /**< y */
    size_t z;     /**< z */
};

/**
 * MUSA 3D memory copying parameters
 */
struct __device_builtin__ musaMemcpy3DParms
{
    musaArray_t            srcArray;  /**< Source memory address */
    struct musaPos         srcPos;    /**< Source position offset */
    struct musaPitchedPtr  srcPtr;    /**< Pitched source memory address */
  
    musaArray_t            dstArray;  /**< Destination memory address */
    struct musaPos         dstPos;    /**< Destination position offset */
    struct musaPitchedPtr  dstPtr;    /**< Pitched destination memory address */
  
    struct musaExtent      extent;    /**< Requested memory copy size */
    enum musaMemcpyKind    kind;      /**< Type of transfer */
};

/**
 * MUSA 3D cross-device memory copying parameters
 */
struct __device_builtin__ musaMemcpy3DPeerParms
{
    musaArray_t            srcArray;  /**< Source memory address */
    struct musaPos         srcPos;    /**< Source position offset */
    struct musaPitchedPtr  srcPtr;    /**< Pitched source memory address */
    int                    srcDevice; /**< Source device */
  
    musaArray_t            dstArray;  /**< Destination memory address */
    struct musaPos         dstPos;    /**< Destination position offset */
    struct musaPitchedPtr  dstPtr;    /**< Pitched destination memory address */
    int                    dstDevice; /**< Destination device */
  
    struct musaExtent      extent;    /**< Requested memory copy size */
};

/**
 * MUSA Memset node parameters
 */
struct __device_builtin__  musaMemsetParams {
    void *dst;                              /**< Destination device pointer */
    size_t pitch;                           /**< Pitch of destination device pointer. Unused if height is 1 */
    unsigned int value;                     /**< Value to be set */
    unsigned int elementSize;               /**< Size of each element in bytes. Must be 1, 2, or 4. */
    size_t width;                           /**< Width of the row in elements */
    size_t height;                          /**< Number of rows */
};

/**
 * Specifies performance hint with ::musaAccessPolicyWindow for hitProp and missProp members.
 */
enum __device_builtin__  musaAccessProperty {
    musaAccessPropertyNormal = 0,       /**< Normal cache persistence. */
    musaAccessPropertyStreaming = 1,    /**< Streaming access is less likely to persit from cache. */
    musaAccessPropertyPersisting = 2    /**< Persisting access is more likely to persist in cache.*/
};

/**
 * Specifies an access policy for a window, a contiguous extent of memory
 * beginning at base_ptr and ending at base_ptr + num_bytes.
 * Partition into many segments and assign segments such that.
 * sum of "hit segments" / window == approx. ratio.
 * sum of "miss segments" / window == approx 1-ratio.
 * Segments and ratio specifications are fitted to the capabilities of
 * the architecture.
 * Accesses in a hit segment apply the hitProp access policy.
 * Accesses in a miss segment apply the missProp access policy.
 */
struct __device_builtin__ musaAccessPolicyWindow {
    void *base_ptr;                     /**< Starting address of the access policy window. MUSA driver may align it. */
    size_t num_bytes;                   /**< Size in bytes of the window policy. MUSA driver may restrict the maximum size and alignment. */
    float hitRatio;                     /**< hitRatio specifies percentage of lines assigned hitProp, rest are assigned missProp. */
    enum musaAccessProperty hitProp;    /**< ::MUaccessProperty set for hit. */
    enum musaAccessProperty missProp;   /**< ::MUaccessProperty set for miss. Must be either NORMAL or STREAMING. */
};

#ifdef _WIN32
#define MUSART_CB __stdcall
#else
#define MUSART_CB
#endif

/**
 * MUSA host function
 * \param userData Argument value passed to the function
 */
typedef void (MUSART_CB *musaHostFn_t)(void *userData);

/**
 * MUSA host node parameters
 */
struct __device_builtin__ musaHostNodeParams {
    musaHostFn_t fn;    /**< The function to call when the node executes */
    void* userData; /**< Argument to pass to the function */
};

/**
 * Possible stream capture statuses returned by ::musaStreamIsCapturing
 */
enum __device_builtin__ musaStreamCaptureStatus {
    musaStreamCaptureStatusNone        = 0, /**< Stream is not capturing */
    musaStreamCaptureStatusActive      = 1, /**< Stream is actively capturing */
    musaStreamCaptureStatusInvalidated = 2  /**< Stream is part of a capture sequence that
                                                   has been invalidated, but not terminated */
};

/**
 * Possible modes for stream capture thread interactions. For more details see
 * ::musaStreamBeginCapture and ::musaThreadExchangeStreamCaptureMode
 */
enum __device_builtin__ musaStreamCaptureMode {
    musaStreamCaptureModeGlobal      = 0,
    musaStreamCaptureModeThreadLocal = 1,
    musaStreamCaptureModeRelaxed     = 2
};

enum __device_builtin__ musaSynchronizationPolicy {
    musaSyncPolicyAuto = 1,
    musaSyncPolicySpin = 2,
    musaSyncPolicyYield = 3,
    musaSyncPolicyBlockingSync = 4
};

/**
 * Cluster scheduling policies. These may be passed to ::musaFuncSetAttribute
 */
enum __device_builtin__ musaClusterSchedulingPolicy {
    musaClusterSchedulingPolicyDefault       = 0, /**< the default policy */
    musaClusterSchedulingPolicySpread        = 1, /**< spread the blocks within a cluster to the SMs */
    musaClusterSchedulingPolicyLoadBalancing = 2  /**< allow the hardware to load-balance the blocks in a cluster to the SMs */
};

/**
 * Stream Attributes
 */
enum __device_builtin__ musaStreamAttrID {
    musaStreamAttributeAccessPolicyWindow     = 1,  /**< Identifier for ::musaStreamAttrValue::accessPolicyWindow. */
    musaStreamAttributeSynchronizationPolicy  = 3   /**< ::musaSynchronizationPolicy for work queued up in this stream */
};

/**
 * Stream attributes union used with ::musaStreamSetAttribute/::musaStreamGetAttribute
 */
union __device_builtin__ musaStreamAttrValue {
    struct musaAccessPolicyWindow accessPolicyWindow;
    enum musaSynchronizationPolicy syncPolicy;
};

/**
 * Flags for ::musaStreamUpdateCaptureDependencies
 */
enum __device_builtin__ musaStreamUpdateCaptureDependenciesFlags {
    musaStreamAddCaptureDependencies = 0x0, /**< Add new nodes to the dependency set */
    musaStreamSetCaptureDependencies = 0x1  /**< Replace the dependency set with the new nodes */
};

/**
 * Flags for user objects for graphs
 */
enum __device_builtin__ musaUserObjectFlags {
    musaUserObjectNoDestructorSync = 0x1  /**< Indicates the destructor execution is not synchronized by any MUSA handle. */
};

/**
 * Flags for retaining user object references for graphs
 */
enum __device_builtin__ musaUserObjectRetainFlags {
    musaGraphUserObjectMove = 0x1  /**< Transfer references from the caller rather than creating new references. */
};

/**
 * MUSA graphics interop resource
 */
struct musaGraphicsResource;

/**
 * MUSA graphics interop register flags
 */
enum __device_builtin__ musaGraphicsRegisterFlags
{
    musaGraphicsRegisterFlagsNone             = 0,  /**< Default */
    musaGraphicsRegisterFlagsReadOnly         = 1,  /**< MUSA will not write to this resource */ 
    musaGraphicsRegisterFlagsWriteDiscard     = 2,  /**< MUSA will only write to and will not read from this resource */
    musaGraphicsRegisterFlagsSurfaceLoadStore = 4,  /**< MUSA will bind this resource to a surface reference */
    musaGraphicsRegisterFlagsTextureGather    = 8   /**< MUSA will perform texture gather operations on this resource */
};

/**
 * MUSA graphics interop map flags
 */
enum __device_builtin__ musaGraphicsMapFlags
{
    musaGraphicsMapFlagsNone         = 0,  /**< Default; Assume resource can be read/written */
    musaGraphicsMapFlagsReadOnly     = 1,  /**< MUSA will not write to this resource */
    musaGraphicsMapFlagsWriteDiscard = 2   /**< MUSA will only write to and will not read from this resource */
};

/**
 * MUSA graphics interop array indices for cube maps
 */
enum __device_builtin__ musaGraphicsCubeFace 
{
    musaGraphicsCubeFacePositiveX = 0x00, /**< Positive X face of cubemap */
    musaGraphicsCubeFaceNegativeX = 0x01, /**< Negative X face of cubemap */
    musaGraphicsCubeFacePositiveY = 0x02, /**< Positive Y face of cubemap */
    musaGraphicsCubeFaceNegativeY = 0x03, /**< Negative Y face of cubemap */
    musaGraphicsCubeFacePositiveZ = 0x04, /**< Positive Z face of cubemap */
    musaGraphicsCubeFaceNegativeZ = 0x05  /**< Negative Z face of cubemap */
};

/**
 * Graph kernel node Attributes
 */
enum __device_builtin__ musaKernelNodeAttrID {
    musaKernelNodeAttributeAccessPolicyWindow   = 1,   /**< Identifier for ::musaKernelNodeAttrValue::accessPolicyWindow. */
    musaKernelNodeAttributeCooperative          = 2    /**< Allows a kernel node to be cooperative (see ::musaLaunchCooperativeKernel). */
};

/**
 * Graph kernel node attributes union, used with ::musaGraphKernelNodeSetAttribute/::musaGraphKernelNodeGetAttribute
 */
union __device_builtin__ musaKernelNodeAttrValue {
    struct musaAccessPolicyWindow accessPolicyWindow;          /**< Attribute ::MUaccessPolicyWindow. */
    int cooperative;
};

/**
 * MUSA resource types
 */
enum __device_builtin__ musaResourceType
{
    musaResourceTypeArray          = 0x00, /**< Array resource */
    musaResourceTypeMipmappedArray = 0x01, /**< Mipmapped array resource */
    musaResourceTypeLinear         = 0x02, /**< Linear resource */
    musaResourceTypePitch2D        = 0x03  /**< Pitch 2D resource */
};

/**
 * MUSA texture resource view formats
 */
enum __device_builtin__ musaResourceViewFormat
{
    musaResViewFormatNone                      = 0x00, /**< No resource view format (use underlying resource format) */
    musaResViewFormatUnsignedChar1             = 0x01, /**< 1 channel unsigned 8-bit integers */
    musaResViewFormatUnsignedChar2             = 0x02, /**< 2 channel unsigned 8-bit integers */
    musaResViewFormatUnsignedChar4             = 0x03, /**< 4 channel unsigned 8-bit integers */
    musaResViewFormatSignedChar1               = 0x04, /**< 1 channel signed 8-bit integers */
    musaResViewFormatSignedChar2               = 0x05, /**< 2 channel signed 8-bit integers */
    musaResViewFormatSignedChar4               = 0x06, /**< 4 channel signed 8-bit integers */
    musaResViewFormatUnsignedShort1            = 0x07, /**< 1 channel unsigned 16-bit integers */
    musaResViewFormatUnsignedShort2            = 0x08, /**< 2 channel unsigned 16-bit integers */
    musaResViewFormatUnsignedShort4            = 0x09, /**< 4 channel unsigned 16-bit integers */
    musaResViewFormatSignedShort1              = 0x0a, /**< 1 channel signed 16-bit integers */
    musaResViewFormatSignedShort2              = 0x0b, /**< 2 channel signed 16-bit integers */
    musaResViewFormatSignedShort4              = 0x0c, /**< 4 channel signed 16-bit integers */
    musaResViewFormatUnsignedInt1              = 0x0d, /**< 1 channel unsigned 32-bit integers */
    musaResViewFormatUnsignedInt2              = 0x0e, /**< 2 channel unsigned 32-bit integers */
    musaResViewFormatUnsignedInt4              = 0x0f, /**< 4 channel unsigned 32-bit integers */
    musaResViewFormatSignedInt1                = 0x10, /**< 1 channel signed 32-bit integers */
    musaResViewFormatSignedInt2                = 0x11, /**< 2 channel signed 32-bit integers */
    musaResViewFormatSignedInt4                = 0x12, /**< 4 channel signed 32-bit integers */
    musaResViewFormatHalf1                     = 0x13, /**< 1 channel 16-bit floating point */
    musaResViewFormatHalf2                     = 0x14, /**< 2 channel 16-bit floating point */
    musaResViewFormatHalf4                     = 0x15, /**< 4 channel 16-bit floating point */
    musaResViewFormatFloat1                    = 0x16, /**< 1 channel 32-bit floating point */
    musaResViewFormatFloat2                    = 0x17, /**< 2 channel 32-bit floating point */
    musaResViewFormatFloat4                    = 0x18, /**< 4 channel 32-bit floating point */
    musaResViewFormatUnsignedBlockCompressed1  = 0x19, /**< Block compressed 1 */
    musaResViewFormatUnsignedBlockCompressed2  = 0x1a, /**< Block compressed 2 */
    musaResViewFormatUnsignedBlockCompressed3  = 0x1b, /**< Block compressed 3 */
    musaResViewFormatUnsignedBlockCompressed4  = 0x1c, /**< Block compressed 4 unsigned */
    musaResViewFormatSignedBlockCompressed4    = 0x1d, /**< Block compressed 4 signed */
    musaResViewFormatUnsignedBlockCompressed5  = 0x1e, /**< Block compressed 5 unsigned */
    musaResViewFormatSignedBlockCompressed5    = 0x1f, /**< Block compressed 5 signed */
    musaResViewFormatUnsignedBlockCompressed6H = 0x20, /**< Block compressed 6 unsigned half-float */
    musaResViewFormatSignedBlockCompressed6H   = 0x21, /**< Block compressed 6 signed half-float */
    musaResViewFormatUnsignedBlockCompressed7  = 0x22  /**< Block compressed 7 */
};

/**
 * MUSA resource descriptor
 */
struct __device_builtin__ musaResourceDesc {
    enum musaResourceType resType;             /**< Resource type */
    
    union {
        struct {
            musaArray_t array;                 /**< MUSA array */
        } array;
        struct {
            musaMipmappedArray_t mipmap;       /**< MUSA mipmapped array */
        } mipmap;
        struct {
            void *devPtr;                      /**< Device pointer */
            struct musaChannelFormatDesc desc; /**< Channel descriptor */
            size_t sizeInBytes;                /**< Size in bytes */
        } linear;
        struct {
            void *devPtr;                      /**< Device pointer */
            struct musaChannelFormatDesc desc; /**< Channel descriptor */
            size_t width;                      /**< Width of the array in elements */
            size_t height;                     /**< Height of the array in elements */
            size_t pitchInBytes;               /**< Pitch between two rows in bytes */
        } pitch2D;
    } res;
};

/**
 * MUSA resource view descriptor
 */
struct __device_builtin__ musaResourceViewDesc
{
    enum musaResourceViewFormat format;           /**< Resource view format */
    size_t                      width;            /**< Width of the resource view */
    size_t                      height;           /**< Height of the resource view */
    size_t                      depth;            /**< Depth of the resource view */
    unsigned int                firstMipmapLevel; /**< First defined mipmap level */
    unsigned int                lastMipmapLevel;  /**< Last defined mipmap level */
    unsigned int                firstLayer;       /**< First layer index */
    unsigned int                lastLayer;        /**< Last layer index */
};

/**
 * MUSA pointer attributes
 */
struct __device_builtin__ musaPointerAttributes
{
    /**
     * The type of memory - ::musaMemoryTypeUnregistered, ::musaMemoryTypeHost,
     * ::musaMemoryTypeDevice or ::musaMemoryTypeManaged.
     */
    enum musaMemoryType type;

    /** 
     * The device against which the memory was allocated or registered.
     * If the memory type is ::musaMemoryTypeDevice then this identifies 
     * the device on which the memory referred physically resides.  If
     * the memory type is ::musaMemoryTypeHost or::musaMemoryTypeManaged then
     * this identifies the device which was current when the memory was allocated
     * or registered (and if that device is deinitialized then this allocation
     * will vanish with that device's state).
     */
    int device;

    /**
     * The address which may be dereferenced on the current device to access 
     * the memory or NULL if no such address exists.
     */
    void *devicePointer;

    /**
     * The address which may be dereferenced on the host to access the
     * memory or NULL if no such address exists.
     *
     * \note MUSA doesn't check if unregistered memory is allocated so this field
     * may contain invalid pointer if an invalid pointer has been passed to MUSA.
     */
    void *hostPointer;
};

/**
 * MUSA function attributes
 */
struct __device_builtin__ musaFuncAttributes
{
   /**
    * The size in bytes of statically-allocated shared memory per block
    * required by this function. This does not include dynamically-allocated
    * shared memory requested by the user at runtime.
    */
   size_t sharedSizeBytes;

   /**
    * The size in bytes of user-allocated constant memory required by this
    * function.
    */
   size_t constSizeBytes;

   /**
    * The size in bytes of local memory used by each thread of this function.
    */
   size_t localSizeBytes;

   /**
    * The maximum number of threads per block, beyond which a launch of the
    * function would fail. This number depends on both the function and the
    * device on which the function is currently loaded.
    */
   int maxThreadsPerBlock;

   /**
    * The number of registers used by each thread of this function.
    */
   int numRegs;

   /**
    * The PTX virtual architecture version for which the function was
    * compiled. This value is the major PTX version * 10 + the minor PTX
    * version, so a PTX version 1.3 function would return the value 13.
    */
   int ptxVersion;

   /**
    * The binary architecture version for which the function was compiled.
    * This value is the major binary version * 10 + the minor binary version,
    * so a binary version 1.3 function would return the value 13.
    */
   int binaryVersion;

   /**
    * The attribute to indicate whether the function has been compiled with 
    * user specified option "-Xptxas --dlcm=ca" set.
    */
   int cacheModeCA;

   /**
    * The maximum size in bytes of dynamic shared memory per block for 
    * this function. Any launch must have a dynamic shared memory size
    * smaller than this value.
    */
   int maxDynamicSharedSizeBytes;

   /**
    * On devices where the L1 cache and shared memory use the same hardware resources, 
    * this sets the shared memory carveout preference, in percent of the maximum shared memory. 
    * Refer to ::musaDevAttrMaxSharedMemoryPerMultiprocessor.
    * This is only a hint, and the driver can choose a different ratio if required to execute the function.
    * See ::musaFuncSetAttribute
    */
   int preferredShmemCarveout;
};

/**
 * MUSA function attributes that can be set using ::musaFuncSetAttribute
 */
enum __device_builtin__ musaFuncAttribute
{
    musaFuncAttributeMaxDynamicSharedMemorySize = 8, /**< Maximum dynamic shared memory size */
    musaFuncAttributePreferredSharedMemoryCarveout = 9, /**< Preferred shared memory-L1 cache split */
    musaFuncAttributeMax
};

/**
 * MUSA function cache configurations
 */
enum __device_builtin__ musaFuncCache
{
    musaFuncCachePreferNone   = 0,    /**< Default function cache configuration, no preference */
    musaFuncCachePreferShared = 1,    /**< Prefer larger shared memory and smaller L1 cache  */
    musaFuncCachePreferL1     = 2,    /**< Prefer larger L1 cache and smaller shared memory */
    musaFuncCachePreferEqual  = 3     /**< Prefer equal size L1 cache and shared memory */
};

/**
 * MUSA shared memory configuration
 */

enum __device_builtin__ musaSharedMemConfig
{
    musaSharedMemBankSizeDefault   = 0,
    musaSharedMemBankSizeFourByte  = 1,
    musaSharedMemBankSizeEightByte = 2
};

/** 
 * Shared memory carveout configurations. These may be passed to musaFuncSetAttribute
 */
enum __device_builtin__ musaSharedCarveout {
    musaSharedmemCarveoutDefault      = -1,  /**< No preference for shared memory or L1 (default) */
    musaSharedmemCarveoutMaxShared    = 100, /**< Prefer maximum available shared memory, minimum L1 cache */
    musaSharedmemCarveoutMaxL1        = 0    /**< Prefer maximum available L1 cache, minimum shared memory */
};

/**
 * MUSA device compute modes
 */
enum __device_builtin__ musaComputeMode
{
    musaComputeModeDefault          = 0,  /**< Default compute mode (Multiple threads can use ::musaSetDevice() with this device) */
    musaComputeModeExclusive        = 1,  /**< Compute-exclusive-thread mode (Only one thread in one process will be able to use ::musaSetDevice() with this device) */
    musaComputeModeProhibited       = 2,  /**< Compute-prohibited mode (No threads can use ::musaSetDevice() with this device) */
    musaComputeModeExclusiveProcess = 3   /**< Compute-exclusive-process mode (Many threads in one process will be able to use ::musaSetDevice() with this device) */
};

/**
 * MUSA Limits
 */
enum __device_builtin__ musaLimit
{
    musaLimitStackSize                    = 0x00, /**< GPU thread stack size */
    musaLimitPrintfFifoSize               = 0x01, /**< GPU printf FIFO size */
    musaLimitMallocHeapSize               = 0x02, /**< GPU malloc heap size */
    musaLimitDevRuntimeSyncDepth          = 0x03, /**< GPU device runtime synchronize depth */
    musaLimitDevRuntimePendingLaunchCount = 0x04, /**< GPU device runtime pending launch count */
    musaLimitMaxL2FetchGranularity        = 0x05, /**< A value between 0 and 128 that indicates the maximum fetch granularity of L2 (in Bytes). This is a hint */
    musaLimitPersistingL2CacheSize        = 0x06  /**< A size in bytes for L2 persisting lines cache size */
};

/**
 * MUSA Memory Advise values
 */
enum __device_builtin__ musaMemoryAdvise
{
    musaMemAdviseSetReadMostly          = 1, /**< Data will mostly be read and only occassionally be written to */
    musaMemAdviseUnsetReadMostly        = 2, /**< Undo the effect of ::musaMemAdviseSetReadMostly */
    musaMemAdviseSetPreferredLocation   = 3, /**< Set the preferred location for the data as the specified device */
    musaMemAdviseUnsetPreferredLocation = 4, /**< Clear the preferred location for the data */
    musaMemAdviseSetAccessedBy          = 5, /**< Data will be accessed by the specified device, so prevent page faults as much as possible */
    musaMemAdviseUnsetAccessedBy        = 6  /**< Let the Unified Memory subsystem decide on the page faulting policy for the specified device */
};

/**
 * MUSA range attributes
 */
enum __device_builtin__ musaMemRangeAttribute
{
    musaMemRangeAttributeReadMostly           = 1, /**< Whether the range will mostly be read and only occassionally be written to */
    musaMemRangeAttributePreferredLocation    = 2, /**< The preferred location of the range */
    musaMemRangeAttributeAccessedBy           = 3, /**< Memory range has ::musaMemAdviseSetAccessedBy set for specified device */
    musaMemRangeAttributeLastPrefetchLocation = 4  /**< The last location to which the range was prefetched */
};

/**
 * MUSA Profiler Output modes
 */
enum __device_builtin__ musaOutputMode
{
    musaKeyValuePair    = 0x00, /**< Output mode Key-Value pair format. */
    musaCSV             = 0x01  /**< Output mode Comma separated values format. */
};

/**
 * MUSA GPUDirect RDMA flush writes APIs supported on the device
 */
enum __device_builtin__ musaFlushGPUDirectRDMAWritesOptions {
    musaFlushGPUDirectRDMAWritesOptionHost   = 1<<0, /**< ::musaDeviceFlushGPUDirectRDMAWrites() and its MUSA Driver API counterpart are supported on the device. */
    musaFlushGPUDirectRDMAWritesOptionMemOps = 1<<1  /**< The ::MU_STREAM_WAIT_VALUE_FLUSH flag and the ::MU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES MemOp are supported on the MUSA device. */
};

/**
 * MUSA GPUDirect RDMA flush writes ordering features of the device
 */
enum __device_builtin__ musaGPUDirectRDMAWritesOrdering {
    musaGPUDirectRDMAWritesOrderingNone       = 0,   /**< The device does not natively support ordering of GPUDirect RDMA writes. ::musaFlushGPUDirectRDMAWrites() can be leveraged if supported. */
    musaGPUDirectRDMAWritesOrderingOwner      = 100, /**< Natively, the device can consistently consume GPUDirect RDMA writes, although other MUSA devices may not. */
    musaGPUDirectRDMAWritesOrderingAllDevices = 200  /**< Any MUSA device in the system can consistently consume GPUDirect RDMA writes to this device. */
};

/**
 * MUSA GPUDirect RDMA flush writes scopes
 */
enum __device_builtin__ musaFlushGPUDirectRDMAWritesScope {
    musaFlushGPUDirectRDMAWritesToOwner      = 100, /**< Blocks until remote writes are visible to the MUSA device context owning the data. */
    musaFlushGPUDirectRDMAWritesToAllDevices = 200  /**< Blocks until remote writes are visible to all MUSA device contexts. */
};

/**
 * MUSA GPUDirect RDMA flush writes targets
 */
enum __device_builtin__ musaFlushGPUDirectRDMAWritesTarget {
    musaFlushGPUDirectRDMAWritesTargetCurrentDevice /**< Sets the target for ::musaDeviceFlushGPUDirectRDMAWrites() to the currently active MUSA device context. */
};


/**
 * MUSA device attributes
 */
enum __device_builtin__ musaDeviceAttr
{
    musaDevAttrMaxThreadsPerBlock             = 1,  /**< Maximum number of threads per block */
    musaDevAttrMaxBlockDimX                   = 2,  /**< Maximum block dimension X */
    musaDevAttrMaxBlockDimY                   = 3,  /**< Maximum block dimension Y */
    musaDevAttrMaxBlockDimZ                   = 4,  /**< Maximum block dimension Z */
    musaDevAttrMaxGridDimX                    = 5,  /**< Maximum grid dimension X */
    musaDevAttrMaxGridDimY                    = 6,  /**< Maximum grid dimension Y */
    musaDevAttrMaxGridDimZ                    = 7,  /**< Maximum grid dimension Z */
    musaDevAttrMaxSharedMemoryPerBlock        = 8,  /**< Maximum shared memory available per block in bytes */
    musaDevAttrTotalConstantMemory            = 9,  /**< Memory available on device for __constant__ variables in a MUSA C kernel in bytes */
    musaDevAttrWarpSize                       = 10, /**< Warp size in threads */
    musaDevAttrMaxPitch                       = 11, /**< Maximum pitch in bytes allowed by memory copies */
    musaDevAttrMaxRegistersPerBlock           = 12, /**< Maximum number of 32-bit registers available per block */
    musaDevAttrClockRate                      = 13, /**< Peak clock frequency in kilohertz */
    musaDevAttrTextureAlignment               = 14, /**< Alignment requirement for textures */
    musaDevAttrGpuOverlap                     = 15, /**< Device can possibly copy memory and execute a kernel concurrently */
    musaDevAttrMultiProcessorCount            = 16, /**< Number of multiprocessors on device */
    musaDevAttrKernelExecTimeout              = 17, /**< Specifies whether there is a run time limit on kernels */
    musaDevAttrIntegrated                     = 18, /**< Device is integrated with host memory */
    musaDevAttrCanMapHostMemory               = 19, /**< Device can map host memory into MUSA address space */
    musaDevAttrComputeMode                    = 20, /**< Compute mode (See ::musaComputeMode for details) */
    musaDevAttrMaxTexture1DWidth              = 21, /**< Maximum 1D texture width */
    musaDevAttrMaxTexture2DWidth              = 22, /**< Maximum 2D texture width */
    musaDevAttrMaxTexture2DHeight             = 23, /**< Maximum 2D texture height */
    musaDevAttrMaxTexture3DWidth              = 24, /**< Maximum 3D texture width */
    musaDevAttrMaxTexture3DHeight             = 25, /**< Maximum 3D texture height */
    musaDevAttrMaxTexture3DDepth              = 26, /**< Maximum 3D texture depth */
    musaDevAttrMaxTexture2DLayeredWidth       = 27, /**< Maximum 2D layered texture width */
    musaDevAttrMaxTexture2DLayeredHeight      = 28, /**< Maximum 2D layered texture height */
    musaDevAttrMaxTexture2DLayeredLayers      = 29, /**< Maximum layers in a 2D layered texture */
    musaDevAttrSurfaceAlignment               = 30, /**< Alignment requirement for surfaces */
    musaDevAttrConcurrentKernels              = 31, /**< Device can possibly execute multiple kernels concurrently */
    musaDevAttrEccEnabled                     = 32, /**< Device has ECC support enabled */
    musaDevAttrPciBusId                       = 33, /**< PCI bus ID of the device */
    musaDevAttrPciDeviceId                    = 34, /**< PCI device ID of the device */
    musaDevAttrTccDriver                      = 35, /**< Device is using TCC driver model */
    musaDevAttrMemoryClockRate                = 36, /**< Peak memory clock frequency in kilohertz */
    musaDevAttrGlobalMemoryBusWidth           = 37, /**< Global memory bus width in bits */
    musaDevAttrL2CacheSize                    = 38, /**< Size of L2 cache in bytes */
    musaDevAttrMaxThreadsPerMultiProcessor    = 39, /**< Maximum resident threads per multiprocessor */
    musaDevAttrAsyncEngineCount               = 40, /**< Number of asynchronous engines */
    musaDevAttrUnifiedAddressing              = 41, /**< Device shares a unified address space with the host */    
    musaDevAttrMaxTexture1DLayeredWidth       = 42, /**< Maximum 1D layered texture width */
    musaDevAttrMaxTexture1DLayeredLayers      = 43, /**< Maximum layers in a 1D layered texture */
    musaDevAttrMaxTexture2DGatherWidth        = 45, /**< Maximum 2D texture width if musaArrayTextureGather is set */
    musaDevAttrMaxTexture2DGatherHeight       = 46, /**< Maximum 2D texture height if musaArrayTextureGather is set */
    musaDevAttrMaxTexture3DWidthAlt           = 47, /**< Alternate maximum 3D texture width */
    musaDevAttrMaxTexture3DHeightAlt          = 48, /**< Alternate maximum 3D texture height */
    musaDevAttrMaxTexture3DDepthAlt           = 49, /**< Alternate maximum 3D texture depth */
    musaDevAttrPciDomainId                    = 50, /**< PCI domain ID of the device */
    musaDevAttrTexturePitchAlignment          = 51, /**< Pitch alignment requirement for textures */
    musaDevAttrMaxTextureCubemapWidth         = 52, /**< Maximum cubemap texture width/height */
    musaDevAttrMaxTextureCubemapLayeredWidth  = 53, /**< Maximum cubemap layered texture width/height */
    musaDevAttrMaxTextureCubemapLayeredLayers = 54, /**< Maximum layers in a cubemap layered texture */
    musaDevAttrMaxSurface1DWidth              = 55, /**< Maximum 1D surface width */
    musaDevAttrMaxSurface2DWidth              = 56, /**< Maximum 2D surface width */
    musaDevAttrMaxSurface2DHeight             = 57, /**< Maximum 2D surface height */
    musaDevAttrMaxSurface3DWidth              = 58, /**< Maximum 3D surface width */
    musaDevAttrMaxSurface3DHeight             = 59, /**< Maximum 3D surface height */
    musaDevAttrMaxSurface3DDepth              = 60, /**< Maximum 3D surface depth */
    musaDevAttrMaxSurface1DLayeredWidth       = 61, /**< Maximum 1D layered surface width */
    musaDevAttrMaxSurface1DLayeredLayers      = 62, /**< Maximum layers in a 1D layered surface */
    musaDevAttrMaxSurface2DLayeredWidth       = 63, /**< Maximum 2D layered surface width */
    musaDevAttrMaxSurface2DLayeredHeight      = 64, /**< Maximum 2D layered surface height */
    musaDevAttrMaxSurface2DLayeredLayers      = 65, /**< Maximum layers in a 2D layered surface */
    musaDevAttrMaxSurfaceCubemapWidth         = 66, /**< Maximum cubemap surface width */
    musaDevAttrMaxSurfaceCubemapLayeredWidth  = 67, /**< Maximum cubemap layered surface width */
    musaDevAttrMaxSurfaceCubemapLayeredLayers = 68, /**< Maximum layers in a cubemap layered surface */
    musaDevAttrMaxTexture1DLinearWidth        = 69, /**< Maximum 1D linear texture width */
    musaDevAttrMaxTexture2DLinearWidth        = 70, /**< Maximum 2D linear texture width */
    musaDevAttrMaxTexture2DLinearHeight       = 71, /**< Maximum 2D linear texture height */
    musaDevAttrMaxTexture2DLinearPitch        = 72, /**< Maximum 2D linear texture pitch in bytes */
    musaDevAttrMaxTexture2DMipmappedWidth     = 73, /**< Maximum mipmapped 2D texture width */
    musaDevAttrMaxTexture2DMipmappedHeight    = 74, /**< Maximum mipmapped 2D texture height */
    musaDevAttrComputeCapabilityMajor         = 75, /**< Major compute capability version number */ 
    musaDevAttrComputeCapabilityMinor         = 76, /**< Minor compute capability version number */
    musaDevAttrMaxTexture1DMipmappedWidth     = 77, /**< Maximum mipmapped 1D texture width */
    musaDevAttrStreamPrioritiesSupported      = 78, /**< Device supports stream priorities */
    musaDevAttrGlobalL1CacheSupported         = 79, /**< Device supports caching globals in L1 */
    musaDevAttrLocalL1CacheSupported          = 80, /**< Device supports caching locals in L1 */
    musaDevAttrMaxSharedMemoryPerMultiprocessor = 81, /**< Maximum shared memory available per multiprocessor in bytes */
    musaDevAttrMaxRegistersPerMultiprocessor  = 82, /**< Maximum number of 32-bit registers available per multiprocessor */
    musaDevAttrManagedMemory                  = 83, /**< Device can allocate managed memory on this system */
    musaDevAttrIsMultiGpuBoard                = 84, /**< Device is on a multi-GPU board */
    musaDevAttrMultiGpuBoardGroupID           = 85, /**< Unique identifier for a group of devices on the same multi-GPU board */
    musaDevAttrHostNativeAtomicSupported      = 86, /**< Link between the device and the host supports native atomic operations */
    musaDevAttrSingleToDoublePrecisionPerfRatio = 87, /**< Ratio of single precision performance (in floating-point operations per second) to double precision performance */
    musaDevAttrPageableMemoryAccess           = 88, /**< Device supports coherently accessing pageable memory without calling musaHostRegister on it */
    musaDevAttrConcurrentManagedAccess        = 89, /**< Device can coherently access managed memory concurrently with the CPU */
    musaDevAttrComputePreemptionSupported     = 90, /**< Device supports Compute Preemption */
    musaDevAttrCanUseHostPointerForRegisteredMem = 91, /**< Device can access host registered memory at the same virtual address as the CPU */
    musaDevAttrReserved92                     = 92,
    musaDevAttrReserved93                     = 93,
    musaDevAttrReserved94                     = 94,
    musaDevAttrCooperativeLaunch              = 95, /**< Device supports launching cooperative kernels via ::musaLaunchCooperativeKernel*/
    musaDevAttrCooperativeMultiDeviceLaunch   = 96, /**< Deprecated, musaLaunchCooperativeKernelMultiDevice is deprecated. */
    musaDevAttrMaxSharedMemoryPerBlockOptin   = 97, /**< The maximum optin shared memory per block. This value may vary by chip. See ::musaFuncSetAttribute */
    musaDevAttrCanFlushRemoteWrites           = 98, /**< Device supports flushing of outstanding remote writes. */
    musaDevAttrHostRegisterSupported          = 99, /**< Device supports host memory registration via ::musaHostRegister. */
    musaDevAttrPageableMemoryAccessUsesHostPageTables = 100, /**< Device accesses pageable memory via the host's page tables. */
    musaDevAttrDirectManagedMemAccessFromHost = 101, /**< Host can directly access managed memory on the device without migration. */
    musaDevAttrMaxBlocksPerMultiprocessor     = 106, /**< Maximum number of blocks per multiprocessor */
    musaDevAttrMaxPersistingL2CacheSize       = 108, /**< Maximum L2 persisting lines capacity setting in bytes. */
    musaDevAttrMaxAccessPolicyWindowSize      = 109, /**< Maximum value of musaAccessPolicyWindow::num_bytes. */
    musaDevAttrReservedSharedMemoryPerBlock   = 111, /**< Shared memory reserved by MUSA driver per block in bytes */
    musaDevAttrSparseMusaArraySupported       = 112, /**< Device supports sparse MUSA arrays and sparse MUSA mipmapped arrays */
    musaDevAttrHostRegisterReadOnlySupported  = 113,  /**< Device supports using the ::musaHostRegister flag musaHostRegisterReadOnly to register memory that must be mapped as read-only to the GPU */
    musaDevAttrMaxTimelineSemaphoreInteropSupported = 114,  /**< External timeline semaphore interop is supported on the device */
    musaDevAttrMemoryPoolsSupported           = 115, /**< Device supports using the ::musaMallocAsync and ::musaMemPool family of APIs */
    musaDevAttrGPUDirectRDMASupported         = 116, /**< Device supports GPUDirect RDMA APIs, like mthreads_p2p_get_pages (see https://docs.mthreads.com/musa/gpudirect-rdma for more information) */
    musaDevAttrGPUDirectRDMAFlushWritesOptions = 117, /**< The returned attribute shall be interpreted as a bitmask, where the individual bits are listed in the ::musaFlushGPUDirectRDMAWritesOptions enum */
    musaDevAttrGPUDirectRDMAWritesOrdering    = 118, /**< GPUDirect RDMA writes to the device do not need to be flushed for consumers within the scope indicated by the returned attribute. See ::musaGPUDirectRDMAWritesOrdering for the numerical values returned here. */
    musaDevAttrMemoryPoolSupportedHandleTypes = 119, /**< Handle types supported with mempool based IPC */
    musaDevAttrMax
};

/**
 * MUSA memory pool attributes
 */
enum __device_builtin__ musaMemPoolAttr
{
    /**
     * (value type = int)
     * Allow muMemAllocAsync to use memory asynchronously freed
     * in another streams as long as a stream ordering dependency
     * of the allocating stream on the free action exists.
     * Musa events and null stream interactions can create the required
     * stream ordered dependencies. (default enabled)
     */
    musaMemPoolReuseFollowEventDependencies   = 0x1,

    /**
     * (value type = int)
     * Allow reuse of already completed frees when there is no dependency
     * between the free and allocation. (default enabled)
     */
    musaMemPoolReuseAllowOpportunistic        = 0x2,

    /**
     * (value type = int)
     * Allow muMemAllocAsync to insert new stream dependencies
     * in order to establish the stream ordering required to reuse
     * a piece of memory released by cuFreeAsync (default enabled).
     */
    musaMemPoolReuseAllowInternalDependencies = 0x3,


    /**
     * (value type = muuint64_t)
     * Amount of reserved memory in bytes to hold onto before trying
     * to release memory back to the OS. When more than the release
     * threshold bytes of memory are held by the memory pool, the
     * allocator will try to release memory back to the OS on the
     * next call to stream, event or context synchronize. (default 0)
     */
    musaMemPoolAttrReleaseThreshold           = 0x4,

    /**
     * (value type = muuint64_t)
     * Amount of backing memory currently allocated for the mempool.
     */
    musaMemPoolAttrReservedMemCurrent         = 0x5,

    /**
     * (value type = muuint64_t)
     * High watermark of backing memory allocated for the mempool since the
     * last time it was reset. High watermark can only be reset to zero.
     */
    musaMemPoolAttrReservedMemHigh            = 0x6,

    /**
     * (value type = muuint64_t)
     * Amount of memory from the pool that is currently in use by the application.
     */
    musaMemPoolAttrUsedMemCurrent             = 0x7,

    /**
     * (value type = muuint64_t)
     * High watermark of the amount of memory from the pool that was in use by the application since
     * the last time it was reset. High watermark can only be reset to zero.
     */
    musaMemPoolAttrUsedMemHigh                = 0x8
};

/**
 * Specifies the type of location 
 */
enum __device_builtin__ musaMemLocationType {
    musaMemLocationTypeInvalid = 0,
    musaMemLocationTypeDevice = 1  /**< Location is a device location, thus id is a device ordinal */
};

/**
 * Specifies a memory location.
 *
 * To specify a gpu, set type = ::musaMemLocationTypeDevice and set id = the gpu's device ordinal.
 */
struct __device_builtin__ musaMemLocation {
    enum musaMemLocationType type;  /**< Specifies the location type, which modifies the meaning of id. */
    int id;                         /**< identifier for a given this location's ::MUmemLocationType. */
};

/**
 * Specifies the memory protection flags for mapping.
 */
enum __device_builtin__ musaMemAccessFlags {
    musaMemAccessFlagsProtNone      = 0,  /**< Default, make the address range not accessible */
    musaMemAccessFlagsProtRead      = 1,  /**< Make the address range read accessible */
    musaMemAccessFlagsProtReadWrite = 3   /**< Make the address range read-write accessible */
};

/**
 * Memory access descriptor
 */
struct __device_builtin__ musaMemAccessDesc {
    struct musaMemLocation  location; /**< Location on which the request is to change it's accessibility */
    enum musaMemAccessFlags flags;    /**< ::CUmemProt accessibility flags to set on the request */
};

/**
 * Defines the allocation types available
 */
enum __device_builtin__ musaMemAllocationType {
    musaMemAllocationTypeInvalid = 0x0,
    /** This allocation type is 'pinned', i.e. cannot migrate from its current
      * location while the application is actively using it
      */
    musaMemAllocationTypePinned  = 0x1,
    musaMemAllocationTypeMax     = 0x7FFFFFFF 
};

/**
 * Flags for specifying particular handle types
 */
enum __device_builtin__ musaMemAllocationHandleType {
    musaMemHandleTypeNone                    = 0x0,  /**< Does not allow any export mechanism. > */
    musaMemHandleTypePosixFileDescriptor     = 0x1,  /**< Allows a file descriptor to be used for exporting. Permitted only on POSIX systems. (int) */
    musaMemHandleTypeWin32                   = 0x2,  /**< Allows a Win32 NT handle to be used for exporting. (HANDLE) */
    musaMemHandleTypeWin32Kmt                = 0x4   /**< Allows a Win32 KMT handle to be used for exporting. (D3DKMT_HANDLE) */
};

/**
 * Specifies the properties of allocations made from the pool.
 */
struct __device_builtin__ musaMemPoolProps {
    enum musaMemAllocationType         allocType;   /**< Allocation type. Currently must be specified as musaMemAllocationTypePinned */
    enum musaMemAllocationHandleType   handleTypes; /**< Handle types that will be supported by allocations from the pool. */
    struct musaMemLocation             location;    /**< Location allocations should reside. */
    /**
     * Windows-specific LPSECURITYATTRIBUTES required when
     * ::musaMemHandleTypeWin32 is specified.  This security attribute defines
     * the scope of which exported allocations may be tranferred to other
     * processes.  In all other cases, this field is required to be zero.
     */
    void                              *win32SecurityAttributes;
    unsigned char                      reserved[64]; /**< reserved for future use, must be 0 */
};

/**
 * Opaque data for exporting a pool allocation
 */
struct __device_builtin__ musaMemPoolPtrExportData {
    unsigned char reserved[64];
};

/**
 * Memory allocation node parameters
 */
struct __device_builtin__ musaMemAllocNodeParams {
    /**
    * in: location where the allocation should reside (specified in ::location).
    * ::handleTypes must be ::musaMemHandleTypeNone. IPC is not supported.
    */
    struct musaMemPoolProps         poolProps;       /**< in: array of memory access descriptors. Used to describe peer GPU access */
    const struct musaMemAccessDesc *accessDescs;     /**< in: number of memory access descriptors.  Must not exceed the number of GPUs. */
    size_t                          accessDescCount; /**< in: Number of `accessDescs`s */
    size_t                          bytesize;        /**< in: size in bytes of the requested allocation */
    void                           *dptr;            /**< out: address of the allocation returned by MUSA */
};

/**
 * Graph memory attributes
 */
enum __device_builtin__ musaGraphMemAttributeType {
    /**
     * (value type = muuint64_t)
     * Amount of memory, in bytes, currently associated with graphs.
     */
    musaGraphMemAttrUsedMemCurrent = 0x1,

    /**
     * (value type = muuint64_t)
     * High watermark of memory, in bytes, associated with graphs since the
     * last time it was reset.  High watermark can only be reset to zero.
     */
    musaGraphMemAttrUsedMemHigh = 0x2,

    /**
     * (value type = muuint64_t)
     * Amount of memory, in bytes, currently allocated for use by
     * the MUSA graphs asynchronous allocator.
     */
    musaGraphMemAttrReservedMemCurrent = 0x3,

    /**
     * (value type = muuint64_t)
     * High watermark of memory, in bytes, currently allocated for use by
     * the MUSA graphs asynchronous allocator.
     */
    musaGraphMemAttrReservedMemHigh = 0x4
};

/**
 * MUSA device P2P attributes
 */

enum __device_builtin__ musaDeviceP2PAttr {
    musaDevP2PAttrPerformanceRank              = 1, /**< A relative value indicating the performance of the link between two devices */
    musaDevP2PAttrAccessSupported              = 2, /**< Peer access is enabled */
    musaDevP2PAttrNativeAtomicSupported        = 3, /**< Native atomic operation over the link supported */
    musaDevP2PAttrMusaArrayAccessSupported     = 4  /**< Accessing MUSA arrays over the link supported */
};

/**
 * MUSA UUID types
 */
#ifndef MU_UUID_HAS_BEEN_DEFINED
#define MU_UUID_HAS_BEEN_DEFINED
struct __device_builtin__ MUuuid_st {     /**< MUSA definition of UUID */
    char bytes[16];
};
typedef __device_builtin__ struct MUuuid_st MUuuid;
#endif
typedef __device_builtin__ struct MUuuid_st musaUUID_t;

/**
 * MUSA device properties
 */
struct __device_builtin__ musaDeviceProp
{
    char         name[256];                  /**< ASCII string identifying device */
    musaUUID_t   uuid;                       /**< 16-byte unique identifier */
    char         luid[8];                    /**< 8-byte locally unique identifier. Value is undefined on TCC and non-Windows platforms */
    unsigned int luidDeviceNodeMask;         /**< LUID device node mask. Value is undefined on TCC and non-Windows platforms */
    size_t       totalGlobalMem;             /**< Global memory available on device in bytes */
    size_t       sharedMemPerBlock;          /**< Shared memory available per block in bytes */
    int          regsPerBlock;               /**< 32-bit registers available per block */
    int          warpSize;                   /**< Warp size in threads */
    size_t       memPitch;                   /**< Maximum pitch in bytes allowed by memory copies */
    int          maxThreadsPerBlock;         /**< Maximum number of threads per block */
    int          maxThreadsDim[3];           /**< Maximum size of each dimension of a block */
    int          maxGridSize[3];             /**< Maximum size of each dimension of a grid */
    int          clockRate;                  /**< Clock frequency in kilohertz */
    size_t       totalConstMem;              /**< Constant memory available on device in bytes */
    int          major;                      /**< Major compute capability */
    int          minor;                      /**< Minor compute capability */
    size_t       textureAlignment;           /**< Alignment requirement for textures */
    size_t       texturePitchAlignment;      /**< Pitch alignment requirement for texture references bound to pitched memory */
    int          deviceOverlap;              /**< Device can concurrently copy memory and execute a kernel. Deprecated. Use instead asyncEngineCount. */
    int          multiProcessorCount;        /**< Number of multiprocessors on device */
    int          kernelExecTimeoutEnabled;   /**< Specified whether there is a run time limit on kernels */
    int          integrated;                 /**< Device is integrated as opposed to discrete */
    int          canMapHostMemory;           /**< Device can map host memory with musaHostAlloc/musaHostGetDevicePointer */
    int          computeMode;                /**< Compute mode (See ::musaComputeMode) */
    int          maxTexture1D;               /**< Maximum 1D texture size */
    int          maxTexture1DMipmap;         /**< Maximum 1D mipmapped texture size */
    int          maxTexture1DLinear;         /**< Deprecated, do not use. Use musaDeviceGetTexture1DLinearMaxWidth() or muDeviceGetTexture1DLinearMaxWidth() instead. */
    int          maxTexture2D[2];            /**< Maximum 2D texture dimensions */
    int          maxTexture2DMipmap[2];      /**< Maximum 2D mipmapped texture dimensions */
    int          maxTexture2DLinear[3];      /**< Maximum dimensions (width, height, pitch) for 2D textures bound to pitched memory */
    int          maxTexture2DGather[2];      /**< Maximum 2D texture dimensions if texture gather operations have to be performed */
    int          maxTexture3D[3];            /**< Maximum 3D texture dimensions */
    int          maxTexture3DAlt[3];         /**< Maximum alternate 3D texture dimensions */
    int          maxTextureCubemap;          /**< Maximum Cubemap texture dimensions */
    int          maxTexture1DLayered[2];     /**< Maximum 1D layered texture dimensions */
    int          maxTexture2DLayered[3];     /**< Maximum 2D layered texture dimensions */
    int          maxTextureCubemapLayered[2];/**< Maximum Cubemap layered texture dimensions */
    int          maxSurface1D;               /**< Maximum 1D surface size */
    int          maxSurface2D[2];            /**< Maximum 2D surface dimensions */
    int          maxSurface3D[3];            /**< Maximum 3D surface dimensions */
    int          maxSurface1DLayered[2];     /**< Maximum 1D layered surface dimensions */
    int          maxSurface2DLayered[3];     /**< Maximum 2D layered surface dimensions */
    int          maxSurfaceCubemap;          /**< Maximum Cubemap surface dimensions */
    int          maxSurfaceCubemapLayered[2];/**< Maximum Cubemap layered surface dimensions */
    size_t       surfaceAlignment;           /**< Alignment requirements for surfaces */
    int          concurrentKernels;          /**< Device can possibly execute multiple kernels concurrently */
    int          ECCEnabled;                 /**< Device has ECC support enabled */
    int          pciBusID;                   /**< PCI bus ID of the device */
    int          pciDeviceID;                /**< PCI device ID of the device */
    int          pciDomainID;                /**< PCI domain ID of the device */
    int          tccDriver;                  /**< 1 if device is a Tesla device using TCC driver, 0 otherwise */
    int          asyncEngineCount;           /**< Number of asynchronous engines */
    int          unifiedAddressing;          /**< Device shares a unified address space with the host */
    int          memoryClockRate;            /**< Peak memory clock frequency in kilohertz */
    int          memoryBusWidth;             /**< Global memory bus width in bits */
    int          l2CacheSize;                /**< Size of L2 cache in bytes */
    int          persistingL2CacheMaxSize;   /**< Device's maximum l2 persisting lines capacity setting in bytes */
    int          maxThreadsPerMultiProcessor;/**< Maximum resident threads per multiprocessor */
    int          streamPrioritiesSupported;  /**< Device supports stream priorities */
    int          globalL1CacheSupported;     /**< Device supports caching globals in L1 */
    int          localL1CacheSupported;      /**< Device supports caching locals in L1 */
    size_t       sharedMemPerMultiprocessor; /**< Shared memory available per multiprocessor in bytes */
    int          regsPerMultiprocessor;      /**< 32-bit registers available per multiprocessor */
    int          managedMemory;              /**< Device supports allocating managed memory on this system */
    int          isMultiGpuBoard;            /**< Device is on a multi-GPU board */
    int          multiGpuBoardGroupID;       /**< Unique identifier for a group of devices on the same multi-GPU board */
    int          hostNativeAtomicSupported;  /**< Link between the device and the host supports native atomic operations */
    int          singleToDoublePrecisionPerfRatio; /**< Ratio of single precision performance (in floating-point operations per second) to double precision performance */
    int          pageableMemoryAccess;       /**< Device supports coherently accessing pageable memory without calling musaHostRegister on it */
    int          concurrentManagedAccess;    /**< Device can coherently access managed memory concurrently with the CPU */
    int          computePreemptionSupported; /**< Device supports Compute Preemption */
    int          canUseHostPointerForRegisteredMem; /**< Device can access host registered memory at the same virtual address as the CPU */
    int          cooperativeLaunch;          /**< Device supports launching cooperative kernels via ::musaLaunchCooperativeKernel */
    int          cooperativeMultiDeviceLaunch; /**< Deprecated, musaLaunchCooperativeKernelMultiDevice is deprecated. */
    size_t       sharedMemPerBlockOptin;     /**< Per device maximum shared memory per block usable by special opt in */
    int          pageableMemoryAccessUsesHostPageTables; /**< Device accesses pageable memory via the host's page tables */
    int          directManagedMemAccessFromHost; /**< Host can directly access managed memory on the device without migration. */
    int          maxBlocksPerMultiProcessor; /**< Maximum number of resident blocks per multiprocessor */
    int          accessPolicyMaxWindowSize;  /**< The maximum value of ::musaAccessPolicyWindow::num_bytes. */
    size_t       reservedSharedMemPerBlock;  /**< Shared memory reserved by MUSA driver per block in bytes */
};

#define musaDevicePropDontCare                                 \
        {                                                      \
          {'\0'},    /* char         name[256];               */ \
          {{0}},     /* musaUUID_t   uuid;                    */ \
          {'\0'},    /* char         luid[8];                 */ \
          0,         /* unsigned int luidDeviceNodeMask       */ \
          0,         /* size_t       totalGlobalMem;          */ \
          0,         /* size_t       sharedMemPerBlock;       */ \
          0,         /* int          regsPerBlock;            */ \
          0,         /* int          warpSize;                */ \
          0,         /* size_t       memPitch;                */ \
          0,         /* int          maxThreadsPerBlock;      */ \
          {0, 0, 0}, /* int          maxThreadsDim[3];        */ \
          {0, 0, 0}, /* int          maxGridSize[3];          */ \
          0,         /* int          clockRate;               */ \
          0,         /* size_t       totalConstMem;           */ \
          -1,        /* int          major;                   */ \
          -1,        /* int          minor;                   */ \
          0,         /* size_t       textureAlignment;        */ \
          0,         /* size_t       texturePitchAlignment    */ \
          -1,        /* int          deviceOverlap;           */ \
          0,         /* int          multiProcessorCount;     */ \
          0,         /* int          kernelExecTimeoutEnabled */ \
          0,         /* int          integrated               */ \
          0,         /* int          canMapHostMemory         */ \
          0,         /* int          computeMode              */ \
          0,         /* int          maxTexture1D             */ \
          0,         /* int          maxTexture1DMipmap       */ \
          0,         /* int          maxTexture1DLinear       */ \
          {0, 0},    /* int          maxTexture2D[2]          */ \
          {0, 0},    /* int          maxTexture2DMipmap[2]    */ \
          {0, 0, 0}, /* int          maxTexture2DLinear[3]    */ \
          {0, 0},    /* int          maxTexture2DGather[2]    */ \
          {0, 0, 0}, /* int          maxTexture3D[3]          */ \
          {0, 0, 0}, /* int          maxTexture3DAlt[3]       */ \
          0,         /* int          maxTextureCubemap        */ \
          {0, 0},    /* int          maxTexture1DLayered[2]   */ \
          {0, 0, 0}, /* int          maxTexture2DLayered[3]   */ \
          {0, 0},    /* int          maxTextureCubemapLayered[2] */ \
          0,         /* int          maxSurface1D             */ \
          {0, 0},    /* int          maxSurface2D[2]          */ \
          {0, 0, 0}, /* int          maxSurface3D[3]          */ \
          {0, 0},    /* int          maxSurface1DLayered[2]   */ \
          {0, 0, 0}, /* int          maxSurface2DLayered[3]   */ \
          0,         /* int          maxSurfaceCubemap        */ \
          {0, 0},    /* int          maxSurfaceCubemapLayered[2] */ \
          0,         /* size_t       surfaceAlignment         */ \
          0,         /* int          concurrentKernels        */ \
          0,         /* int          ECCEnabled               */ \
          0,         /* int          pciBusID                 */ \
          0,         /* int          pciDeviceID              */ \
          0,         /* int          pciDomainID              */ \
          0,         /* int          tccDriver                */ \
          0,         /* int          asyncEngineCount         */ \
          0,         /* int          unifiedAddressing        */ \
          0,         /* int          memoryClockRate          */ \
          0,         /* int          memoryBusWidth           */ \
          0,         /* int          l2CacheSize              */ \
          0,         /* int          persistingL2CacheMaxSize   */ \
          0,         /* int          maxThreadsPerMultiProcessor */ \
          0,         /* int          streamPrioritiesSupported */ \
          0,         /* int          globalL1CacheSupported   */ \
          0,         /* int          localL1CacheSupported    */ \
          0,         /* size_t       sharedMemPerMultiprocessor; */ \
          0,         /* int          regsPerMultiprocessor;   */ \
          0,         /* int          managedMemory            */ \
          0,         /* int          isMultiGpuBoard          */ \
          0,         /* int          multiGpuBoardGroupID     */ \
          0,         /* int          hostNativeAtomicSupported */ \
          0,         /* int          singleToDoublePrecisionPerfRatio */ \
          0,         /* int          pageableMemoryAccess     */ \
          0,         /* int          concurrentManagedAccess  */ \
          0,         /* int          computePreemptionSupported */ \
          0,         /* int          canUseHostPointerForRegisteredMem */ \
          0,         /* int          cooperativeLaunch */ \
          0,         /* int          cooperativeMultiDeviceLaunch */ \
          0,         /* size_t       sharedMemPerBlockOptin */ \
          0,         /* int          pageableMemoryAccessUsesHostPageTables */ \
          0,         /* int          directManagedMemAccessFromHost */ \
          0,         /* int          accessPolicyMaxWindowSize */ \
          0,         /* size_t       reservedSharedMemPerBlock */ \
        } /**< Empty device properties */

/**
 * MUSA IPC Handle Size
 */
#define MUSA_IPC_HANDLE_SIZE 64

/**
 * MUSA IPC event handle
 */
typedef __device_builtin__ struct __device_builtin__ musaIpcEventHandle_st
{
    char reserved[MUSA_IPC_HANDLE_SIZE];
}musaIpcEventHandle_t;

/**
 * MUSA IPC memory handle
 */
typedef __device_builtin__ struct __device_builtin__ musaIpcMemHandle_st
{
    char reserved[MUSA_IPC_HANDLE_SIZE];
}musaIpcMemHandle_t;

/**
 * External memory handle types
 */
enum __device_builtin__ musaExternalMemoryHandleType {
    /**
     * Handle is an opaque file descriptor
     */
    musaExternalMemoryHandleTypeOpaqueFd         = 1,
    /**
     * Handle is an opaque shared NT handle
     */
    musaExternalMemoryHandleTypeOpaqueWin32      = 2,
    /**
     * Handle is an opaque, globally shared handle
     */
    musaExternalMemoryHandleTypeOpaqueWin32Kmt   = 3,
    /**
     * Handle is a D3D12 heap object
     */
    musaExternalMemoryHandleTypeD3D12Heap        = 4,
    /**
     * Handle is a D3D12 committed resource
     */
    musaExternalMemoryHandleTypeD3D12Resource    = 5,
    /**
    *  Handle is a shared NT handle to a D3D11 resource
    */
    musaExternalMemoryHandleTypeD3D11Resource    = 6,
    /**
    *  Handle is a globally shared handle to a D3D11 resource
    */
    musaExternalMemoryHandleTypeD3D11ResourceKmt = 7,
    /**
    *  Handle is an NvSciBuf object
    */
    musaExternalMemoryHandleTypeMtSciBuf         = 8
};

/**
 * Indicates that the external memory object is a dedicated resource
 */
#define musaExternalMemoryDedicated   0x1

/** When the /p flags parameter of ::musaExternalSemaphoreSignalParams
 * contains this flag, it indicates that signaling an external semaphore object
 * should skip performing appropriate memory synchronization operations over all
 * the external memory objects that are imported as ::musaExternalMemoryHandleTypeMtSciBuf,
 * which otherwise are performed by default to ensure data coherency with other
 * importers of the same NvSciBuf memory objects.
 */
#define musaExternalSemaphoreSignalSkipMtSciBufMemSync     0x01

/** When the /p flags parameter of ::musaExternalSemaphoreWaitParams
 * contains this flag, it indicates that waiting an external semaphore object
 * should skip performing appropriate memory synchronization operations over all
 * the external memory objects that are imported as ::musaExternalMemoryHandleTypeMtSciBuf,
 * which otherwise are performed by default to ensure data coherency with other
 * importers of the same NvSciBuf memory objects.
 */
#define musaExternalSemaphoreWaitSkipMtSciBufMemSync       0x02

/**
 * When /p flags of ::musaDeviceGetMtSciSyncAttributes is set to this,
 * it indicates that application need signaler specific NvSciSyncAttr
 * to be filled by ::musaDeviceGetMtSciSyncAttributes.
 */
#define musaMtSciSyncAttrSignal       0x1

/**
 * When /p flags of ::musaDeviceGetMtSciSyncAttributes is set to this,
 * it indicates that application need waiter specific NvSciSyncAttr
 * to be filled by ::musaDeviceGetMtSciSyncAttributes.
 */
#define musaMtSciSyncAttrWait         0x2

/**
 * External memory handle descriptor
 */
struct __device_builtin__ musaExternalMemoryHandleDesc {
    /**
     * Type of the handle
     */
    enum musaExternalMemoryHandleType type;
    union {
        /**
         * File descriptor referencing the memory object. Valid
         * when type is
         * ::musaExternalMemoryHandleTypeOpaqueFd
         */
        int fd;
        /**
         * Win32 handle referencing the semaphore object. Valid when
         * type is one of the following:
         * - ::musaExternalMemoryHandleTypeOpaqueWin32
         * - ::musaExternalMemoryHandleTypeOpaqueWin32Kmt
         * - ::musaExternalMemoryHandleTypeD3D12Heap 
         * - ::musaExternalMemoryHandleTypeD3D12Resource
		 * - ::musaExternalMemoryHandleTypeD3D11Resource
		 * - ::musaExternalMemoryHandleTypeD3D11ResourceKmt
         * Exactly one of 'handle' and 'name' must be non-NULL. If
         * type is one of the following: 
         * ::musaExternalMemoryHandleTypeOpaqueWin32Kmt
         * ::musaExternalMemoryHandleTypeD3D11ResourceKmt
         * then 'name' must be NULL.
         */
        struct {
            /**
             * Valid NT handle. Must be NULL if 'name' is non-NULL
             */
            void *handle;
            /**
             * Name of a valid memory object.
             * Must be NULL if 'handle' is non-NULL.
             */
            const void *name;
        } win32;
        /**
         * A handle representing NvSciBuf Object. Valid when type
         * is ::musaExternalMemoryHandleTypeMtSciBuf
         */
        const void *mtSciBufObject;
    } handle;
    /**
     * Size of the memory allocation
     */
    unsigned long long size;
    /**
     * Flags must either be zero or ::musaExternalMemoryDedicated
     */
    unsigned int flags;
};

/**
 * External memory buffer descriptor
 */
struct __device_builtin__ musaExternalMemoryBufferDesc {
    /**
     * Offset into the memory object where the buffer's base is
     */
    unsigned long long offset;
    /**
     * Size of the buffer
     */
    unsigned long long size;
    /**
     * Flags reserved for future use. Must be zero.
     */
    unsigned int flags;
};
 
/**
 * External memory mipmap descriptor
 */
struct __device_builtin__ musaExternalMemoryMipmappedArrayDesc {
    /**
     * Offset into the memory object where the base level of the
     * mipmap chain is.
     */
    unsigned long long offset;
    /**
     * Format of base level of the mipmap chain
     */
    struct musaChannelFormatDesc formatDesc;
    /**
     * Dimensions of base level of the mipmap chain
     */
    struct musaExtent extent;
    /**
     * Flags associated with MUSA mipmapped arrays.
     * See ::musaMallocMipmappedArray
     */
    unsigned int flags;
    /**
     * Total number of levels in the mipmap chain
     */
    unsigned int numLevels;
};
 
/**
 * External semaphore handle types
 */
enum __device_builtin__ musaExternalSemaphoreHandleType {
    /**
     * Handle is an opaque file descriptor
     */
    musaExternalSemaphoreHandleTypeOpaqueFd       = 1,
    /**
     * Handle is an opaque shared NT handle
     */
    musaExternalSemaphoreHandleTypeOpaqueWin32    = 2,
    /**
     * Handle is an opaque, globally shared handle
     */
    musaExternalSemaphoreHandleTypeOpaqueWin32Kmt = 3,
    /**
     * Handle is a shared NT handle referencing a D3D12 fence object
     */
    musaExternalSemaphoreHandleTypeD3D12Fence     = 4,
    /**
     * Handle is a shared NT handle referencing a D3D11 fence object
     */
    musaExternalSemaphoreHandleTypeD3D11Fence     = 5,
    /**
     * Opaque handle to NvSciSync Object
     */
     musaExternalSemaphoreHandleTypeMtSciSync     = 6,
    /**
     * Handle is a shared NT handle referencing a D3D11 keyed mutex object
     */
    musaExternalSemaphoreHandleTypeKeyedMutex     = 7,
    /**
     * Handle is a shared KMT handle referencing a D3D11 keyed mutex object
     */
    musaExternalSemaphoreHandleTypeKeyedMutexKmt  = 8,
    /**
     * Handle is an opaque handle file descriptor referencing a timeline semaphore
     */
    musaExternalSemaphoreHandleTypeTimelineSemaphoreFd  = 9,
    /**
     * Handle is an opaque handle file descriptor referencing a timeline semaphore
     */
    musaExternalSemaphoreHandleTypeTimelineSemaphoreWin32  = 10
};

/**
 * External semaphore handle descriptor
 */
struct __device_builtin__ musaExternalSemaphoreHandleDesc {
    /**
     * Type of the handle
     */
    enum musaExternalSemaphoreHandleType type;
    union {
        /**
         * File descriptor referencing the semaphore object. Valid when
         * type is one of the following:
         * - ::musaExternalSemaphoreHandleTypeOpaqueFd
         * - ::musaExternalSemaphoreHandleTypeTimelineSemaphoreFd
         */
        int fd;
        /**
         * Win32 handle referencing the semaphore object. Valid when
         * type is one of the following:
         * - ::musaExternalSemaphoreHandleTypeOpaqueWin32
         * - ::musaExternalSemaphoreHandleTypeOpaqueWin32Kmt
         * - ::musaExternalSemaphoreHandleTypeD3D12Fence
         * - ::musaExternalSemaphoreHandleTypeD3D11Fence
         * - ::musaExternalSemaphoreHandleTypeKeyedMutex
         * - ::musaExternalSemaphoreHandleTypeTimelineSemaphoreWin32
         * Exactly one of 'handle' and 'name' must be non-NULL. If
         * type is one of the following:
         * ::musaExternalSemaphoreHandleTypeOpaqueWin32Kmt
         * ::musaExternalSemaphoreHandleTypeKeyedMutexKmt
         * then 'name' must be NULL.
         */
        struct {
            /**
             * Valid NT handle. Must be NULL if 'name' is non-NULL
             */
            void *handle;
            /**
             * Name of a valid synchronization primitive.
             * Must be NULL if 'handle' is non-NULL.
             */
            const void *name;
        } win32;
        /**
         * Valid NvSciSyncObj. Must be non NULL
         */
        const void* mtSciSyncObj;
    } handle;
    /**
     * Flags reserved for the future. Must be zero.
     */
    unsigned int flags;
};

#if defined(__MUSA_API_VERSION_INTERNAL)
/**
 * External semaphore signal parameters(deprecated)
 */
struct __device_builtin__ musaExternalSemaphoreSignalParams_v1 {
    struct {
        /**
         * Parameters for fence objects
         */
        struct {
            /**
             * Value of fence to be signaled
             */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::musaExternalSemaphoreHandleType
             * is of type ::musaExternalSemaphoreHandleTypeMtSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } mtSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /*
             * Value of key to release the mutex with
             */
            unsigned long long key;
        } keyedMutex;
    } params;
    /**
     * Only when ::musaExternalSemaphoreSignalParams is used to
     * signal a ::musaExternalSemaphore_t of type
     * ::musaExternalSemaphoreHandleTypeMtSciSync, the valid flag is 
     * ::musaExternalSemaphoreSignalSkipMtSciBufMemSync: which indicates
     * that while signaling the ::musaExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::musaExternalMemoryHandleTypeMtSciBuf.
     * For all other types of ::musaExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
};

/**
* External semaphore wait parameters(deprecated)
*/
struct __device_builtin__ musaExternalSemaphoreWaitParams_v1 {
    struct {
        /**
        * Parameters for fence objects
        */
        struct {
            /**
            * Value of fence to be waited on
            */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::musaExternalSemaphoreHandleType
             * is of type ::musaExternalSemaphoreHandleTypeMtSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } mtSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /**
             * Value of key to acquire the mutex with
             */
            unsigned long long key;
            /**
             * Timeout in milliseconds to wait to acquire the mutex
             */
            unsigned int timeoutMs;
        } keyedMutex;
    } params;
    /**
     * Only when ::musaExternalSemaphoreSignalParams is used to
     * signal a ::musaExternalSemaphore_t of type
     * ::musaExternalSemaphoreHandleTypeMtSciSync, the valid flag is 
     * ::musaExternalSemaphoreSignalSkipMtSciBufMemSync: which indicates
     * that while waiting for the ::musaExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::musaExternalMemoryHandleTypeMtSciBuf.
     * For all other types of ::musaExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
};
#endif

/**
 * External semaphore signal parameters, compatible with driver type
 */
struct __device_builtin__ musaExternalSemaphoreSignalParams{
    struct {
        /**
         * Parameters for fence objects
         */
        struct {
            /**
             * Value of fence to be signaled
             */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::musaExternalSemaphoreHandleType
             * is of type ::musaExternalSemaphoreHandleTypeMtSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } mtSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /*
             * Value of key to release the mutex with
             */
            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;
    /**
     * Only when ::musaExternalSemaphoreSignalParams is used to
     * signal a ::musaExternalSemaphore_t of type
     * ::musaExternalSemaphoreHandleTypeMtSciSync, the valid flag is 
     * ::musaExternalSemaphoreSignalSkipMtSciBufMemSync: which indicates
     * that while signaling the ::musaExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::musaExternalMemoryHandleTypeMtSciBuf.
     * For all other types of ::musaExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
    unsigned int reserved[16];
};

/**
 * External semaphore wait parameters, compatible with driver type
 */
struct __device_builtin__ musaExternalSemaphoreWaitParams {
    struct {
        /**
        * Parameters for fence objects
        */
        struct {
            /**
            * Value of fence to be waited on
            */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::musaExternalSemaphoreHandleType
             * is of type ::musaExternalSemaphoreHandleTypeMtSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } mtSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /**
             * Value of key to acquire the mutex with
             */
            unsigned long long key;
            /**
             * Timeout in milliseconds to wait to acquire the mutex
             */
            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;
    /**
     * Only when ::musaExternalSemaphoreSignalParams is used to
     * signal a ::musaExternalSemaphore_t of type
     * ::musaExternalSemaphoreHandleTypeMtSciSync, the valid flag is 
     * ::musaExternalSemaphoreSignalSkipMtSciBufMemSync: which indicates
     * that while waiting for the ::musaExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::musaExternalMemoryHandleTypeMtSciBuf.
     * For all other types of ::musaExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
    unsigned int reserved[16];
};


/*******************************************************************************
*                                                                              *
*  SHORTHAND TYPE DEFINITION USED BY RUNTIME API                               *
*                                                                              *
*******************************************************************************/

/**
 * MUSA Error types
 */
typedef __device_builtin__ enum musaError musaError_t;

/**
 * MUSA stream
 */
typedef __device_builtin__ struct MUstream_st *musaStream_t;

/**
 * MUSA event types
 */
typedef __device_builtin__ struct MUevent_st *musaEvent_t;

/**
 * MUSA graphics resource types
 */
typedef __device_builtin__ struct musaGraphicsResource *musaGraphicsResource_t;

/**
 * MUSA output file modes
 */
typedef __device_builtin__ enum musaOutputMode musaOutputMode_t;

/**
 * MUSA external memory
 */
typedef __device_builtin__ struct MUexternalMemory_st *musaExternalMemory_t;

/**
 * MUSA external semaphore
 */
typedef __device_builtin__ struct MUexternalSemaphore_st *musaExternalSemaphore_t;

/**
 * MUSA graph
 */
typedef __device_builtin__ struct MUgraph_st *musaGraph_t;

/**
 * MUSA graph node.
 */
typedef __device_builtin__ struct MUgraphNode_st *musaGraphNode_t;

/**
 * MUSA user object for graphs
 */
typedef __device_builtin__ struct MUuserObject_st *musaUserObject_t;

/**
 * MUSA function
 */
typedef __device_builtin__ struct MUfunc_st *musaFunction_t;

/**
 * MUSA memory pool
 */
typedef __device_builtin__ struct MUmemPoolHandle_st *musaMemPool_t;

/**
 * MUSA cooperative group scope
 */
enum __device_builtin__ musaCGScope {
    musaCGScopeInvalid   = 0, /**< Invalid cooperative group scope */
    musaCGScopeGrid      = 1, /**< Scope represented by a grid_group */
    musaCGScopeMultiGrid = 2  /**< Scope represented by a multi_grid_group */
};

/**
 * MUSA launch parameters
 */
struct __device_builtin__ musaLaunchParams
{
    void *func;          /**< Device function symbol */
    dim3 gridDim;        /**< Grid dimentions */
    dim3 blockDim;       /**< Block dimentions */
    void **args;         /**< Arguments */
    size_t sharedMem;    /**< Shared memory */
    musaStream_t stream; /**< Stream identifier */
};

/**
 * MUSA GPU kernel node parameters
 */
struct __device_builtin__ musaKernelNodeParams {
    void* func;                     /**< Kernel to launch */
    dim3 gridDim;                   /**< Grid dimensions */
    dim3 blockDim;                  /**< Block dimensions */
    unsigned int sharedMemBytes;    /**< Dynamic shared-memory size per thread block in bytes */
    void **kernelParams;            /**< Array of pointers to individual kernel arguments*/
    void **extra;                   /**< Pointer to kernel arguments in the "extra" format */
};

/**
 * External semaphore signal node parameters
 */
struct __device_builtin__ musaExternalSemaphoreSignalNodeParams {
    musaExternalSemaphore_t* extSemArray;                        /**< Array of external semaphore handles. */
    const struct musaExternalSemaphoreSignalParams* paramsArray; /**< Array of external semaphore signal parameters. */
    unsigned int numExtSems;                                     /**< Number of handles and parameters supplied in extSemArray and paramsArray. */
};

/**
 * External semaphore wait node parameters
 */
struct __device_builtin__ musaExternalSemaphoreWaitNodeParams {
    musaExternalSemaphore_t* extSemArray;                      /**< Array of external semaphore handles. */
    const struct musaExternalSemaphoreWaitParams* paramsArray; /**< Array of external semaphore wait parameters. */
    unsigned int numExtSems;                                   /**< Number of handles and parameters supplied in extSemArray and paramsArray. */
};

/**
* MUSA Graph node types
*/
enum __device_builtin__ musaGraphNodeType {
    musaGraphNodeTypeKernel      = 0x00, /**< GPU kernel node */
    musaGraphNodeTypeMemcpy      = 0x01, /**< Memcpy node */
    musaGraphNodeTypeMemset      = 0x02, /**< Memset node */
    musaGraphNodeTypeHost        = 0x03, /**< Host (executable) node */
    musaGraphNodeTypeGraph       = 0x04, /**< Node which executes an embedded graph */
    musaGraphNodeTypeEmpty       = 0x05, /**< Empty (no-op) node */
    musaGraphNodeTypeWaitEvent   = 0x06, /**< External event wait node */
    musaGraphNodeTypeEventRecord = 0x07, /**< External event record node */
    musaGraphNodeTypeExtSemaphoreSignal = 0x08, /**< External semaphore signal node */
    musaGraphNodeTypeExtSemaphoreWait = 0x09, /**< External semaphore wait node */
    musaGraphNodeTypeMemAlloc    = 0x0a, /**< Memory allocation node */
    musaGraphNodeTypeMemFree     = 0x0b, /**< Memory free node */
    musaGraphNodeTypeCount
};

/**
 * MUSA executable (launchable) graph
 */
typedef struct MUgraphExec_st* musaGraphExec_t;

/**
* MUSA Graph Update error types
*/
enum __device_builtin__ musaGraphExecUpdateResult {
    musaGraphExecUpdateSuccess                = 0x0, /**< The update succeeded */
    musaGraphExecUpdateError                  = 0x1, /**< The update failed for an unexpected reason which is described in the return value of the function */
    musaGraphExecUpdateErrorTopologyChanged   = 0x2, /**< The update failed because the topology changed */
    musaGraphExecUpdateErrorNodeTypeChanged   = 0x3, /**< The update failed because a node type changed */
    musaGraphExecUpdateErrorFunctionChanged   = 0x4, /**< The update failed because the function of a kernel node changed (MUSA driver < 11.2) */
    musaGraphExecUpdateErrorParametersChanged = 0x5, /**< The update failed because the parameters changed in a way that is not supported */
    musaGraphExecUpdateErrorNotSupported      = 0x6, /**< The update failed because something about the node is not supported */
    musaGraphExecUpdateErrorUnsupportedFunctionChange = 0x7 /**< The update failed because the function of a kernel node changed in an unsupported way */
};

/**
 * Flags to specify search options to be used with ::musaGetDriverEntryPoint
 * For more details see ::muGetProcAddress
 */ 
enum __device_builtin__ musaGetDriverEntryPointFlags {
    musaEnableDefault                = 0x0, /**< Default search mode for driver symbols. */
    musaEnableLegacyStream           = 0x1, /**< Search for legacy versions of driver symbols. */
    musaEnablePerThreadDefaultStream = 0x2  /**< Search for per-thread versions of driver symbols. */
};

/**
 * MUSA Graph debug write options
 */
enum __device_builtin__ musaGraphDebugDotFlags {
    musaGraphDebugDotFlagsVerbose                  = 1<<0,  /** Output all debug data as if every debug flag is enabled */
    musaGraphDebugDotFlagsKernelNodeParams         = 1<<2,  /** Adds musaKernelNodeParams to output */
    musaGraphDebugDotFlagsMemcpyNodeParams         = 1<<3,  /** Adds musaMemcpy3DParms to output */
    musaGraphDebugDotFlagsMemsetNodeParams         = 1<<4,  /** Adds musaMemsetParams to output */
    musaGraphDebugDotFlagsHostNodeParams           = 1<<5,  /** Adds musaHostNodeParams to output */
    musaGraphDebugDotFlagsEventNodeParams          = 1<<6,  /** Adds musaEvent_t handle from record and wait nodes to output */
    musaGraphDebugDotFlagsExtSemasSignalNodeParams = 1<<7,  /** Adds musaExternalSemaphoreSignalNodeParams values to output */
    musaGraphDebugDotFlagsExtSemasWaitNodeParams   = 1<<8,  /** Adds musaExternalSemaphoreWaitNodeParams to output */
    musaGraphDebugDotFlagsKernelNodeAttributes     = 1<<9,  /** Adds musaKernelNodeAttrID values to output */
    musaGraphDebugDotFlagsHandles                  = 1<<10  /** Adds node handles and every kernel function handle to output */
};

/**
 * Flags for instantiating a graph
 */
enum __device_builtin__ musaGraphInstantiateFlags {
    musaGraphInstantiateFlagAutoFreeOnLaunch = 1 /**< Automatically free memory allocated in a graph before relaunching. */
};

typedef __device_builtin__ enum musaLaunchMemSyncDomain {
    musaLaunchMemSyncDomainDefault = 0,
    musaLaunchMemSyncDomainRemote  = 1
} musaLaunchMemSyncDomain;

typedef __device_builtin__ struct musaLaunchMemSyncDomainMap_st {
    unsigned char default_;
    unsigned char remote;
} musaLaunchMemSyncDomainMap;

/**
 * Launch attributes enum; used as id field of ::musaLaunchAttribute
 */
typedef __device_builtin__ enum musaLaunchAttributeID {
    musaLaunchAttributeIgnore                = 0 /**< Ignored entry, for convenient composition */
  , musaLaunchAttributeAccessPolicyWindow    = 1 /**< Valid for streams, graph nodes, launches. */
  , musaLaunchAttributeCooperative           = 2 /**< Valid for graph nodes, launches. */
  , musaLaunchAttributeSynchronizationPolicy = 3 /**< Valid for streams. */
  , musaLaunchAttributeClusterDimension                  = 4 /**< Valid for graph nodes, launches. */
  , musaLaunchAttributeClusterSchedulingPolicyPreference = 5 /**< Valid for graph nodes, launches. */
  , musaLaunchAttributeProgrammaticStreamSerialization   = 6 /**< Valid for launches. Setting
                                                                  programmaticStreamSerializationAllowed to non-0
                                                                  signals that the kernel will use programmatic
                                                                  means to resolve its stream dependency, so that
                                                                  the MUSA runtime should opportunistically allow
                                                                  the grid's execution to overlap with the previous
                                                                  kernel in the stream, if that kernel requests the
                                                                  overlap. The dependent launches can choose to wait on
                                                                  the dependency using the programmatic sync
                                                                  (musaGridDependencySynchronize() or equivalent PTX
                                                                  instructions). */
  , musaLaunchAttributeProgrammaticEvent                 = 7 /**< Valid for launches. Event recorded through this
                                                                  launch attribute is guaranteed to only trigger after
                                                                  all block in the associated kernel trigger the event.
                                                                  A block can trigger the event programmatically in a
                                                                  future MUSA release. A trigger can also be inserted at
                                                                  the beginning of each block's execution if
                                                                  triggerAtBlockStart is set to non-0. The dependent
                                                                  launches can choose to wait on the dependency using
                                                                  the programmatic sync (musaGridDependencySynchronize()
                                                                  or equivalent PTX instructions). Note that dependents
                                                                  (including the CPU thread calling
                                                                  musaEventSynchronize()) are not guaranteed to observe
                                                                  the release precisely when it is released. For
                                                                  example, musaEventSynchronize() may only observe the
                                                                  event trigger long after the associated kernel has
                                                                  completed. This recording type is primarily meant for
                                                                  establishing programmatic dependency between device
                                                                  tasks. The event supplied must not be an interprocess
                                                                  or interop event. The event must disable timing (i.e.
                                                                  created with ::musaEventDisableTiming flag set). */
  , musaLaunchAttributePriority              = 8 /**< Valid for streams, graph nodes, launches. */
  , musaLaunchAttributeMemSyncDomainMap                  = 9
  , musaLaunchAttributeMemSyncDomain                    = 10
} musaLaunchAttributeID;

/**
 * Launch attributes union; used as value field of ::musaLaunchAttribute
 */
typedef __device_builtin__ union musaLaunchAttributeValue {
    char pad[64]; /* Pad to 64 bytes */
    struct musaAccessPolicyWindow accessPolicyWindow; /**< Attribute ::musaAccessPolicyWindow. */
    int cooperative; /**< Nonzero indicates a cooperative kernel (see ::musaLaunchCooperativeKernel). */
    enum musaSynchronizationPolicy syncPolicy; /**< ::musaSynchronizationPolicy for work queued up in this stream */
    struct {
        unsigned int x;
        unsigned int y;
        unsigned int z;
    } clusterDim; /**< Cluster dimensions for the kernel node. */
    enum musaClusterSchedulingPolicy clusterSchedulingPolicyPreference; /**< Cluster scheduling policy preference for the kernel node. */
    int programmaticStreamSerializationAllowed;
    struct {
        musaEvent_t event;
        int flags;
        int triggerAtBlockStart;
    } programmaticEvent;
    int priority; /**< Execution priority of the kernel. */
    musaLaunchMemSyncDomainMap memSyncDomainMap;
    musaLaunchMemSyncDomain memSyncDomain;
} musaLaunchAttributeValue;

/**
 * Launch attribute
 */
typedef __device_builtin__ struct musaLaunchAttribute_st {
    musaLaunchAttributeID id;
    char pad[8 - sizeof(musaLaunchAttributeID)];
    musaLaunchAttributeValue val;
} musaLaunchAttribute;

/**
 * MUSA extensible launch configuration
 */
typedef __device_builtin__ struct musaLaunchConfig_st {
    dim3 gridDim;               /**< Grid dimensions */
    dim3 blockDim;              /**< Block dimensions */
    size_t dynamicSmemBytes;    /**< Dynamic shared-memory size per thread block in bytes */
    musaStream_t stream;        /**< Stream identifier */
    musaLaunchAttribute *attrs; /**< nullable if numAttrs == 0 */
    unsigned int numAttrs;      /**< Number of attributes populated in attrs */
} musaLaunchConfig_t;

/** @} */
/** @} */ /* END MUSART_TYPES */

#if defined(__UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_DRIVER_TYPES_H__)
#undef __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#undef __UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_DRIVER_TYPES_H__
#endif

#undef __MUSA_DEPRECATED

#endif /* !__DRIVER_TYPES_H__ */
