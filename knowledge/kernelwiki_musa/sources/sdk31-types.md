---
id: sdk31-types
title: Installed MUSA 3.1.0 device and kernel resource structures
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
url: null
revision: MUSA SDK 3.1.0
snapshot: evidence/installed_sources/sdk/include/driver_types.h
sha256: afcc402382415b742c4e02edf6496b5cf8853ba95efac23376173ffc80662641
line_ranges:
- - 1540
  - 1570
- - 2083
  - 2090
- - 2094
  - 2096
---

Source revision: MUSA SDK 3.1.0. Origin: installed_vendor_source.

Lines 1540-1570:
```text
1540: struct __device_builtin__ musaFuncAttributes
1541: {
1542:    /**
1543:     * The size in bytes of statically-allocated shared memory per block
1544:     * required by this function. This does not include dynamically-allocated
1545:     * shared memory requested by the user at runtime.
1546:     */
1547:    size_t sharedSizeBytes;
1548: 
1549:    /**
1550:     * The size in bytes of user-allocated constant memory required by this
1551:     * function.
1552:     */
1553:    size_t constSizeBytes;
1554: 
1555:    /**
1556:     * The size in bytes of local memory used by each thread of this function.
1557:     */
1558:    size_t localSizeBytes;
1559: 
1560:    /**
1561:     * The maximum number of threads per block, beyond which a launch of the
1562:     * function would fail. This number depends on both the function and the
1563:     * device on which the function is currently loaded.
1564:     */
1565:    int maxThreadsPerBlock;
1566: 
1567:    /**
1568:     * The number of registers used by each thread of this function.
1569:     */
1570:    int numRegs;
```

Lines 2083-2090:
```text
2083: struct __device_builtin__ musaDeviceProp
2084: {
2085:     char         name[256];                  /**< ASCII string identifying device */
2086:     musaUUID_t   uuid;                       /**< 16-byte unique identifier */
2087:     char         luid[8];                    /**< 8-byte locally unique identifier. Value is undefined on TCC and non-Windows platforms */
2088:     unsigned int luidDeviceNodeMask;         /**< LUID device node mask. Value is undefined on TCC and non-Windows platforms */
2089:     size_t       totalGlobalMem;             /**< Global memory available on device in bytes */
2090:     size_t       sharedMemPerBlock;          /**< Shared memory available per block in bytes */
```

Lines 2094-2096:
```text
2094:     int          maxThreadsPerBlock;         /**< Maximum number of threads per block */
2095:     int          maxThreadsDim[3];           /**< Maximum size of each dimension of a block */
2096:     int          maxGridSize[3];             /**< Maximum size of each dimension of a grid */
```
