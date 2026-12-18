---
id: sdk31-runtime
title: Installed MUSA 3.1.0 runtime declarations and documentation
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
url: null
revision: musa_runtime 7b1fcc028ea2604d0571afb18b3662c25edd1512
snapshot: evidence/installed_sources/sdk/include/musa_runtime_api.h
sha256: 18527b04df31d70708b7d445c81138a679f30c6e30cb1abb5007596f8ec7d0b0
line_ranges:
- - 1194
  - 1199
- - 1241
  - 1247
- - 1436
  - 1439
- - 1446
  - 1449
- - 1610
  - 1625
- - 2579
  - 2603
- - 4343
  - 4343
---

Source revision: musa_runtime 7b1fcc028ea2604d0571afb18b3662c25edd1512. Origin: installed_vendor_source.

Lines 1194-1199:
```text
1194: /**
1195:  * \brief Returns the last error from a runtime call
1196:  *
1197:  * Returns the last error that has been produced by any of the runtime calls
1198:  * in the same host thread and resets it to ::musaSuccess.
1199:  *
```

Lines 1241-1247:
```text
1241: /**
1242:  * \brief Returns the last error from a runtime call
1243:  *
1244:  * Returns the last error that has been produced by any of the runtime calls
1245:  * in the same host thread. Note that this call does not reset the error to
1246:  * ::musaSuccess like ::musaGetLastError().
1247:  *
```

Lines 1436-1439:
```text
1436:  * - \ref ::musaDeviceProp::totalGlobalMem "totalGlobalMem" is the total
1437:  *   amount of global memory available on the device in bytes;
1438:  * - \ref ::musaDeviceProp::sharedMemPerBlock "sharedMemPerBlock" is the
1439:  *   maximum amount of shared memory available to a thread block in bytes;
```

Lines 1446-1449:
```text
1446:  * - \ref ::musaDeviceProp::maxThreadsPerBlock "maxThreadsPerBlock" is the
1447:  *   maximum number of threads per block;
1448:  * - \ref ::musaDeviceProp::maxThreadsDim "maxThreadsDim[3]" contains the
1449:  *   maximum size of each dimension of a block;
```

Lines 1610-1625:
```text
1610:  * \param prop   - Properties for the specified device
1611:  * \param device - Device number to get properties for
1612:  *
1613:  * \return
1614:  * ::musaSuccess,
1615:  * ::musaErrorInvalidDevice
1616:  * \notefnerr
1617:  * \note_init_rt
1618:  * \note_callback
1619:  *
1620:  * \sa ::musaGetDeviceCount, ::musaGetDevice, ::musaSetDevice, ::musaChooseDevice,
1621:  * ::musaDeviceGetAttribute,
1622:  * ::muDeviceGetAttribute,
1623:  * ::muDeviceGetName
1624:  */
1625: extern __host__ __musart_builtin__ musaError_t MUSARTAPI musaGetDeviceProperties(struct musaDeviceProp *prop, int device);
```

Lines 2579-2603:
```text
2579: extern __host__ musaError_t MUSARTAPI musaStreamAddCallback(musaStream_t stream,
2580:         musaStreamCallback_t callback, void *userData, unsigned int flags);
2581: 
2582: /**
2583:  * \brief Waits for stream tasks to complete
2584:  *
2585:  * Blocks until \p stream has completed all operations. If the
2586:  * ::musaDeviceScheduleBlockingSync flag was set for this device,
2587:  * the host thread will block until the stream is finished with
2588:  * all of its tasks.
2589:  *
2590:  * \param stream - Stream identifier
2591:  *
2592:  * \return
2593:  * ::musaSuccess,
2594:  * ::musaErrorInvalidResourceHandle
2595:  * \note_null_stream
2596:  * \notefnerr
2597:  * \note_init_rt
2598:  * \note_callback
2599:  *
2600:  * \sa ::musaStreamCreate, ::musaStreamCreateWithFlags, ::musaStreamQuery, ::musaStreamWaitEvent, ::musaStreamAddCallback, ::musaStreamDestroy,
2601:  * ::muStreamSynchronize
2602:  */
2603: extern __host__ musaError_t MUSARTAPI musaStreamSynchronize(musaStream_t stream);
```

Lines 4343-4343:
```text
4343: extern __host__ __musart_builtin__ musaError_t MUSARTAPI musaFuncGetAttributes(struct musaFuncAttributes *attr, const void *func);
```
