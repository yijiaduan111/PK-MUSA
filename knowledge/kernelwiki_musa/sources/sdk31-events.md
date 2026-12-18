---
id: sdk31-events
title: Installed MUSA event recording and elapsed time
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: SDK 3.1.0
url: null
snapshot: evidence/batch2/installed/sdk/include/musa_runtime_api.h
sha256: 18527b04df31d70708b7d445c81138a679f30c6e30cb1abb5007596f8ec7d0b0
line_ranges:
- - 3270
  - 3283
- - 3092
  - 3102
---

Source revision: SDK 3.1.0. Origin: installed_vendor_source.

Lines 3270-3283:
```text
3270:  * ::musaErrorNotReady,
3271:  * ::musaErrorInvalidValue,
3272:  * ::musaErrorInvalidResourceHandle,
3273:  * ::musaErrorLaunchFailure
3274:  * \notefnerr
3275:  * \note_init_rt
3276:  * \note_callback
3277:  *
3278:  * \sa \ref ::musaEventCreate(musaEvent_t*) "musaEventCreate (C API)",
3279:  * ::musaEventCreateWithFlags, ::musaEventQuery,
3280:  * ::musaEventSynchronize, ::musaEventDestroy, ::musaEventRecord,
3281:  * ::muEventElapsedTime
3282:  */
3283: extern __host__ musaError_t MUSARTAPI musaEventElapsedTime(float *ms, musaEvent_t start, musaEvent_t end);
```

Lines 3092-3102:
```text
3092:  * \note_init_rt
3093:  * \note_callback
3094:  *
3095:  * \sa \ref ::musaEventCreate(musaEvent_t*) "musaEventCreate (C API)",
3096:  * ::musaEventCreateWithFlags, ::musaEventQuery,
3097:  * ::musaEventSynchronize, ::musaEventDestroy, ::musaEventElapsedTime,
3098:  * ::musaStreamWaitEvent,
3099:  * ::musaEventRecordWithFlags,
3100:  * ::muEventRecord
3101:  */
3102: extern __host__ __musart_builtin__ musaError_t MUSARTAPI musaEventRecord(musaEvent_t event, musaStream_t stream __dv(0));
```
