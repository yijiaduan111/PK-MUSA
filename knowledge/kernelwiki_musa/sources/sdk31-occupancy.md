---
id: sdk31-occupancy
title: Installed runtime occupancy query
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_source
confidence: source-reported
reproducibility: documentation
revision: SDK 3.1.0
url: null
snapshot: evidence/batch2/installed/sdk/include/musa_runtime.h
sha256: 66238a4275644af4b4af4a45b5fce7e920a731730428b56d950e1c89e0ba9a43
line_ranges:
- - 1910
  - 1937
---

Source revision: SDK 3.1.0. Origin: installed_vendor_source.

Lines 1910-1937:
```text
1910:  * \param dynamicSMemSize - Per-block dynamic shared memory usage intended, in bytes
1911:  *
1912:  * \return
1913:  * ::musaSuccess,
1914:  * ::musaErrorInvalidDevice,
1915:  * ::musaErrorInvalidDeviceFunction,
1916:  * ::musaErrorInvalidValue,
1917:  * ::musaErrorUnknown,
1918:  * \notefnerr
1919:  * \note_init_rt
1920:  * \note_callback
1921:  *
1922:  * \sa ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
1923:  * \sa ::musaOccupancyMaxPotentialBlockSize
1924:  * \sa ::musaOccupancyMaxPotentialBlockSizeWithFlags
1925:  * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMem
1926:  * \sa ::musaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags
1927:  * \sa ::musaOccupancyAvailableDynamicSMemPerBlock
1928:  */
1929: template<class T>
1930: static __inline__ __host__ musaError_t musaOccupancyMaxActiveBlocksPerMultiprocessor(
1931:     int   *numBlocks,
1932:     T      func,
1933:     int    blockSize,
1934:     size_t dynamicSMemSize)
1935: {
1936:     return ::musaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, (const void*)func, blockSize, dynamicSMemSize, musaOccupancyDefault);
1937: }
```
