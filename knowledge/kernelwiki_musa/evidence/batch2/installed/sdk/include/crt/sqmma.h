#if !defined(__MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__)
#if defined(_MSC_VER)
#pragma message(                                                               \
    "crt/sqmma.h is an internal header file and must not be used directly.  Please use sqmma.h instead.")
#else
#warning                                                                       \
    "crt/sqmma.h is an internal header file and must not be used directly.  Please use sqmma.h instead."
#endif
#define __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#define __UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_MUSA_SQMMA_H__
#endif

#if !defined(__MUSA_SQMMA_H__)
#define __MUSA_SQMMA_H__

#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_fp4.h>
#include <musa_fp6.h>
#include <musa_fp8.h>
#include <musa_int4.h>
#define __MUSA_SQMMA_DEVICE_DECL__ static __device__ __inline__

#if defined(__cplusplus) && defined(__MUSACC__)

#if !defined(__MUSA_ARCH__) || __MUSA_ARCH__ >= 310

#ifndef __MUSA_ARCH__
#define __DEF_IF_HOST                                                          \
  {}
#else /* !__MUSA_ARCH__ */
#define __DEF_IF_HOST ;
#endif /* __MUSA_ARCH__ */

namespace mtmusa {
namespace sqmma {

//
// tags
//
struct desc_a;
struct desc_b;
struct accumulator;

namespace precision {
struct tf32;
}

//
// layout
//
enum layout_t { mem_row_major, mem_col_major };

//
// scale
//
// whether src0 or src1 is neg
enum scale_in { positive = 0, negative = 1 };
// whether src2 is zero init
enum scale_out { init_none = 0, init_zero = 1 };

// swizzle mode
enum swizzle_granularity {
#if (__MUSA_ARCH__ == 310)
  sg_none = 0,
  sg_16_byte = 1,
  sg_32_byte = 2,
  sg_64_byte = 3
#else
  sg_16_byte = 0,
  sg_32_byte = 1,
  sg_64_byte = 2,
  sg_128_byte = 3
#endif
};
enum swizzle_stride {
  ss_32_byte = 0,
  ss_64_byte = 1,
  ss_128_byte = 2,
  ss_256_byte = 3,
};

// sqmma type
enum sqmma_type {
  sqmma_umma = 0,
  sqmma_smma = 1,
  sqmma_fmma = 2,
  sqmma_bfmma = 3,
  sqmma_tfmma = 4,
  sqmma_e4m3 = 5,
  sqmma_e5m2,
  sqmma_fp16_int4,
  sqmma_fp16_int8,
  sqmma_int4_fp16,
  sqmma_int8_fp16,
  sqmma_e4e5,
  sqmma_e5e4,
  sqmma_bf16_int4,
  sqmma_bf16_int8,
  sqmma_int4_bf16,
  sqmma_int8_bf16,
  sqmma_e2m1,
  sqmma_e3m2,
  sqmma_e2m3,
  sqmma_e2e3,
  sqmma_e3e2,
};

template <typename T> struct helper_traits {
  typedef T element_type;
  typedef T storage_element_type;
  typedef T fill_argument_type;
};

template <> struct helper_traits<precision::tf32> {
  typedef precision::tf32 element_type;
  typedef float storage_element_type;
  typedef float fill_argument_type;
};

//
// The base desc type
//
template <typename T> struct __sqmma_descriptor {
  uint32_t desc_;

  // Decay to a uint32_t
  __host__ __device__ constexpr operator uint32_t() const noexcept {
    return desc_;
  }
};

//
// The base fragment type
//
/* note: alignment required for compiler implementation */
template <typename T, int size, int packed_size = size>
struct __align__(8) __frag_base {

  /* Number of elements in the fragment */
  enum { num_elements = size };

  /* Number of storage elements in the fragment.

     The elements of the fragment are packed together when the
     fragment element type is experimental::precision::u4,
     experimental::precision::s4 or experimental::precision::b1.
     When elements are packed, num_storage_elements
     will be smaller than num_elements.
  */
  enum { num_storage_elements = packed_size };

  /* element type of the fragment */
  typedef T element_type;

  /* element type of the storage representation.

     The mapping from element_type to storage_element_type is as follows:
     experimental::precision::u4 -> unsigned (8 elements in 1 storage element)
     experimental::precision::s4 -> int (8 elements in 1 storage element)
     experimental::precision::b1 -> unsigned (32 elements in 1 storage element)
     precision::tf32             -> float (1 element in 1 storage element)
     all other types T           -> T
  */
  typedef typename helper_traits<T>::storage_element_type storage_element_type;

  /* Storage for the (possibly packed) fragment elements. */
  storage_element_type x[num_storage_elements];
};

template <typename FragEleType, typename StorageType, typename ArgType>
static inline __device__ StorageType __get_storage_value(ArgType in) {
  return in;
}

template <typename FragEleType, int size, int packed_size>
__MUSA_SQMMA_DEVICE_DECL__ void fill_fragment(
    __frag_base<FragEleType, size, packed_size> &f,
    /*  The mapping from fragment element type (FragEleType) to
    fill_argument_type is: experimental::precision::u4 -> unsigned (only lower 4
    bits taken) experimental::precision::s4 -> int (only lower 4 bits taken)
    experimental::precision::b1 -> unsigned (only lowest 1 bit taken)
    precision::tf32             -> float
    all other types T           -> T
    */
    const typename helper_traits<FragEleType>::fill_argument_type &in) {

  /* get the (possibly packed) storage element value. See the specializations
     above for fragment
     element types where the storage representation is packed */
  typedef
      typename helper_traits<FragEleType>::storage_element_type storage_type;
  storage_type v = __get_storage_value<FragEleType, storage_type>(in);
#pragma unroll
  for (int i = 0; i < f.num_storage_elements; i++)
    f.x[i] = v;
}

//
// Fragment template
//
template <typename Use, int m, int n, int k, typename T, typename Layout = void>
class fragment;

template <typename Use, typename T> class sqmmadesc;

#define TCE_SQMMA_DESC_TYPE(Type)                                              \
  template <>                                                                  \
  class sqmmadesc<desc_a, Type> : public __sqmma_descriptor<Type> {};          \
  template <>                                                                  \
  class sqmmadesc<desc_b, Type> : public __sqmma_descriptor<Type> {};

TCE_SQMMA_DESC_TYPE(__half)
TCE_SQMMA_DESC_TYPE(__mt_fp8_e4m3)
TCE_SQMMA_DESC_TYPE(__mt_fp8_e5m2)
TCE_SQMMA_DESC_TYPE(experimental::precision::s4)
TCE_SQMMA_DESC_TYPE(__mt_bfloat16)
TCE_SQMMA_DESC_TYPE(signed char)
TCE_SQMMA_DESC_TYPE(unsigned char)
TCE_SQMMA_DESC_TYPE(precision::tf32)
TCE_SQMMA_DESC_TYPE(__mt_fp6_e3m2)
TCE_SQMMA_DESC_TYPE(__mt_fp6_e2m3)
TCE_SQMMA_DESC_TYPE(__mt_fp4_e2m1)

#define TCE_SQMMA_FRAG_C(M, N, K, Type, Size)                                  \
  template <>                                                                  \
  class fragment<accumulator, M, N, K, Type>                                   \
      : public __frag_base<Type, Size> {};

TCE_SQMMA_FRAG_C(32, 32, 8, float, 8)
TCE_SQMMA_FRAG_C(32, 32, 16, float, 8)
TCE_SQMMA_FRAG_C(32, 32, 32, float, 8)
TCE_SQMMA_FRAG_C(32, 32, 64, float, 8)
TCE_SQMMA_FRAG_C(32, 32, 32, int, 8)
TCE_SQMMA_FRAG_C(32, 32, 64, int, 8)
TCE_SQMMA_FRAG_C(32, 32, 128, int, 8)

TCE_SQMMA_FRAG_C(32, 64, 8, float, 16)
TCE_SQMMA_FRAG_C(32, 64, 16, float, 16)
TCE_SQMMA_FRAG_C(32, 64, 32, float, 16)
TCE_SQMMA_FRAG_C(32, 64, 64, float, 16)
TCE_SQMMA_FRAG_C(32, 64, 32, int, 16)
TCE_SQMMA_FRAG_C(32, 64, 64, int, 16)
TCE_SQMMA_FRAG_C(32, 64, 128, int, 16)

TCE_SQMMA_FRAG_C(32, 128, 16, float, 32)
TCE_SQMMA_FRAG_C(32, 128, 32, float, 32)
TCE_SQMMA_FRAG_C(32, 128, 64, float, 32)
TCE_SQMMA_FRAG_C(32, 128, 32, int, 32)
TCE_SQMMA_FRAG_C(32, 128, 64, int, 32)
TCE_SQMMA_FRAG_C(32, 128, 128, int, 32)

TCE_SQMMA_FRAG_C(16, 64, 8, float, 8)
TCE_SQMMA_FRAG_C(16, 64, 16, float, 8)
TCE_SQMMA_FRAG_C(16, 64, 32, float, 8)
TCE_SQMMA_FRAG_C(16, 64, 64, float, 8)
TCE_SQMMA_FRAG_C(16, 64, 32, int, 8)
TCE_SQMMA_FRAG_C(16, 64, 64, int, 8)
TCE_SQMMA_FRAG_C(16, 64, 128, int, 8)

TCE_SQMMA_FRAG_C(64, 16, 8, float, 8)
TCE_SQMMA_FRAG_C(64, 16, 16, float, 8)
TCE_SQMMA_FRAG_C(64, 16, 32, float, 8)
TCE_SQMMA_FRAG_C(64, 16, 64, float, 8)
TCE_SQMMA_FRAG_C(64, 16, 32, int, 8)
TCE_SQMMA_FRAG_C(64, 16, 64, int, 8)
TCE_SQMMA_FRAG_C(64, 16, 128, int, 8)

TCE_SQMMA_FRAG_C(64, 32, 8, float, 16)
TCE_SQMMA_FRAG_C(64, 32, 16, float, 16)
TCE_SQMMA_FRAG_C(64, 32, 32, float, 16)
TCE_SQMMA_FRAG_C(64, 32, 64, float, 16)
TCE_SQMMA_FRAG_C(64, 32, 32, int, 16)
TCE_SQMMA_FRAG_C(64, 32, 64, int, 16)
TCE_SQMMA_FRAG_C(64, 32, 128, int, 16)

TCE_SQMMA_FRAG_C(64, 64, 8, float, 32)
TCE_SQMMA_FRAG_C(64, 64, 16, float, 32)
TCE_SQMMA_FRAG_C(64, 64, 32, float, 32)
TCE_SQMMA_FRAG_C(64, 64, 64, float, 32)
TCE_SQMMA_FRAG_C(64, 64, 32, int, 32)
TCE_SQMMA_FRAG_C(64, 64, 64, int, 32)
TCE_SQMMA_FRAG_C(64, 64, 128, int, 32)

TCE_SQMMA_FRAG_C(64, 128, 16, float, 64)
TCE_SQMMA_FRAG_C(64, 128, 32, float, 64)
TCE_SQMMA_FRAG_C(64, 128, 64, float, 64)
TCE_SQMMA_FRAG_C(64, 128, 32, int, 64)
TCE_SQMMA_FRAG_C(64, 128, 64, int, 64)
TCE_SQMMA_FRAG_C(64, 128, 128, int, 64)

TCE_SQMMA_FRAG_C(128, 32, 16, float, 32)
TCE_SQMMA_FRAG_C(128, 32, 32, float, 32)
TCE_SQMMA_FRAG_C(128, 32, 64, float, 32)
TCE_SQMMA_FRAG_C(128, 32, 32, int, 32)
TCE_SQMMA_FRAG_C(128, 32, 64, int, 32)
TCE_SQMMA_FRAG_C(128, 32, 128, int, 32)

TCE_SQMMA_FRAG_C(128, 64, 8, float, 64)
TCE_SQMMA_FRAG_C(128, 64, 16, float, 64)
TCE_SQMMA_FRAG_C(128, 64, 32, float, 64)
TCE_SQMMA_FRAG_C(128, 64, 64, float, 64)
TCE_SQMMA_FRAG_C(128, 64, 32, int, 64)
TCE_SQMMA_FRAG_C(128, 64, 64, int, 64)
TCE_SQMMA_FRAG_C(128, 64, 128, int, 64)

TCE_SQMMA_FRAG_C(128, 128, 8, float, 128)
TCE_SQMMA_FRAG_C(128, 128, 16, float, 128)
TCE_SQMMA_FRAG_C(128, 128, 32, float, 128)
TCE_SQMMA_FRAG_C(128, 128, 64, float, 128)
TCE_SQMMA_FRAG_C(128, 128, 32, int, 128)
TCE_SQMMA_FRAG_C(128, 128, 64, int, 128)
TCE_SQMMA_FRAG_C(128, 128, 128, int, 128)

//
// Get Desc of matrix_a & matrix_b
//
#define TCE_SQMMA_DESC_IMPL(Desc, Type, MPtrTy)                      \
    __MUSA_SQMMA_DEVICE_DECL__                                   \
    void make_sqmma_desc (sqmmadesc<Desc, Type> &a,              \
                          const MPtrTy *mptr,                      \
                          uint32_t leading_stride,               \
                          swizzle_granularity sg,                   \
                          bool IsSwz = true,                            \
                          swizzle_stride ss = (swizzle_stride)0) __DEF_IF_HOST

#define TCE_SQMMA_DESC(Type, MPtrTy)       \
    TCE_SQMMA_DESC_IMPL(desc_a, Type, MPtrTy)  \
    TCE_SQMMA_DESC_IMPL(desc_b, Type, MPtrTy)

TCE_SQMMA_DESC(__half, __half)
TCE_SQMMA_DESC(__mt_bfloat16, __mt_bfloat16)
TCE_SQMMA_DESC(signed char, signed char)
TCE_SQMMA_DESC(unsigned char, unsigned char)
TCE_SQMMA_DESC(__mt_fp8_e4m3, __mt_fp8_e4m3)
TCE_SQMMA_DESC(__mt_fp8_e5m2, __mt_fp8_e5m2)
TCE_SQMMA_DESC(experimental::precision::s4, experimental::precision::s4)
TCE_SQMMA_DESC(precision::tf32, float)
TCE_SQMMA_DESC(__mt_fp6_e3m2, __mt_fp6_e3m2)
TCE_SQMMA_DESC(__mt_fp6_e2m3, __mt_fp6_e2m3)
TCE_SQMMA_DESC(__mt_fp4_e2m1, __mt_fp4_e2m1)

//
// Load functions for matrix_c frags
//
#define TCE_SQMMA_LOAD_IMPL(M, N, K, Type)                                     \
  __MUSA_SQMMA_DEVICE_DECL__                                                   \
  void load_matrix_sync(fragment<accumulator, M, N, K, Type> &a,               \
                        const Type *p, unsigned ldm, layout_t layout,          \
                        swizzle_granularity sg = (swizzle_granularity)0)       \
      __DEF_IF_HOST

#define TCE_SQMMA_LOAD(M, N, K0, K1, K2, Type)                                 \
  TCE_SQMMA_LOAD_IMPL(M, N, K0, Type)                                          \
  TCE_SQMMA_LOAD_IMPL(M, N, K1, Type)                                          \
  TCE_SQMMA_LOAD_IMPL(M, N, K2, Type)

    TCE_SQMMA_LOAD(32,  32,  16, 32, 64, float)
    TCE_SQMMA_LOAD(32,  64,  16, 32, 64, float)
    TCE_SQMMA_LOAD(32,  128, 16, 32, 64, float)
    TCE_SQMMA_LOAD(16,  64,  16, 32, 64, float)
    TCE_SQMMA_LOAD(64,  16,  16, 32, 64, float)
    TCE_SQMMA_LOAD(64,  32,  16, 32, 64, float)
    TCE_SQMMA_LOAD(64,  64,  16, 32, 64, float)
    TCE_SQMMA_LOAD(64,  128, 16, 32, 64, float)
    TCE_SQMMA_LOAD(128, 32,  16, 32, 64, float)
    TCE_SQMMA_LOAD(128, 64,  16, 32, 64, float)
    TCE_SQMMA_LOAD(128, 128, 16, 32, 64, float)

    TCE_SQMMA_LOAD(32,  32,  32, 64, 128, int)
    TCE_SQMMA_LOAD(32,  64,  32, 64, 128, int)
    TCE_SQMMA_LOAD(32,  128, 32, 64, 128, int)
    TCE_SQMMA_LOAD(16,  64,  32, 64, 128, int)
    TCE_SQMMA_LOAD(64,  16,  32, 64, 128, int)
    TCE_SQMMA_LOAD(64,  32,  32, 64, 128, int)
    TCE_SQMMA_LOAD(64,  64,  32, 64, 128, int)
    TCE_SQMMA_LOAD(64,  128, 32, 64, 128, int)
    TCE_SQMMA_LOAD(128, 32,  32, 64, 128, int)
    TCE_SQMMA_LOAD(128, 64,  32, 64, 128, int)
    TCE_SQMMA_LOAD(128, 128, 32, 64, 128, int)

    TCE_SQMMA_LOAD_IMPL(32,  32,  8, float)
    TCE_SQMMA_LOAD_IMPL(32,  64,  8, float)
    TCE_SQMMA_LOAD_IMPL(16,  64,  8, float)
    TCE_SQMMA_LOAD_IMPL(64,  16,  8, float)
    TCE_SQMMA_LOAD_IMPL(64,  32,  8, float)
    TCE_SQMMA_LOAD_IMPL(64,  64,  8, float)
    TCE_SQMMA_LOAD_IMPL(128, 64,  8, float)
    TCE_SQMMA_LOAD_IMPL(128, 128, 8, float)

    //
    // Store functions for matrix_c frags
    //
#define TCE_SQMMA_STORE_IMPL(M, N, K, Type)                                    \
  __MUSA_SQMMA_DEVICE_DECL__                                                   \
  void store_matrix_sync(Type *p,                                              \
                         const fragment<accumulator, M, N, K, Type> &a,        \
                         unsigned ldm, layout_t layout) __DEF_IF_HOST

#define TCE_SQMMA_STORE(M, N, K0, K1, K2, Type)                                \
  TCE_SQMMA_STORE_IMPL(M, N, K0, Type)                                         \
  TCE_SQMMA_STORE_IMPL(M, N, K1, Type)                                         \
  TCE_SQMMA_STORE_IMPL(M, N, K2, Type)

    TCE_SQMMA_STORE(32,  32,  16, 32, 64, float)
    TCE_SQMMA_STORE(32,  64,  16, 32, 64, float)
    TCE_SQMMA_STORE(32,  128, 16, 32, 64, float)
    TCE_SQMMA_STORE(16,  64,  16, 32, 64, float)
    TCE_SQMMA_STORE(64,  16,  16, 32, 64, float)
    TCE_SQMMA_STORE(64,  32,  16, 32, 64, float)
    TCE_SQMMA_STORE(64,  64,  16, 32, 64, float)
    TCE_SQMMA_STORE(64,  128, 16, 32, 64, float)
    TCE_SQMMA_STORE(128, 32,  16, 32, 64, float)
    TCE_SQMMA_STORE(128, 64,  16, 32, 64, float)
    TCE_SQMMA_STORE(128, 128, 16, 32, 64, float)

    TCE_SQMMA_STORE(32,  32,  32, 64, 128, int)
    TCE_SQMMA_STORE(32,  64,  32, 64, 128, int)
    TCE_SQMMA_STORE(32,  128, 32, 64, 128, int)
    TCE_SQMMA_STORE(16,  64,  32, 64, 128, int)
    TCE_SQMMA_STORE(64,  16,  32, 64, 128, int)
    TCE_SQMMA_STORE(64,  32,  32, 64, 128, int)
    TCE_SQMMA_STORE(64,  64,  32, 64, 128, int)
    TCE_SQMMA_STORE(64,  128, 32, 64, 128, int)
    TCE_SQMMA_STORE(128, 32,  32, 64, 128, int)
    TCE_SQMMA_STORE(128, 64,  32, 64, 128, int)
    TCE_SQMMA_STORE(128, 128, 32, 64, 128, int)

    TCE_SQMMA_STORE_IMPL(32,  32,  8, float)
    TCE_SQMMA_STORE_IMPL(32,  64,  8, float)
    TCE_SQMMA_STORE_IMPL(16,  64,  8, float)
    TCE_SQMMA_STORE_IMPL(64,  16,  8, float)
    TCE_SQMMA_STORE_IMPL(64,  32,  8, float)
    TCE_SQMMA_STORE_IMPL(64,  64,  8, float)
    TCE_SQMMA_STORE_IMPL(128, 64,  8, float)
    TCE_SQMMA_STORE_IMPL(128, 128, 8, float)

    //
    // SQMMA Sync functions
    //
#define TCE_SQMMA_SYNC_IMPL(M, N, K, AType, BType, CType, DType)               \
  __MUSA_SQMMA_DEVICE_DECL__                                                   \
  void mma_sync(                                                               \
      fragment<accumulator, M, N, K, DType> &d,                                \
      const sqmmadesc<desc_a, AType> &a, const sqmmadesc<desc_b, BType> &b,    \
      const fragment<accumulator, M, N, K, CType> &c, layout_t a_layout,       \
      layout_t b_layout, scale_in a_scale, scale_in b_scale,                   \
      scale_out c_scale, bool satf = false) __DEF_IF_HOST

#define TCE_SQMMA_SYNC1(M, N, K0, K1, K2, AType, BType, CType, DType)          \
  TCE_SQMMA_SYNC_IMPL(M, N, K0, AType, BType, CType, DType)                    \
  TCE_SQMMA_SYNC_IMPL(M, N, K1, AType, BType, CType, DType)                    \
  TCE_SQMMA_SYNC_IMPL(M, N, K2, AType, BType, CType, DType)

#define TCE_SQMMA_SYNC2(M, N, K0, K1, AType, BType, CType, DType)              \
  TCE_SQMMA_SYNC_IMPL(M, N, K0, AType, BType, CType, DType)                    \
  TCE_SQMMA_SYNC_IMPL(M, N, K1, AType, BType, CType, DType)

#define TCE_SQMMA_SYNC3(M, N, K0, K1, K2, K3, AType, BType, CType, DType)      \
  TCE_SQMMA_SYNC_IMPL(M, N, K0, AType, BType, CType, DType)                    \
  TCE_SQMMA_SYNC_IMPL(M, N, K1, AType, BType, CType, DType)                    \
  TCE_SQMMA_SYNC_IMPL(M, N, K2, AType, BType, CType, DType)                    \
  TCE_SQMMA_SYNC_IMPL(M, N, K3, AType, BType, CType, DType)

    // fp16
    TCE_SQMMA_SYNC1(32,  32,  16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(32,  64,  16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(32,  128, 16, 32, 64, __half, __half, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(64,  16,  16, 32, 64, __half, __half, float, float)
#endif
    TCE_SQMMA_SYNC1(64,  32,  16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(64,  64,  16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(64,  128, 16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(128, 32,  16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(128, 64,  16, 32, 64, __half, __half, float, float)
    TCE_SQMMA_SYNC1(128, 128, 16, 32, 64, __half, __half, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(16, 64, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 16, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, __half, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, __half, __half, float, float)
#endif
    // bf16
    TCE_SQMMA_SYNC1(32,  32,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(32,  64,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(32,  128, 16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(64,  16,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
#endif
    TCE_SQMMA_SYNC1(64,  32,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(64,  64,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(64,  128, 16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(128, 32,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(128, 64,  16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC1(128, 128, 16, 32, 64, __mt_bfloat16, __mt_bfloat16, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, __mt_bfloat16, __mt_bfloat16, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(16, 64, 128, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 16, 128, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, __mt_bfloat16, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, __mt_bfloat16, __mt_bfloat16, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, __mt_bfloat16, __mt_bfloat16, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, __mt_bfloat16, __mt_bfloat16, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, __mt_bfloat16, __mt_bfloat16, float,
                        float)
#endif

    // u8
    TCE_SQMMA_SYNC1(32,  32,  32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(32,  64,  32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(32,  128, 32, 64, 128, unsigned char, unsigned char, int, int)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(64,  16,  32, 64, 128, unsigned char, unsigned char, int, int)
#endif
    TCE_SQMMA_SYNC1(64,  32,  32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(64,  64,  32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(64,  128, 32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(128, 32,  32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(128, 64,  32, 64, 128, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC1(128, 128, 32, 64, 128, unsigned char, unsigned char, int, int)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(32, 64, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(32, 128, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(64, 32, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(64, 64, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(64, 128, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(128, 32, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(128, 64, 256, unsigned char, unsigned char, int, int)
    TCE_SQMMA_SYNC_IMPL(128, 128, 256, unsigned char, unsigned char, int, int)
#endif

    // s8
    TCE_SQMMA_SYNC1(32,  32,  32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(32,  64,  32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(32,  128, 32, 64, 128, signed char, signed char, int, int)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(64,  16,  32, 64, 128, signed char, signed char, int, int)
#endif
    TCE_SQMMA_SYNC1(64,  32,  32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(64,  64,  32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(64,  128, 32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(128, 32,  32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(128, 64,  32, 64, 128, signed char, signed char, int, int)
    TCE_SQMMA_SYNC1(128, 128, 32, 64, 128, signed char, signed char, int, int)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(32, 64, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(32, 128, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(64, 32, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(64, 64, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(64, 128, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(128, 32, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(128, 64, 256, signed char, signed char, int, int)
    TCE_SQMMA_SYNC_IMPL(128, 128, 256, signed char, signed char, int, int)
#endif

    // e4m3
    TCE_SQMMA_SYNC1(32,  32,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(32,  64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(32,  128, 32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(64,  16,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
#endif
    TCE_SQMMA_SYNC1(64,  32,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(64,  64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(64,  128, 32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(128, 32,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(128, 64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(128, 128, 32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 256, __mt_fp8_e4m3, __mt_fp8_e4m3, float,
                        float)
#endif

    // e5m2
    TCE_SQMMA_SYNC1(32,  32,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(32,  64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(32,  128, 32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(64,  16,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
#endif
    TCE_SQMMA_SYNC1(64,  32,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(64,  64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(64,  128, 32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(128, 32,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(128, 64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(128, 128, 32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)

#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 256, __mt_fp8_e5m2, __mt_fp8_e5m2, float,
                        float)
#endif

    // e5m2_e4m3
    TCE_SQMMA_SYNC1(32,  32,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(32,  64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(32,  128, 32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(64,  16,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
#endif
    TCE_SQMMA_SYNC1(64,  32,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(64,  64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(64,  128, 32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(128, 32,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(128, 64,  32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC1(128, 128, 32, 64, 128, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)

#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 256, __mt_fp8_e5m2, __mt_fp8_e4m3, float,
                        float)
#endif

    // e4m3_e5m2
    TCE_SQMMA_SYNC1(32,  32,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(32,  64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(32,  128, 32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(64,  16,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
#endif
    TCE_SQMMA_SYNC1(64,  32,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(64,  64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(64,  128, 32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(128, 32,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(128, 64,  32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC1(128, 128, 32, 64, 128, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)

#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 256, __mt_fp8_e4m3, __mt_fp8_e5m2, float,
                        float)
#endif

    // tf32
    TCE_SQMMA_SYNC1(32,  32,  8, 16, 32, precision::tf32, precision::tf32, float, float)
    TCE_SQMMA_SYNC1(32,  64,  8, 16, 32, precision::tf32, precision::tf32, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC1(16,  64,  8, 16, 32, precision::tf32, precision::tf32, float, float)
    TCE_SQMMA_SYNC1(64,  16,  8, 16, 32, precision::tf32, precision::tf32, float, float)
#endif
    TCE_SQMMA_SYNC1(64,  32,  8, 16, 32, precision::tf32, precision::tf32, float, float)
    TCE_SQMMA_SYNC1(64,  64,  8, 16, 32, precision::tf32, precision::tf32, float, float)
    TCE_SQMMA_SYNC1(128, 64,  8, 16, 32, precision::tf32, precision::tf32, float, float)
    TCE_SQMMA_SYNC1(128, 128, 8, 16, 32, precision::tf32, precision::tf32, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC3(32, 128, 8, 16, 32, 64, precision::tf32, precision::tf32,
                    float, float)
    TCE_SQMMA_SYNC3(64, 128, 8, 16, 32, 64, precision::tf32, precision::tf32,
                    float, float)
    TCE_SQMMA_SYNC3(128, 32, 8, 16, 32, 64, precision::tf32, precision::tf32,
                    float, float)
    TCE_SQMMA_SYNC_IMPL(32, 32, 64, precision::tf32, precision::tf32, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 64, precision::tf32, precision::tf32, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 64, precision::tf32, precision::tf32, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 64, precision::tf32, precision::tf32, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 64, precision::tf32, precision::tf32, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 64, precision::tf32, precision::tf32, float,
                        float)
#endif

    // fp16_int4
    TCE_SQMMA_SYNC2(32,  32,  32, 64, __half, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, __half, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, __half, experimental::precision::s4, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(16,  64,  32, 64, __half, experimental::precision::s4, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, __half, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, __half, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, __half, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, __half, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, __half, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, __half, experimental::precision::s4, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, __half, experimental::precision::s4, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, __half, experimental::precision::s4, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, __half, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, __half, experimental::precision::s4, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, __half, experimental::precision::s4, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, __half, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, __half, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, __half, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, __half, experimental::precision::s4,
                        float, float)
#endif
    // bf16_int4
    TCE_SQMMA_SYNC2(32,  32,  32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(16,  64,  32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, __mt_bfloat16, experimental::precision::s4, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, __mt_bfloat16, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, __mt_bfloat16, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, __mt_bfloat16,
                        experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, __mt_bfloat16, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, __mt_bfloat16, experimental::precision::s4,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, __mt_bfloat16,
                        experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, __mt_bfloat16,
                        experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, __mt_bfloat16,
                        experimental::precision::s4, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, __mt_bfloat16,
                        experimental::precision::s4, float, float)
#endif

    // fp16_int8
    TCE_SQMMA_SYNC2(32,  32,  32, 64, __half, signed char, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, __half, signed char, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, __half, signed char, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(16,  64,  32, 64, __half, signed char, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, __half, signed char, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, __half, signed char, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, __half, signed char, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, __half, signed char, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, __half, signed char, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, __half, signed char, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, __half, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, __half, signed char, float, float)
#endif

    // bf16_int8
    TCE_SQMMA_SYNC2(32,  32,  32, 64, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, __mt_bfloat16, signed char, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(16,  64,  32, 64, __mt_bfloat16, signed char, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, __mt_bfloat16, signed char, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, __mt_bfloat16, signed char, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, __mt_bfloat16, signed char, float, float)
#endif

    // int4_fp16
    TCE_SQMMA_SYNC2(32,  32,  32, 64, experimental::precision::s4, __half, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, experimental::precision::s4, __half, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, experimental::precision::s4, __half, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(64,  16,  32, 64, experimental::precision::s4, __half, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, experimental::precision::s4, __half, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, experimental::precision::s4, __half, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, experimental::precision::s4, __half, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, experimental::precision::s4, __half, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, experimental::precision::s4, __half, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, experimental::precision::s4, __half, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, experimental::precision::s4, __half, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, experimental::precision::s4, __half, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, experimental::precision::s4, __half,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, experimental::precision::s4, __half, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, experimental::precision::s4, __half, float,
                        float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, experimental::precision::s4, __half,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, experimental::precision::s4, __half,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, experimental::precision::s4, __half,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, experimental::precision::s4, __half,
                        float, float)
#endif

    // int4_bf16
    TCE_SQMMA_SYNC2(32,  32,  32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(64,  16,  32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, experimental::precision::s4, __mt_bfloat16, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, experimental::precision::s4, __mt_bfloat16,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, experimental::precision::s4, __mt_bfloat16,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, experimental::precision::s4,
                        __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, experimental::precision::s4, __mt_bfloat16,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, experimental::precision::s4, __mt_bfloat16,
                        float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, experimental::precision::s4,
                        __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, experimental::precision::s4,
                        __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, experimental::precision::s4,
                        __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, experimental::precision::s4,
                        __mt_bfloat16, float, float)
#endif

    // int8_fp16
    TCE_SQMMA_SYNC2(32,  32,  32, 64, signed char, __half, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, signed char, __half, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, signed char, __half, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(64,  16,  32, 64, signed char, __half, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, signed char, __half, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, signed char, __half, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, signed char, __half, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, signed char, __half, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, signed char, __half, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, signed char, __half, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, signed char, __half, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, signed char, __half, float, float)
#endif

    // int8_bf16
    TCE_SQMMA_SYNC2(32,  32,  32, 64, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(32,  64,  32, 64, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(32,  128, 32, 64, signed char, __mt_bfloat16, float, float)
#if (__MUSA_ARCH__ == 310)
    TCE_SQMMA_SYNC2(64,  16,  32, 64, signed char, __mt_bfloat16, float, float)
#endif
    TCE_SQMMA_SYNC2(64,  32,  32, 64, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(64,  64,  32, 64, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(64,  128, 32, 64, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(128, 32,  32, 64, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(128, 64,  32, 64, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC2(128, 128, 32, 64, signed char, __mt_bfloat16, float, float)
#if (__MUSA_ARCH__ >= 311)
    TCE_SQMMA_SYNC_IMPL(32, 32, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 64, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(32, 128, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 32, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 64, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(64, 128, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 32, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 64, 128, signed char, __mt_bfloat16, float, float)
    TCE_SQMMA_SYNC_IMPL(128, 128, 128, signed char, __mt_bfloat16, float, float)
#endif

    // e2e2
    TCE_SQMMA_SYNC3(32, 32, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(32, 64, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(32, 128, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(64, 32, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(64, 64, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(64, 128, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(128, 32, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(128, 64, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(128, 128, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e2m3,
                    float, float)

    // e3e3
    TCE_SQMMA_SYNC3(32, 32, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(32, 64, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(32, 128, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(64, 32, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(64, 64, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(64, 128, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(128, 32, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(128, 64, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(128, 128, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e3m2,
                    float, float)

    // e2e3
    TCE_SQMMA_SYNC3(32, 32, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(32, 64, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(32, 128, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(64, 32, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(64, 64, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(64, 128, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(128, 32, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(128, 64, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)
    TCE_SQMMA_SYNC3(128, 128, 32, 64, 128, 256, __mt_fp6_e2m3, __mt_fp6_e3m2,
                    float, float)

    // e3e2
    TCE_SQMMA_SYNC3(32, 32, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(32, 64, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(32, 128, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(64, 32, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(64, 64, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(64, 128, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(128, 32, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(128, 64, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)
    TCE_SQMMA_SYNC3(128, 128, 32, 64, 128, 256, __mt_fp6_e3m2, __mt_fp6_e2m3,
                    float, float)

    TCE_SQMMA_SYNC3(32, 32, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(32, 64, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(32, 128, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(64, 32, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(64, 64, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(64, 128, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(128, 32, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(128, 64, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)
    TCE_SQMMA_SYNC3(128, 128, 64, 128, 256, 512, __mt_fp4_e2m1, __mt_fp4_e2m1,
                    float, float)


}; // namespace sqmma
}; // namespace mtmusa

#undef __DEF_IF_HOST
#endif /* !__MUSA_ARCH__ || __MUSA_ARCH__ >= 310 */

#endif /* __cplusplus && __MUSACC__ */

#undef __MUSA_SQMMA_DEVICE_DECL__

#if defined(__MUSA_ARCH__)
#include "sqmma.hpp"
#endif /* defined(__MUSA_ARCH__) */

#endif /* !__MUSA_SQMMA_H__ */

#if defined(__UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_MUSA_SQMMA_H__)
#undef __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#undef __UNDEF_MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS_MUSA_SQMMA_H__
#endif
