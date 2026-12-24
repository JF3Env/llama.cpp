#ifndef GGML_SYCL_XE2_HPP
#define GGML_SYCL_XE2_HPP

// Building blocks of the ESIMD kernels for Xe2: loops with constant indices, block loads, launches.

#include "xmx-compat.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <utility>

namespace ggml_sycl_xe2 {

using namespace sycl::ext::intel::esimd;

template <typename F, int... I> static ESIMD_INLINE void repeat(F && f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}

// f(0) ... f(N - 1) with integral constants: an index that picks registers must be known at compile time
template <int N, typename F> static ESIMD_INLINE void repeat(F && f) {
    repeat(f, std::make_integer_sequence<int, N>{});
}

// N values from an address with 8-byte alignment, in messages of up to 512 bytes
template <typename T, int N, typename Props> static ESIMD_INLINE simd<T, N> load(const void * from, Props props) {
    constexpr int         WORDS = N * sizeof(T) / 4;
    constexpr int         BIG   = WORDS / 128;
    constexpr int         REST  = WORDS % 128;
    const uint32_t *      p     = static_cast<const uint32_t *>(from);
    simd<uint32_t, WORDS> v;
    repeat<BIG>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int I = value;
        simd<uint64_t, 64> part           = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t *>(p + I * 128), props);
        v.template select<128, 1>(I * 128) = part.template bit_cast_view<uint32_t>();
    });
    if constexpr (REST > 0) {
        v.template select<REST, 1>(BIG * 128) = block_load<uint32_t, REST>(p + BIG * 128, props);
    }
    return v.template bit_cast_view<T>();
}

template <typename T, int N> static ESIMD_INLINE simd<T, N> load(const void * from) {
    return load<T, N>(from, properties{ alignment<8> });
}

// weights are used once, they stay out of L1
template <int WORDS> static ESIMD_INLINE simd<uint32_t, WORDS> load_weights(const void * from) {
    return load<uint32_t, WORDS>(from, properties{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<8> });
}

// rows [n_inputs, n_tokens]
struct token_inputs {
    const float * data;
    size_t        stride;  // floats from token to token
    int           n_tokens;
};

// An ESIMD kernel with up to GRF registers for each thread. The ahead-of-time compiler ignores the property grf_size of these kernels.
template <int GRF, int DIMS, typename F> struct esimd_kernel {
    F body;

    void operator()(sycl::nd_item<DIMS> it) const SYCL_ESIMD_KERNEL { body(it); }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::maximum_registers<GRF> };
    }
};

template <int GRF, int DIMS, typename F> static sycl::event launch(sycl::queue & q, const sycl::nd_range<DIMS> & range, const F & body) {
    return q.parallel_for(range, esimd_kernel<GRF, DIMS, F>{ body });
}

// one thread for each index
template <int GRF, int DIMS, typename F> static sycl::event launch(sycl::queue & q, const sycl::range<DIMS> & range, const F & body) {
    sycl::range<DIMS> one = range;
    for (int i = 0; i < DIMS; ++i) {
        one[i] = 1;
    }
    return launch<GRF>(q, sycl::nd_range<DIMS>(range, one), body);
}

}  // namespace ggml_sycl_xe2

#endif  // GGML_SYCL_XE2_HPP
