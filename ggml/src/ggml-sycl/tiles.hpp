#ifndef GGML_SYCL_TILES_HPP
#define GGML_SYCL_TILES_HPP

// K-quant weights in tiles and activations as integers, for dot products on the systolic array (XMX) of Xe2.
//
// A tile is 16 rows of a weight, the lanes of one dpas. The blocks (256 inputs) of a tile follow each other. A block of a tile holds the 16 GGUF blocks of its rows, transposed as a matrix of 32-bit words: [word][row]. In this order dpas takes the quants as they are, [input / 4][row][input % 4]. The 16-bit scale at the end of a Q6_K block is no whole word: these scales stand behind the last block of the tile, as [block][row]. A tensor keeps its size.
//
// An activation becomes a 16-bit integer: value = scale * (256 * high + low), both bytes signed. The dot products of integers are exact, so the result of a row does not depend on the rows that are computed together with it.

#include "xmx-compat.hpp"

#include "ggml-common.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <utility>

namespace ggml_sycl_tiles {

using namespace sycl::ext::intel::esimd;
namespace xmx = ggml_sycl_xmx::esimd;

static constexpr int ROWS     = 16;              // of a tile
static constexpr int SEGMENT  = 32;              // inputs of one dpas
static constexpr int SEGMENTS = QK_K / SEGMENT;  // of a block
static constexpr int HALF     = SEGMENT / 2;     // inputs with one scale in Q6_K
static constexpr int HALVES   = QK_K / HALF;

static constexpr int INT16_PEAK = 127 * 256 + 127;  // the high byte stays in -127..127

// 256 activations with one scale
struct packed_block {
    int8_t  bytes[SEGMENTS][2][SEGMENT];  // [segment][high, low]
    int32_t sum[SEGMENTS];                // of the integers
    float   scale;
    int32_t unused[7];
};

// 256 activations with one scale for each 16. The halves of a segment have a row of their own, with zeros in place of the other half: dpas then gives one sum for each scale.
struct packed_halves {
    int8_t  bytes[SEGMENTS][2][2][SEGMENT];  // [segment][half][high, low]
    float   scale[HALVES];
    int32_t sum[HALVES];
};

static_assert(sizeof(packed_block) == 576 && sizeof(packed_halves) == 1152);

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
        simd<uint64_t, 64> part                 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t *>(p + I * 128), props);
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

// every byte of v shifted right by SHIFT, or left if it is negative; the caller masks the bits of the next byte
template <int SHIFT> static ESIMD_INLINE simd<uint32_t, 128> shifted(simd<uint32_t, 128> v) {
    if constexpr (SHIFT > 0) {
        return v >> SHIFT;
    } else if constexpr (SHIFT < 0) {
        return v << -SHIFT;
    } else {
        return v;
    }
}

template <int N> static ESIMD_INLINE float peak_of(simd<float, N> v) {
    return hmax<float>(simd<float, N>(sycl::ext::intel::esimd::abs<float, N>(v)));
}

// v / peak as 16-bit integers in two bytes, returns their sum
template <int N> static ESIMD_INLINE int32_t split(simd<float, N> v, float peak, simd<int8_t, N> & high, simd<int8_t, N> & low) {
    const float      to_int = peak > 0.0f ? INT16_PEAK / peak : 0.0f;
    simd<int32_t, N> i      = convert<int32_t>(simd<float, N>(rnde<float, N>(simd<float, N>(v * to_int))));
    simd<int32_t, N> h      = (i + 128) >> 8;
    high                    = convert<int8_t>(h);
    low                     = convert<int8_t>(simd<int32_t, N>(i - (h << 8)));
    return reduce<int32_t>(i, std::plus<>{});
}

static ESIMD_INLINE simd<float, QK_K> load_block(const float * from) {
    simd<float, QK_K> v;
#pragma unroll
    for (int i = 0; i < QK_K; i += 64) {
        v.template select<64, 1>(i) = block_load<float, 64>(from + i);
    }
    return v;
}

static ESIMD_INLINE void pack(const float * from, packed_block * to) {
    simd<float, QK_K>      v    = load_block(from);
    const float            peak = peak_of<QK_K>(v);
    simd<int8_t, 2 * QK_K> bytes;
    simd<int32_t, 16>      side = 0;
    repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int S = value;
        simd<int8_t, SEGMENT> high, low;
        side[S]                                                       = split<SEGMENT>(v.template select<SEGMENT, 1>(S * SEGMENT), peak, high, low);
        bytes.template select<SEGMENT, 1>(S * 2 * SEGMENT)            = high;
        bytes.template select<SEGMENT, 1>(S * 2 * SEGMENT + SEGMENT) = low;
    });
    side.template bit_cast_view<float>()[SEGMENTS] = peak / INT16_PEAK;
    block_store<uint64_t, 64>(reinterpret_cast<uint64_t *>(to->bytes), bytes.template bit_cast_view<uint64_t>());
    block_store<int32_t, 16>(to->sum, side);
}

// 16 activations as half `half` of a block, `factor` goes into their scale
static ESIMD_INLINE void pack_half(simd<float, HALF> v, int half, float factor, packed_halves * to) {
    const float               peak = peak_of<HALF>(v);
    simd<int8_t, HALF>        high, low;
    const int32_t             sum   = split<HALF>(v, peak, high, low);
    simd<int8_t, 2 * SEGMENT> bytes = 0;
    if (half % 2 == 0) {
        bytes.template select<HALF, 1>(0)       = high;
        bytes.template select<HALF, 1>(SEGMENT) = low;
    } else {
        bytes.template select<HALF, 1>(HALF)           = high;
        bytes.template select<HALF, 1>(SEGMENT + HALF) = low;
    }
    block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(to->bytes[half / 2][half % 2]), bytes.template bit_cast_view<uint32_t>());
    block_store<float, 1>(to->scale + half, simd<float, 1>(peak / INT16_PEAK * factor));
    block_store<int32_t, 1>(to->sum + half, simd<int32_t, 1>(sum));
}

static ESIMD_INLINE void pack(const float * from, packed_halves * to) {
    simd<float, QK_K> v = load_block(from);
#pragma unroll 1
    for (int half = 0; half < HALVES; ++half) {
        pack_half(v.template select<HALF, 1>(half * HALF), half, 1.0f, to);
    }
}

// one block of the activations of T rows
template <int T> struct block_input {
    simd<int8_t, 2 * QK_K> bytes[T];
    simd<int32_t, 16>      side[T];

    ESIMD_INLINE void read(const packed_block * x, simd<uint32_t, T> row, int n_blocks, int block) {
#pragma unroll
        for (int m = 0; m < T; ++m) {
            const packed_block * p = x + (uint32_t) row[m] * n_blocks + block;
            bytes[m]               = load<int8_t, 2 * QK_K>(p->bytes);
            side[m]                = block_load<int32_t, 16>(p->sum);
        }
    }

    ESIMD_INLINE float scale(int m) { return side[m].template bit_cast_view<float>()[SEGMENTS]; }
};

template <int T> struct halves_input {
    simd<int8_t, 4 * QK_K> bytes[T];
    simd<float, HALVES>    scale[T];
    simd<int32_t, HALVES>  sum[T];

    ESIMD_INLINE void read(const packed_halves * x, simd<uint32_t, T> row, int n_blocks, int block) {
#pragma unroll
        for (int m = 0; m < T; ++m) {
            const packed_halves * p = x + (uint32_t) row[m] * n_blocks + block;
            bytes[m]                = load<int8_t, 4 * QK_K>(p->bytes);
            scale[m]                = block_load<float, HALVES>(p->scale);
            sum[m]                  = block_load<int32_t, HALVES>(p->sum);
        }
    }
};

// The registers of one block of a tile. read() loads it, add() adds the dot products of its 16 rows with T rows of activations.

// Q4_K and Q5_K: words of 16-bit scale and min, 6-bit scales and mins, the fifth bits of Q5_K, quants
template <typename block_q_t> struct tile_q45_k {
    static constexpr bool FIVE_BITS = std::is_same_v<block_q_t, block_q5_K>;
    static constexpr int  WORDS     = sizeof(block_q_t) / 4;
    static constexpr int  FIFTH     = 4;
    static constexpr int  QUANTS    = FIVE_BITS ? 12 : 4;

    simd<uint32_t, WORDS * ROWS> data;

    ESIMD_INLINE void read(const uint8_t * tile, int /*n_blocks*/, int block) { data = load_weights<WORDS * ROWS>(tile + (size_t) block * WORDS * ROWS * 4); }

    template <int S> ESIMD_INLINE simd<int8_t, SEGMENT * ROWS> quants() {
        simd<uint32_t, 128> q = shifted<S % 2 * 4>(data.template select<128, 1>((QUANTS + S / 2 * 8) * ROWS)) & 0x0f0f0f0fu;
        if constexpr (FIVE_BITS) {
            q |= shifted<S - 4>(data.template select<128, 1>(FIFTH * ROWS)) & 0x10101010u;
        }
        return q.template bit_cast_view<int8_t>();
    }

    // [segment][row]
    ESIMD_INLINE void codes(simd<uint32_t, SEGMENTS * ROWS> & scale, simd<uint32_t, SEGMENTS * ROWS> & min) {
        simd<uint32_t, ROWS> w0 = data.template select<ROWS, 1>(1 * ROWS);
        simd<uint32_t, ROWS> w1 = data.template select<ROWS, 1>(2 * ROWS);
        simd<uint32_t, ROWS> w2 = data.template select<ROWS, 1>(3 * ROWS);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            scale.template select<ROWS, 1>(k * ROWS)       = (w0 >> (8 * k)) & 0x3f;
            min.template select<ROWS, 1>(k * ROWS)         = (w1 >> (8 * k)) & 0x3f;
            scale.template select<ROWS, 1>((4 + k) * ROWS) = ((w2 >> (8 * k)) & 0x0f) | ((w0 >> (8 * k + 2)) & 0x30);
            min.template select<ROWS, 1>((4 + k) * ROWS)   = ((w2 >> (8 * k + 4)) & 0x0f) | ((w1 >> (8 * k + 2)) & 0x30);
        }
    }

    ESIMD_INLINE simd<float, ROWS> block_scale(int i) {
        return convert<float>(simd<sycl::half, ROWS>(data.template bit_cast_view<sycl::half>().template select<ROWS, 2>(i)));
    }

    template <int T> ESIMD_INLINE void add(block_input<T> & x, simd<float, T * ROWS> & sum) {
        simd<int32_t, 2 * ROWS>         dots[T];  // [high, low][row]
        simd<int32_t, ROWS>             mins[T];
        simd<uint32_t, SEGMENTS * ROWS> scale, min;
        codes(scale, min);
#pragma unroll
        for (int m = 0; m < T; ++m) {
            dots[m] = 0;
            mins[m] = 0;
        }
        repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int S = value;
            simd<int8_t, SEGMENT * ROWS> w = quants<S>();
            simd<int16_t, ROWS>          s = scale.template bit_cast_view<int16_t>().template select<ROWS, 2>(S * 2 * ROWS);
            simd<int16_t, ROWS>          k = min.template bit_cast_view<int16_t>().template select<ROWS, 2>(S * 2 * ROWS);
#pragma unroll
            for (int m = 0; m < T; ++m) {
                simd<int8_t, 2 * SEGMENT> a = x.bytes[m].template select<2 * SEGMENT, 1>(S * 2 * SEGMENT);
                simd<int32_t, 2 * ROWS>   r = xmx::dpas<8, 2, int32_t>(w, a);
                dots[m].template select<ROWS, 1>(0) += r.template select<ROWS, 1>(0) * s;
                dots[m].template select<ROWS, 1>(ROWS) += r.template select<ROWS, 1>(ROWS) * s;
                mins[m] += k * (int32_t) x.side[m][S];
            }
        });
        simd<float, ROWS> d = block_scale(0), dmin = block_scale(1);
#pragma unroll
        for (int m = 0; m < T; ++m) {
            simd<float, 2 * ROWS> f = convert<float>(dots[m]);
            simd<float, ROWS>     v = f.template select<ROWS, 1>(0) * 256.0f + f.template select<ROWS, 1>(ROWS);
            v                       = v * d - convert<float>(mins[m]) * dmin;
            sum.template select<ROWS, 1>(m * ROWS) += v * x.scale(m);
        }
    }

    template <int T> ESIMD_INLINE void add(halves_input<T> & x, simd<float, T * ROWS> & sum) {
        simd<uint32_t, SEGMENTS * ROWS> scale, min;
        simd<float, ROWS>               dots[T], mins[T];
        codes(scale, min);
#pragma unroll
        for (int m = 0; m < T; ++m) {
            dots[m] = 0.0f;
            mins[m] = 0.0f;
        }
        repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int S = value;
            simd<int8_t, SEGMENT * ROWS> w = quants<S>();
            simd<float, ROWS>            s = convert<float>(simd<uint32_t, ROWS>(scale.template select<ROWS, 1>(S * ROWS)));
            simd<float, ROWS>            k = convert<float>(simd<uint32_t, ROWS>(min.template select<ROWS, 1>(S * ROWS)));
#pragma unroll
            for (int m = 0; m < T; ++m) {
                simd<int8_t, 4 * SEGMENT> a     = x.bytes[m].template select<4 * SEGMENT, 1>(S * 4 * SEGMENT);
                simd<int32_t, 4 * ROWS>   r     = xmx::dpas<8, 4, int32_t>(w, a);
                simd<int32_t, ROWS>       dot0  = r.template select<ROWS, 1>(0 * ROWS) * 256 + r.template select<ROWS, 1>(1 * ROWS);
                simd<int32_t, ROWS>       dot1  = r.template select<ROWS, 1>(2 * ROWS) * 256 + r.template select<ROWS, 1>(3 * ROWS);
                const float               x0    = x.scale[m][2 * S], x1 = x.scale[m][2 * S + 1];
                const float               total = x0 * (int32_t) x.sum[m][2 * S] + x1 * (int32_t) x.sum[m][2 * S + 1];
                simd<float, ROWS>         dot   = convert<float>(dot0) * x0 + convert<float>(dot1) * x1;
                dots[m] += dot * s;
                mins[m] += k * total;
            }
        });
        simd<float, ROWS> d = block_scale(0), dmin = block_scale(1);
#pragma unroll
        for (int m = 0; m < T; ++m) {
            sum.template select<ROWS, 1>(m * ROWS) += dots[m] * d - mins[m] * dmin;
        }
    }
};

// Q6_K: words of the low 4 bits of the quants, the high 2 bits, 8-bit scales
struct tile_q6_k {
    static constexpr int WORDS  = sizeof(block_q6_K) / 4;
    static constexpr int HIGH   = 32;
    static constexpr int SCALES = 48;

    simd<uint32_t, WORDS * ROWS> data;
    simd<sycl::half, ROWS>       block_scale;

    ESIMD_INLINE void read(const uint8_t * tile, int n_blocks, int block) {
        const uint8_t * tail = tile + (size_t) n_blocks * WORDS * ROWS * 4;
        data                 = load_weights<WORDS * ROWS>(tile + (size_t) block * WORDS * ROWS * 4);
        simd<uint32_t, ROWS / 2> d = load_weights<ROWS / 2>(tail + block * ROWS * sizeof(sycl::half));
        block_scale                = d.template bit_cast_view<sycl::half>();
    }

    // quant + 32
    template <int S> ESIMD_INLINE simd<int8_t, SEGMENT * ROWS> quants() {
        simd<uint32_t, 128> low  = shifted<S % 4 / 2 * 4>(data.template select<128, 1>((S / 4 * 2 + S % 2) * 8 * ROWS));
        simd<uint32_t, 128> high = shifted<S % 4 * 2 - 4>(data.template select<128, 1>((HIGH + S / 4 * 8) * ROWS));
        simd<uint32_t, 128> q    = (low & 0x0f0f0f0fu) | (high & 0x30303030u);
        return q.template bit_cast_view<int8_t>();
    }

    ESIMD_INLINE simd<int8_t, ROWS> scale(int half) {
        return data.template bit_cast_view<int8_t>().template select<ROWS, 4>((SCALES + half / 4) * ROWS * 4 + half % 4);
    }

    template <int T> ESIMD_INLINE void add(block_input<T> & x, simd<float, T * ROWS> & sum) {
        simd<int32_t, 2 * ROWS> dots[T];  // [high, low][row]
#pragma unroll
        for (int m = 0; m < T; ++m) {
            dots[m] = 0;
        }
        // the bytes of the first half of a segment
        simd<uint32_t, SEGMENT / 2> first = 0;
        first.template select<4, 1>(0)    = ~0u;
        first.template select<4, 1>(8)    = ~0u;
        repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int S = value;
            simd<int8_t, SEGMENT * ROWS> w = quants<S>() - int8_t(32);
            simd<int16_t, ROWS>          s0 = scale(2 * S), s1 = scale(2 * S + 1);
#pragma unroll
            for (int m = 0; m < T; ++m) {
                simd<uint32_t, SEGMENT / 2> both = x.bytes[m].template bit_cast_view<uint32_t>().template select<SEGMENT / 2, 1>(S * SEGMENT / 2);
                simd<uint32_t, SEGMENT>     a;
                a.template select<SEGMENT / 2, 1>(0)           = both & first;
                a.template select<SEGMENT / 2, 1>(SEGMENT / 2) = both & ~first;
                simd<int8_t, 4 * SEGMENT> halves               = a.template bit_cast_view<int8_t>();
                simd<int32_t, 4 * ROWS>   r                    = xmx::dpas<8, 4, int32_t>(w, halves);
                dots[m].template select<ROWS, 1>(0) += r.template select<ROWS, 1>(0 * ROWS) * s0;
                dots[m].template select<ROWS, 1>(ROWS) += r.template select<ROWS, 1>(1 * ROWS) * s0;
                dots[m].template select<ROWS, 1>(0) += r.template select<ROWS, 1>(2 * ROWS) * s1;
                dots[m].template select<ROWS, 1>(ROWS) += r.template select<ROWS, 1>(3 * ROWS) * s1;
            }
        });
        simd<float, ROWS> d = convert<float>(block_scale);
#pragma unroll
        for (int m = 0; m < T; ++m) {
            simd<float, 2 * ROWS> f = convert<float>(dots[m]);
            simd<float, ROWS>     v = f.template select<ROWS, 1>(0) * 256.0f + f.template select<ROWS, 1>(ROWS);
            sum.template select<ROWS, 1>(m * ROWS) += v * d * x.scale(m);
        }
    }

    template <int T> ESIMD_INLINE void add(halves_input<T> & x, simd<float, T * ROWS> & sum) {
        simd<float, ROWS> dots[T];
#pragma unroll
        for (int m = 0; m < T; ++m) {
            dots[m] = 0.0f;
        }
        repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int S = value;
            simd<int8_t, SEGMENT * ROWS> w  = quants<S>();
            simd<float, ROWS>            s0 = convert<float>(scale(2 * S)), s1 = convert<float>(scale(2 * S + 1));
#pragma unroll
            for (int m = 0; m < T; ++m) {
                simd<int8_t, 4 * SEGMENT> a    = x.bytes[m].template select<4 * SEGMENT, 1>(S * 4 * SEGMENT);
                simd<int32_t, 4 * ROWS>   r    = xmx::dpas<8, 4, int32_t>(w, a);
                simd<int32_t, ROWS>       dot0 = r.template select<ROWS, 1>(0 * ROWS) * 256 + r.template select<ROWS, 1>(1 * ROWS) - 32 * (int32_t) x.sum[m][2 * S];
                simd<int32_t, ROWS>       dot1 = r.template select<ROWS, 1>(2 * ROWS) * 256 + r.template select<ROWS, 1>(3 * ROWS) - 32 * (int32_t) x.sum[m][2 * S + 1];
                dots[m] += convert<float>(dot0) * (float) x.scale[m][2 * S] * s0;
                dots[m] += convert<float>(dot1) * (float) x.scale[m][2 * S + 1] * s1;
            }
        });
        simd<float, ROWS> d = convert<float>(block_scale);
#pragma unroll
        for (int m = 0; m < T; ++m) {
            sum.template select<ROWS, 1>(m * ROWS) += dots[m] * d;
        }
    }
};

template <typename block_q_t> struct tile_of {
    using block_t = block_q_t;
    using type    = std::conditional_t<std::is_same_v<block_q_t, block_q6_K>, tile_q6_k, tile_q45_k<block_q_t>>;
};

// An ESIMD kernel with GRF registers for each thread
template <int GRF, int DIMS, typename F> struct esimd_kernel {
    F body;

    void operator()(sycl::nd_item<DIMS> it) const SYCL_ESIMD_KERNEL { body(it); }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<GRF> };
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

// Moves a weight in the GGUF layout into tiles, in place. n_blocks is the length of a row.
template <typename block_q_t> static void launch_to_tiles(sycl::queue & q, block_q_t * data, size_t n_tiles, int n_blocks) {
    constexpr int WORDS = sizeof(block_q_t) / sizeof(uint32_t);
    constexpr int TEAM  = 256;
    const int     n     = ROWS * n_blocks;  // blocks of a tile
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<block_q_t, 1> gguf(n, cgh);
        cgh.parallel_for(sycl::nd_range<1>(n_tiles * TEAM, TEAM), [=](sycl::nd_item<1> it) {
            block_q_t * tile = data + it.get_group(0) * n;
            for (int i = it.get_local_id(0); i < n; i += TEAM) {
                gguf[i] = tile[i];
            }
            sycl::group_barrier(it.get_group());
            uint32_t *   words = reinterpret_cast<uint32_t *>(tile);
            sycl::half * tail  = reinterpret_cast<sycl::half *>(words + n * WORDS);
            for (int i = it.get_local_id(0); i < n; i += TEAM) {
                const int               row = i / n_blocks, block = i % n_blocks;
                const sycl::half * from = reinterpret_cast<const sycl::half *>(&gguf[i]);
                for (int w = 0; w < WORDS; ++w) {
                    words[(block * WORDS + w) * ROWS + row] = sycl::bit_cast<uint32_t>(sycl::half2(from[2 * w], from[2 * w + 1]));
                }
                if constexpr (sizeof(block_q_t) % sizeof(uint32_t) != 0) {
                    tail[block * ROWS + row] = from[2 * WORDS];
                }
            }
        });
    });
}

}  // namespace ggml_sycl_tiles

#endif  // GGML_SYCL_TILES_HPP
