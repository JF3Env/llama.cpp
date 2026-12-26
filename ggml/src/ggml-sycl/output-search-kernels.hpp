#ifndef GGML_SYCL_OUTPUT_SEARCH_KERNELS_HPP
#define GGML_SYCL_OUTPUT_SEARCH_KERNELS_HPP

// The K best rows of the output matrix for each token, without the exact scores of all rows.
//
// A sketch holds each row, minus the mean row, with 2 bits for a weight. Random signs and a Hadamard transform come first. They spread a row and the inputs over all columns, so the error of a score has a normal distribution, and its width is known for each row (RaBitQ, arXiv 2405.12497). The search has five launches:
//  - rotate: the same transform for the inputs, as 8-bit integers
//  - scan: the score of each row from the sketch, plus SIGMAS times the width of its error
//  - select: the exact scores of the seeds, some of the best rows of the scan, give a limit that the K-th best score reaches. The candidates are all rows that can reach it too.
//  - score: the exact scores of the candidates
//  - sort: the K best of them
// A row of the answer is lost only if its error is larger than SIGMAS widths: for 5 this is one case in 3 million.

#include "xe2.hpp"

#include "ggml-common.h"

#include <limits>

namespace ggml_sycl_output_search {

using namespace ggml_sycl_xe2;
namespace xmx = ggml_sycl_xmx::esimd;

static constexpr int INPUTS     = 2048;          // of a row
static constexpr int TOKENS     = 8;             // of a scan
static constexpr int ROWS       = 16;            // of a tile, the lanes of one dpas
static constexpr int TILES      = 4;             // of a block
static constexpr int BLOCK      = TILES * ROWS;  // rows of one thread
static constexpr int SEGMENT    = 32;            // inputs of one dpas
static constexpr int STAGE      = 128;           // inputs of one message for a tile
static constexpr int SEGMENTS   = STAGE / SEGMENT;
static constexpr int STAGES     = INPUTS / STAGE;
static constexpr int TILE_WORDS = STAGE * ROWS / 16;  // of a stage
static constexpr int ROW_WORDS  = INPUTS / 16;

static constexpr int MAX_K      = 64;
static constexpr int TEAM       = 32;     // threads that select for one token
static constexpr int PART       = 128;    // blocks of one of them
static constexpr int MAX_SEEDS  = 4;      // of one of them
static constexpr int SCORERS    = 1024;   // threads that score the candidates of all tokens
static constexpr int MIN_ROWS   = TEAM * MAX_SEEDS * BLOCK;
static constexpr int MAX_ROWS   = TEAM * PART * BLOCK;

// The scan gives 16-bit codes: MIDDLE + score / length of the inputs * unit of the sketch
static constexpr int MIDDLE = 32768;

struct sketch {
    uint32_t *   bits;   // [block][stage][tile][input / 16][row], a word holds 16 inputs
    sycl::half * rows;   // [block][scale, error][row], in codes
    float *      mean;   // [input]
    uint32_t *   signs;  // [input / 32]
    float *      unit;
    int          n_rows;

    static constexpr size_t bytes(int n_rows) {
        return (size_t) n_rows * (ROW_WORDS * sizeof(uint32_t) + 2 * sizeof(sycl::half)) + INPUTS * sizeof(float) + INPUTS / 8 + sizeof(float);
    }

    sketch(void * data, int n_rows) : n_rows(n_rows) {
        bits  = static_cast<uint32_t *>(data);
        rows  = reinterpret_cast<sycl::half *>(bits + (size_t) n_rows * ROW_WORDS);
        mean  = reinterpret_cast<float *>(rows + (size_t) n_rows * 2);
        signs = reinterpret_cast<uint32_t *>(mean + INPUTS);
        unit  = reinterpret_cast<float *>(signs + INPUTS / 32);
    }
};

// memory of a search for up to TOKENS tokens
struct workspace {
    struct token_values {
        float    scale[TOKENS];
        float    offset[TOKENS];
        float    to_code[TOKENS];
        float    mean[TOKENS];
        float    limit[TOKENS];
        uint32_t n_candidates[TOKENS];
    };

    int8_t *       inputs;  // [segment][token][input]
    token_values * tokens;
    uint32_t *     tops;    // [token][thread][block / TEAM], the best row of a block: code << 16 | row
    uint32_t *     rows;    // [token][n_listed], the seeds, then the candidates
    float *        scores;  // [token][n_listed]
    uint16_t *     codes;   // [token][row]
    int            n_rows;
    int            n_listed;

    // every row can be a candidate, for example if all inputs are 0
    static constexpr int listed(int n_rows) { return TEAM * MAX_SEEDS + n_rows; }

    static constexpr size_t bytes(int n_rows, int n_tokens) {
        return INPUTS * TOKENS + sizeof(token_values) + (size_t) n_tokens * ((TEAM * PART + 2 * listed(n_rows)) * sizeof(uint32_t) + n_rows * sizeof(uint16_t));
    }

    workspace(void * data, int n_rows, int n_tokens) : n_rows(n_rows), n_listed(listed(n_rows)) {
        inputs = static_cast<int8_t *>(data);
        tokens = reinterpret_cast<token_values *>(inputs + INPUTS * TOKENS);
        tops   = reinterpret_cast<uint32_t *>(tokens + 1);
        rows   = tops + n_tokens * TEAM * PART;
        scores = reinterpret_cast<float *>(rows + n_tokens * n_listed);
        codes  = reinterpret_cast<uint16_t *>(scores + n_tokens * n_listed);
    }
};

static constexpr int seeds_of_thread(int k) { return (2 * k + TEAM - 1) / TEAM; }

// Q6_K in the reordered layout: the low bits of all blocks, the high bits, the scales of 16 inputs, the scales of the blocks
struct q6_k_matrix {
    static constexpr int BLOCKS = INPUTS / QK_K;  // of a row
    static constexpr int HALF   = 16;             // inputs with one scale

    const uint32_t *   low;
    const uint32_t *   high;
    const int8_t *     scales;
    const sycl::half * blocks;

    q6_k_matrix(const void * data, int n_rows) {
        const size_t n = (size_t) n_rows * BLOCKS;
        low            = static_cast<const uint32_t *>(data);
        high           = low + n * (QK_K / 8);
        scales         = reinterpret_cast<const int8_t *>(high + n * (QK_K / 16));
        blocks         = reinterpret_cast<const sycl::half *>(scales + n * (QK_K / HALF));
    }

    struct row {
        simd<uint32_t, INPUTS / 8>  low;
        simd<uint32_t, INPUTS / 16> high;
        simd<float, INPUTS / HALF>  scale;

        ESIMD_INLINE row(const q6_k_matrix & m, uint32_t index) {
            const size_t block = (size_t) index * BLOCKS;
            low                = load<uint32_t, INPUTS / 8>(m.low + block * (QK_K / 8));
            high               = load<uint32_t, INPUTS / 16>(m.high + block * (QK_K / 16));
            scale              = convert<float>(load<int8_t, INPUTS / HALF>(m.scales + block * (QK_K / HALF)));

            simd<float, BLOCKS> of_block = convert<float>(load<sycl::half, BLOCKS>(m.blocks + block));
            repeat<BLOCKS>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int B = value;
                scale.template select<QK_K / HALF, 1>(B * (QK_K / HALF)) *= 0.25f * (float) of_block[B];
            });
        }

        // 4 * weight / scale of 128 inputs
        template <int P> ESIMD_INLINE simd<int8_t, 128> quants() {
            simd<uint32_t, 16> l = low.template select<16, 1>(P * 16);
            simd<uint32_t, 8>  h = high.template select<8, 1>(P * 8);
            simd<uint32_t, 32> q;
            q.template select<16, 1>(0)  = (l << 2) & 0x3c3c3c3cu;
            q.template select<16, 1>(16) = (l >> 2) & 0x3c3c3c3cu;
            q.template select<8, 1>(0) |= (h << 6) & 0xc0c0c0c0u;
            q.template select<8, 1>(8) |= (h << 4) & 0xc0c0c0c0u;
            q.template select<8, 1>(16) |= (h << 2) & 0xc0c0c0c0u;
            q.template select<8, 1>(24) |= h & 0xc0c0c0c0u;
            q ^= 0x80808080u;
            return q.template bit_cast_view<int8_t>();
        }

        // f(first input, 16 quants, their scale)
        template <typename F> ESIMD_INLINE void each(const F & f) {
            repeat<INPUTS / 128>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int     P = value;
                simd<int8_t, 128> q = quants<P>();
                repeat<128 / HALF>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int H = value;
                    f(std::integral_constant<int, P * 128 + H * HALF>{}, simd<float, HALF>(convert<float>(simd<int8_t, HALF>(q.template select<HALF, 1>(H * HALF)))), (float) scale[P * (128 / HALF) + H]);
                });
            });
        }

        ESIMD_INLINE float dot(simd<float, INPUTS> & x) {
            simd<float, HALF> sum = 0.0f;
            each([&](auto value, simd<float, HALF> q, float s) SYCL_ESIMD_FUNCTION {
                constexpr int I = value;
                q *= x.template select<HALF, 1>(I);
                sum += q * s;
            });
            return reduce<float>(sum, std::plus<>{});
        }
    };

    ESIMD_INLINE void prefetch_row(uint32_t index) const {
        const auto   props = properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached> };
        const size_t block = (size_t) index * BLOCKS;
        prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t *>(low + block * (QK_K / 8)), props);
        prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t *>(low + block * (QK_K / 8) + 128), props);
        prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t *>(high + block * (QK_K / 16)), props);
        prefetch<uint64_t, 16>(reinterpret_cast<const uint64_t *>(scales + block * (QK_K / HALF)), props);
        prefetch<uint32_t, 4>(reinterpret_cast<const uint32_t *>(blocks + block), props);
    }
};

// Random signs, then a Hadamard transform. The length of v does not change.
static ESIMD_INLINE void rotate(simd<float, INPUTS> & v, const uint32_t * signs) {
    simd<uint32_t, INPUTS / 32> flip = block_load<uint32_t, INPUTS / 32>(signs);
    repeat<INPUTS / 16>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int   I = value;
        simd<float, 16> a = v.template select<16, 1>(I * 16);
        a.merge(-a, unpack_mask<16>((uint32_t) flip[I / 2] >> (I % 2 * 16)));
        repeat<4>([&](auto) SYCL_ESIMD_FUNCTION {
            simd<float, 16> b;
            b.template select<8, 1>(0) = a.template select<8, 2>(0) + a.template select<8, 2>(1);
            b.template select<8, 1>(8) = a.template select<8, 2>(0) - a.template select<8, 2>(1);
            a                          = b;
        });
        v.template select<16, 1>(I * 16) = a * 0.022097086912079608f;  // 1 / sqrt(INPUTS)
    });
    static_assert(INPUTS == 16 << 7);
    repeat<7>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int STEP = 1 << value;  // registers
        repeat<INPUTS / 32>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int   AT                       = (value / STEP * 2 * STEP + value % STEP) * 16;
            simd<float, 16> a                        = v.template select<16, 1>(AT);
            simd<float, 16> b                        = v.template select<16, 1>(AT + STEP * 16);
            v.template select<16, 1>(AT)             = a + b;
            v.template select<16, 1>(AT + STEP * 16) = a - b;
        });
    });
}

// the sum of f(index, 16 values) over v
template <typename F> static ESIMD_INLINE float sum_of(simd<float, INPUTS> & v, const F & f) {
    simd<float, 16> sum = 0.0f;
    repeat<INPUTS / 16>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int   I = value;
        simd<float, 16> a = v.template select<16, 1>(I * 16);
        sum += f(value, a);
    });
    return reduce<float>(sum, std::plus<>{});
}

static ESIMD_INLINE float power_of(simd<float, INPUTS> & v) {
    return sum_of(v, [](auto, simd<float, 16> a) SYCL_ESIMD_FUNCTION { return simd<float, 16>(a * a); });
}

// The mean row in two launches: n_parts sums of n_rows / n_parts rows, then their sum
template <typename matrix_t> static void launch_mean(sycl::queue & q, const matrix_t & m, const sketch & s, float * parts, int n_parts) {
    launch<256>(q, sycl::range<1>(n_parts), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int           part = it.get_global_id(0);
        simd<float, INPUTS> sum  = 0.0f;
        for (int r = part; r < s.n_rows; r += n_parts) {
            typename matrix_t::row row(m, r);
            row.each([&](auto value, simd<float, 16> w, float scale) SYCL_ESIMD_FUNCTION {
                constexpr int I = value;
                sum.template select<16, 1>(I) += w * scale;
            });
        }
        repeat<INPUTS / 64>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int I = value * 64;
            block_store<float, 64>(parts + (size_t) part * INPUTS + I, simd<float, 64>(sum.template select<64, 1>(I)));
        });
    });
    launch<256>(q, sycl::range<1>(INPUTS / 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int       at  = it.get_global_id(0) * 64;
        simd<float, 64> sum = 0.0f;
        for (int part = 0; part < n_parts; ++part) {
            sum += block_load<float, 64>(parts + (size_t) part * INPUTS + at);
        }
        block_store<float, 64>(s.mean + at, sum / (float) s.n_rows);
    });
}

// row - mean row, rotated
template <typename matrix_t> static ESIMD_INLINE simd<float, INPUTS> centered_row(const matrix_t & m, const sketch & s, int r) {
    simd<float, INPUTS>    v = load<float, INPUTS>(s.mean);
    typename matrix_t::row row(m, r);
    row.each([&](auto value, simd<float, 16> w, float scale) SYCL_ESIMD_FUNCTION {
        constexpr int I             = value;
        v.template select<16, 1>(I) = w * scale - v.template select<16, 1>(I);
    });
    rotate(v, s.signs);
    return v;
}

// The length of each centered row. No score is larger than the longest one times the length of the inputs.
template <typename matrix_t> static void launch_lengths(sycl::queue & q, const matrix_t & m, const sketch & s, float * lengths) {
    launch<256>(q, sycl::range<1>(s.n_rows), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int           r = it.get_global_id(0);
        simd<float, INPUTS> v = centered_row(m, s, r);
        block_store<float, 1>(lengths + r, simd<float, 1>(sycl::ext::intel::esimd::sqrt(power_of(v))));
    });
}

template <typename matrix_t> static void launch_sketch(sycl::queue & q, const matrix_t & m, const sketch & s) {
    launch<256>(q, sycl::range<1>(s.n_rows), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int           r     = it.get_global_id(0);
        simd<float, INPUTS> v     = centered_row(m, s, r);
        const float         power = power_of(v);

        // the levels -1.5, -0.5, 0.5 and 1.5 with the best step for a normal distribution
        const float               to_level    = power > 0.0f ? 1.0f / (0.9957f * sycl::ext::intel::esimd::sqrt(power / INPUTS)) : 0.0f;
        float                     level_power = 0.0f;
        simd<uint32_t, ROW_WORDS> words;
        const float               dot = sum_of(v, [&](auto value, simd<float, 16> a) SYCL_ESIMD_FUNCTION {
            constexpr int      I     = value;
            simd<float, 16>    level = max<float, 16>(min<float, 16>(simd<float, 16>(rndd<float, 16>(simd<float, 16>(a * to_level))), 1.0f), -2.0f);
            simd<uint32_t, 16> code  = convert<int32_t>(level) & 3, shift(0, 2);
            words[I]                 = reduce<uint32_t>(simd<uint32_t, 16>(code << shift), std::plus<>{});
            level += 0.5f;
            level_power += reduce<float>(simd<float, 16>(level * level), std::plus<>{});
            return simd<float, 16>(level * a);
        });
        const float scale = dot > 0.0f ? power / dot : 0.0f;
        const float error = sycl::ext::intel::esimd::sqrt(sycl::ext::intel::esimd::max<float>(scale * scale * level_power - power, 0.0f) / (INPUTS - 1));

        constexpr int     STAGE_WORDS = STAGE / 16;
        uint32_t *        block       = s.bits + (size_t) (r / BLOCK) * BLOCK * ROW_WORDS;
        simd<uint32_t, STAGE_WORDS> at(0, ROWS);
        at = (at + r % BLOCK / ROWS * TILE_WORDS + r % ROWS) * sizeof(uint32_t);
        repeat<STAGES>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int S = value;
            scatter<uint32_t, STAGE_WORDS>(block + S * TILES * TILE_WORDS, at, simd<uint32_t, STAGE_WORDS>(words.template select<STAGE_WORDS, 1>(S * STAGE_WORDS)));
        });

        const float       unit = block_load<float, 1>(s.unit)[0];
        simd<float, 2>    values;
        simd<uint32_t, 2> to(r % BLOCK * sizeof(sycl::half), BLOCK * sizeof(sycl::half));
        values[0] = scale * unit;
        values[1] = error * unit;
        scatter<sycl::half, 2>(s.rows + (size_t) (r / BLOCK) * 2 * BLOCK, to, simd<sycl::half, 2>(convert<sycl::half>(values)));
    });
}

static void launch_rotate(sycl::queue & q, const sketch & s, const token_inputs & x, const workspace & to) {
    launch<256>(q, sycl::range<1>(TOKENS), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int           t   = it.get_global_id(0);
        simd<float, INPUTS> v   = 0.0f;
        simd<float, 16>     dot = 0.0f, power = 0.0f, high = 0.0f, sum = 0.0f;
        if (t < x.n_tokens) {
            v = load<float, INPUTS>(x.data + t * x.stride);
            repeat<INPUTS / 256>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int    P    = value * 256;
                simd<float, 256> mean = load<float, 256>(s.mean + P);
                repeat<16>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int   I = value * 16;
                    simd<float, 16> a = v.template select<16, 1>(P + I);
                    power += a * a;
                    dot += a * mean.template select<16, 1>(I);
                });
            });
            rotate(v, s.signs);
            repeat<INPUTS / 16>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int I = value;
                high            = max<float, 16>(high, simd<float, 16>(sycl::ext::intel::esimd::abs<float, 16>(simd<float, 16>(v.template select<16, 1>(I * 16)))));
            });
        }
        const float peak   = hmax<float>(high);
        const float to_int = peak > 0.0f ? 127.0f / peak : 0.0f;
        repeat<INPUTS / SEGMENT>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int         S     = value;
            simd<float, SEGMENT>  i     = rnde<float, SEGMENT>(simd<float, SEGMENT>(v.template select<SEGMENT, 1>(S * SEGMENT) * to_int));
            simd<int8_t, SEGMENT> bytes = convert<int8_t>(i);
            sum += i.template select<16, 1>(0) + i.template select<16, 1>(16);
            block_store<uint32_t, SEGMENT / 4>(reinterpret_cast<uint32_t *>(to.inputs + (S * TOKENS + t) * SEGMENT), bytes.template bit_cast_view<uint32_t>());
        });

        // scale, offset, to_code, mean
        simd<float, 4> values = 0.0f;
        if (peak > 0.0f) {
            const float length = sycl::ext::intel::esimd::sqrt((float) reduce<float>(power, std::plus<>{}));
            values[0]          = peak / 127.0f / length;
            values[1]          = 0.5f * reduce<float>(sum, std::plus<>{});
            values[2]          = block_load<float, 1>(s.unit)[0] / length;
            values[3]          = reduce<float>(dot, std::plus<>{});
        }
        simd<uint32_t, 4> at(t * sizeof(float), TOKENS * sizeof(float));
        scatter<float, 4>(reinterpret_cast<float *>(to.tokens), at, values);
    });
}

static void launch_scan(sycl::queue & q, const sketch & s, const workspace & w, int n_tokens, float sigmas) {
    launch<256>(q, sycl::range<1>(s.n_rows / BLOCK), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        struct stage {
            simd<uint32_t, TILES * TILE_WORDS>        bits;
            simd<int8_t, SEGMENTS * TOKENS * SEGMENT> inputs;
        };
        const int        block = it.get_global_id(0);
        const uint32_t * bits  = s.bits + (size_t) block * BLOCK * ROW_WORDS;

        simd<int32_t, TILES * TOKENS * ROWS> dots = 0;
        stage                                stages[2];
        const auto read = [&](stage & to, int at) SYCL_ESIMD_FUNCTION {
            to.bits   = load_weights<TILES * TILE_WORDS>(bits + at * TILES * TILE_WORDS);
            to.inputs = load<int8_t, SEGMENTS * TOKENS * SEGMENT>(w.inputs + at * SEGMENTS * TOKENS * SEGMENT);
        };
        const auto use = [&](stage & from) SYCL_ESIMD_FUNCTION {
            repeat<TILES * SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
                using type                       = sycl::ext::intel::esimd::xmx::dpas_argument_type;
                constexpr int                  T = value / SEGMENTS, S = value % SEGMENTS;
                simd<int32_t, TOKENS * ROWS>   sum = dots.template select<TOKENS * ROWS, 1>(T * TOKENS * ROWS);
                simd<uint32_t, 2 * ROWS>       b   = from.bits.template select<2 * ROWS, 1>(T * TILE_WORDS + S * 2 * ROWS);
                simd<int8_t, TOKENS * SEGMENT> x   = from.inputs.template select<TOKENS * SEGMENT, 1>(S * TOKENS * SEGMENT);
                dots.template select<TOKENS * ROWS, 1>(T * TOKENS * ROWS) = xmx::dpas<8, TOKENS, int32_t, int32_t, uint32_t, int8_t, type::s2, type::s8>(sum, b, x);
            });
        };
        // one stage is on its way while the other one is used
        read(stages[0], 0);
        for (int at = 0; at < STAGES; at += 2) {
            read(stages[1], at + 1);
            use(stages[0]);
            if (at + 2 < STAGES) {
                read(stages[0], at + 2);
            }
            use(stages[1]);
        }

        simd<float, 2 * BLOCK>  of_row   = convert<float>(load<sycl::half, 2 * BLOCK>(s.rows + (size_t) block * 2 * BLOCK));
        simd<float, 2 * TOKENS> of_token = block_load<float, 2 * TOKENS>(w.tokens->scale);
        simd<uint32_t, TOKENS>  tops;
        repeat<TOKENS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int         T     = value;
            const float           scale = of_token[T], offset = of_token[TOKENS + T];
            simd<uint32_t, BLOCK> codes, index(0, 1);
            repeat<TILES>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int     I = value;
                simd<float, ROWS> v = convert<float>(simd<int32_t, ROWS>(dots.template select<ROWS, 1>((I * TOKENS + T) * ROWS)));
                v                   = (v + offset) * scale * of_row.template select<ROWS, 1>(I * ROWS) + of_row.template select<ROWS, 1>(BLOCK + I * ROWS) * sigmas;
                v                   = max<float, ROWS>(min<float, ROWS>(simd<float, ROWS>(v + (float) (MIDDLE + 1)), 65535.0f), 0.0f);
                codes.template select<ROWS, 1>(I * ROWS) = convert<uint32_t>(v);
            });
            if (T < n_tokens) {
                simd<uint16_t, BLOCK> packed = convert<uint16_t>(codes);
                block_store<uint32_t, BLOCK / 2>(reinterpret_cast<uint32_t *>(w.codes + (size_t) T * w.n_rows + block * BLOCK), packed.template bit_cast_view<uint32_t>());
            }
            tops[T] = hmax<uint32_t>(simd<uint32_t, BLOCK>((codes << 16) | index));
        });
        // the good rows have neighbours, so the blocks go round the threads of the selection
        simd<uint32_t, TOKENS> token(0, 1);
        simd<uint32_t, TOKENS> at((block % TEAM * PART + block / TEAM) * sizeof(uint32_t), TEAM * PART * sizeof(uint32_t));
        scatter<uint32_t, TOKENS>(w.tops, at, tops, token < (uint32_t) n_tokens);
    });
}

// The rows of the seeds with their scores, and the rows of the candidates. A team of threads works for one token.
template <typename matrix_t> static void launch_select(sycl::queue & q, const matrix_t & m, const token_inputs & x, const workspace & w, int k) {
    constexpr int COUNT = TEAM * MAX_SEEDS * sizeof(float);  // in local memory, behind the scores of the seeds
    const int     n_seeds = seeds_of_thread(k);
    launch<256>(q, sycl::nd_range<1>(x.n_tokens * TEAM, TEAM), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<COUNT + sizeof(uint32_t)>();
        constexpr float NONE   = -std::numeric_limits<float>::infinity();
        const uint32_t  t      = it.get_group(0), member = it.get_local_id(0);
        uint32_t *      rows   = w.rows + t * w.n_listed;
        float *         scores = w.scores + t * w.n_listed;

        // code << 16 | block / TEAM << 6 | row
        simd<uint32_t, PART> lane(0, 1);
        simd<uint32_t, PART> tops = load<uint32_t, PART>(w.tops + (t * TEAM + member) * PART);
        tops |= lane << 6;
        tops.merge(simd<uint32_t, PART>(0), (lane * TEAM + member) * BLOCK >= (uint32_t) w.n_rows);

        simd<uint32_t, MAX_SEEDS> seeds = ~0u;
        simd<float, MAX_SEEDS>    found = NONE;
        {
            simd<float, INPUTS>  v    = load<float, INPUTS>(x.data + t * x.stride);
            simd<uint32_t, PART> left = tops;
            for (int i = 0; i < n_seeds; ++i) {
                const uint32_t top = hmax<uint32_t>(left);
                left.merge(simd<uint32_t, PART>(0), left == top);
                const uint32_t         r = ((top >> 6 & (PART - 1)) * TEAM + member) * BLOCK + (top & (BLOCK - 1));
                typename matrix_t::row row(m, r);
                const float            score = row.dot(v);
                seeds.select<1, 1>(i)        = r;
                found.select<1, 1>(i)        = score;
                block_store<uint32_t, 1>(rows + member * n_seeds + i, simd<uint32_t, 1>(r));
                block_store<float, 1>(scores + member * n_seeds + i, simd<float, 1>(score));
            }
        }
        slm_block_store<float, MAX_SEEDS>(member * MAX_SEEDS * sizeof(float), found);
        if (member == 0) {
            slm_block_store<uint32_t, 1>(COUNT, simd<uint32_t, 1>(0));
        }
        barrier();

        // the K-th best of the seeds of the team
        simd<float, MAX_SEEDS * TEAM> all;
        repeat<MAX_SEEDS * TEAM / 64>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int I               = value * 64;
            all.template select<64, 1>(I) = slm_block_load<float, 64>(I * sizeof(float));
        });
        float limit = hmax<float>(all);
        for (int i = 1; i < k; ++i) {
            all.merge(simd<float, MAX_SEEDS * TEAM>(NONE), all == limit);
            limit = hmax<float>(all);
        }
        const float    code = (limit - block_load<float, 1>(w.tokens->mean + t)[0]) * block_load<float, 1>(w.tokens->to_code + t)[0] + (float) MIDDLE;
        const uint32_t floor = code > 1.0f ? (code < 65535.0f ? (uint32_t) code : 65535u) : 1u;

        constexpr int         BATCH = 32, AHEAD = 8;
        simd<uint32_t, BATCH> batch;
        uint32_t              n_batch = 0;
        const auto            append  = [&]() SYCL_ESIMD_FUNCTION {
            const uint32_t at = slm_atomic_update<atomic_op::add, uint32_t, 1>(simd<uint32_t, 1>(COUNT), simd<uint32_t, 1>(n_batch))[0];
            simd<uint32_t, BATCH> index(0, 1);
            scatter<uint32_t, BATCH>(rows + TEAM * n_seeds + at, index * (uint32_t) sizeof(uint32_t), batch, index < n_batch);
            n_batch = 0;
        };
        const auto add = [&](uint32_t r) SYCL_ESIMD_FUNCTION {
            if (!(seeds == r).any()) {
                batch.select<1, 1>(n_batch++) = r;
                if (n_batch == BATCH) {
                    append();
                }
            }
        };
        // a bit for each block with a row above the floor
        simd<uint32_t, PART / 32> open;
        repeat<PART / 32>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int      I            = value;
            simd<uint32_t, 32> of_block     = tops.template select<32, 1>(I * 32);
            open.template select<1, 1>(I) = pack_mask(simd_mask<32>((of_block >> 16) >= floor));
        });
        for (int word = 0; word < PART / 32;) {
            simd<uint32_t, AHEAD> first_row;
            int                   n_ahead = 0;
            while (n_ahead < AHEAD && word < PART / 32) {
                const uint32_t bits = open[word];
                if (bits == 0) {
                    ++word;
                    continue;
                }
                first_row.select<1, 1>(n_ahead++) = ((word * 32 + fbl(bits)) * TEAM + member) * BLOCK;
                open.select<1, 1>(word)           = bits & (bits - 1);
            }
            simd<uint32_t, AHEAD * BLOCK / 2> codes;
            repeat<AHEAD>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int A = value;
                if (A < n_ahead) {
                    codes.template select<BLOCK / 2, 1>(A * BLOCK / 2) = block_load<uint32_t, BLOCK / 2>(reinterpret_cast<const uint32_t *>(w.codes + (size_t) t * w.n_rows + (uint32_t) first_row[A]));
                }
            });
            repeat<AHEAD * BLOCK / 32>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int A = value * 32 / BLOCK, FIRST = value * 32 % BLOCK;
                if (A < n_ahead) {
                    simd<uint16_t, 32> of_row = codes.template bit_cast_view<uint16_t>().template select<32, 1>(value * 32);
                    for (uint32_t bits = pack_mask(simd_mask<32>(of_row >= (uint16_t) floor)); bits != 0; bits &= bits - 1) {
                        add((uint32_t) first_row[A] + FIRST + fbl(bits));
                    }
                }
            });
        }
        if (n_batch > 0) {
            append();
        }
        barrier();
        if (member == 0) {
            block_store<uint32_t, 1>(w.tokens->n_candidates + t, slm_block_load<uint32_t, 1>(COUNT));
            block_store<float, 1>(w.tokens->limit + t, simd<float, 1>(limit));
        }
    });
}

// the threads share the candidates of all tokens
template <typename matrix_t> static void launch_score(sycl::queue & q, const matrix_t & m, const token_inputs & x, const workspace & w, int k) {
    const int n_seeds = TEAM * seeds_of_thread(k);
    launch<256>(q, sycl::range<1>(SCORERS), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        simd<uint32_t, TOKENS> counts = block_load<uint32_t, TOKENS>(w.tokens->n_candidates), index(0, 1);
        counts.merge(simd<uint32_t, TOKENS>(0), index >= (uint32_t) x.n_tokens);
        const uint32_t total = reduce<uint32_t>(counts, std::plus<>{});
        const uint32_t share = (total + SCORERS - 1) / SCORERS;
        const uint32_t begin = it.get_global_id(0) * share, end = sycl::ext::intel::esimd::min<uint32_t>(begin + share, total);
        uint32_t       first = 0;  // of the token
        for (int t = 0; t < x.n_tokens && first < end; ++t) {
            const uint32_t from = sycl::ext::intel::esimd::max<uint32_t>(begin, first), to = sycl::ext::intel::esimd::min<uint32_t>(end, first + counts[t]);
            if (from < to) {
                constexpr int         AHEAD  = 4;
                const uint32_t *      rows   = w.rows + t * w.n_listed + n_seeds - first;
                float *               scores = w.scores + t * w.n_listed + n_seeds - first;
                simd<uint32_t, AHEAD> next;
                const auto            fetch = [&](uint32_t i) SYCL_ESIMD_FUNCTION {
                    const uint32_t r                          = block_load<uint32_t, 1>(rows + i)[0];
                    next.select<1, 1>((i - from) % AHEAD) = r;
                    m.prefetch_row(r);
                };
                for (uint32_t i = from; i < from + AHEAD && i < to; ++i) {
                    fetch(i);
                }
                simd<float, INPUTS> v = load<float, INPUTS>(x.data + t * x.stride);
                for (uint32_t i = from; i < to; ++i) {
                    typename matrix_t::row row(m, next[(i - from) % AHEAD]);
                    if (i + AHEAD < to) {
                        fetch(i + AHEAD);
                    }
                    block_store<float, 1>(scores + i, simd<float, 1>(row.dot(v)));
                }
            }
            first += counts[t];
        }
    });
}

// The best rows of a list, of equal scores the smallest row first
struct best_rows {
    static constexpr int   SIZE = 128;
    static constexpr float NONE = -std::numeric_limits<float>::infinity();

    simd<float, SIZE>    scores = NONE;
    simd<uint32_t, SIZE> rows   = ~0u;
    int                  n      = 0;

    ESIMD_INLINE void add(float score, uint32_t row) {
        scores.select<1, 1>(n) = score;
        rows.select<1, 1>(n++) = row;
    }

    ESIMD_INLINE uint32_t take(float & score) {
        score                     = hmax<float>(scores);
        simd<uint32_t, SIZE> same = ~0u;
        same.merge(rows, scores == score);
        const uint32_t row = hmin<uint32_t>(same);
        scores.merge(simd<float, SIZE>(NONE), rows == row);
        return row;
    }

    // drops all but the K best, returns the K-th best score
    ESIMD_INLINE float keep(int k) {
        simd<float, MAX_K>    kept;
        simd<uint32_t, MAX_K> kept_rows, lane(0, 1);
        float                 score = NONE;
        for (int i = 0; i < k; ++i) {
            kept_rows.select<1, 1>(i) = take(score);
            kept.select<1, 1>(i)      = score;
        }
        scores = NONE;
        rows   = ~0u;
        n      = k;
        scores.select<MAX_K, 1>(0).merge(kept, lane < (uint32_t) k);
        rows.select<MAX_K, 1>(0).merge(kept_rows, lane < (uint32_t) k);
        return score;
    }
};

// ids and scores: [k][n_tokens], the best first. The scores are optional.
static void launch_sort(sycl::queue & q, int n_tokens, const workspace & w, int k, int32_t * ids, float * scores) {
    const int n_seeds = TEAM * seeds_of_thread(k);
    launch<256>(q, sycl::range<1>(n_tokens), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        constexpr int  STEP  = 256;
        const int      t     = it.get_global_id(0);
        const uint32_t n     = n_seeds + block_load<uint32_t, 1>(w.tokens->n_candidates + t)[0];
        float          limit = block_load<float, 1>(w.tokens->limit + t)[0];
        best_rows      best;
        for (uint32_t at = 0; at < n; at += STEP) {
            simd<float, STEP>    s = load<float, STEP>(w.scores + t * w.n_listed + at);
            simd<uint32_t, STEP> r = load<uint32_t, STEP>(w.rows + t * w.n_listed + at);
            repeat<STEP / 32>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int      FIRST = value * 32;
                simd<uint32_t, 32> index(at + FIRST, 1);
                for (uint32_t bits = pack_mask(simd_mask<32>((s.template select<32, 1>(FIRST) >= limit) & (index < n))); bits != 0; bits &= bits - 1) {
                    if (best.n == best_rows::SIZE) {
                        limit = best.keep(k);
                    }
                    const uint32_t i = FIRST + fbl(bits);
                    best.add(s[i], r[i]);
                }
            });
        }
        for (int i = 0; i < k; ++i) {
            float          score;
            const uint32_t row = best.take(score);
            // no row is the best one if the inputs are not numbers
            block_store<int32_t, 1>(ids + t * k + i, simd<int32_t, 1>(row < (uint32_t) w.n_rows ? (int32_t) row : 0));
            if (scores) {
                block_store<float, 1>(scores + t * k + i, simd<float, 1>(score));
            }
        }
    });
}

}  // namespace ggml_sycl_output_search

#endif  // GGML_SYCL_OUTPUT_SEARCH_KERNELS_HPP
