#ifndef GGML_SYCL_FATTN_FEW_KERNELS_HPP
#define GGML_SYCL_FATTN_FEW_KERNELS_HPP

// Softmax attention of a few tokens over the live cells of a KV cache, in one launch.
//
// A work group has one token and HEADS of its heads that share a head of K and V. In a round a thread computes the scores of CELLS cells on the systolic array and the team exchanges the maxima. Then two threads share the values of 2 * CELLS cells, each adds up one half of the dimensions. A round without a live cell is left out, so the unused part of a cache costs nothing.

#include "xe2.hpp"

namespace ggml_sycl_fattn_few {

using namespace ggml_sycl_xe2;
namespace xmx = ggml_sycl_xmx::esimd;

static constexpr int HEADS   = 4;
static constexpr int CELLS   = 8;
static constexpr int TILE    = 2 * CELLS;
static constexpr int TEAM    = 32;
static constexpr int TILES   = TEAM / 2;  // of a round
static constexpr int ROUND   = TEAM * CELLS;
static constexpr int LANES   = 16;        // of a dpas
static constexpr int WORDS   = 8;         // of a segment: the bytes of a row that one dpas takes
static constexpr int ENTRIES = 64;        // of the mask that a thread checks at once

struct attention {
    int n_tokens;
    int n_heads;
    int n_kv_heads;
    int n_entries;  // a multiple of ENTRIES

    const float * q;  // [dim, n_heads, n_tokens]
    size_t        q_head;  // floats from head to head
    size_t        q_token;
    float         scale;

    const uint8_t * k;  // [dim, n_kv_heads, cells], less than 4 GiB
    uint32_t        k_head;  // bytes from head to head
    uint32_t        k_cell;
    const uint8_t * v;
    uint32_t        v_head;
    uint32_t        v_cell;

    const int32_t *    cells;  // [n_entries, lists]: the cell of an entry, negative for none. nullptr: entry i is cell i
    int                tokens_of_list;
    size_t             q_list;  // floats from the first token of a list to the one of the next
    const sycl::half * mask;    // [n_entries, n_tokens]: is added to the scores, -inf for a dead entry

    float * out;  // [dim, n_heads, n_tokens]
};

// A row of a cell is a sequence of segments. A segment of Q8_0 is a block with its scale in front.
template <int D> struct q8_0_row {
    static constexpr int DIM      = D;
    static constexpr int DIMS     = 32;  // of a segment
    static constexpr int SEGMENTS = DIM / DIMS;
    static constexpr int STRIDE   = 34;  // bytes from segment to segment
    static constexpr int FIRST    = 2;   // the first byte of a segment behind its scale
    static constexpr int ALIGN    = 4;
    using value_t                 = int8_t;
};

template <int D> struct f16_row {
    static constexpr int DIM      = D;
    static constexpr int DIMS     = 16;
    static constexpr int SEGMENTS = DIM / DIMS;
    static constexpr int STRIDE   = 32;
    static constexpr int FIRST    = 0;
    static constexpr int ALIGN    = 8;
    using value_t                 = sycl::half;
};

template <typename row_t> static constexpr bool HAS_SCALES = row_t::FIRST > 0;

// SEGMENTS segments of COUNT cells, each cell starts in a register of its own
template <typename row_t, int SEGMENTS, int COUNT> struct cell_rows {
    static constexpr int ROW  = SEGMENTS * row_t::STRIDE / 4;  // words
    static constexpr int SLOT = (ROW + LANES - 1) / LANES * LANES;

    simd<uint32_t, COUNT * SLOT> data;

    ESIMD_INLINE void read(const uint8_t * from, uint32_t stride, simd<int32_t, COUNT> cell) {
        simd<uint32_t, COUNT> at = simd<uint32_t, COUNT>(cell) * stride;
#pragma unroll
        for (int c = 0; c < COUNT; ++c) {
            load_words<ROW>(data, c * SLOT, from + (uint32_t) at[c], properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<row_t::ALIGN> });
        }
    }

    // COUNT_S segments side by side
    template <int S, int COUNT_S = 1> ESIMD_INLINE simd<uint16_t, COUNT_S * 2 * WORDS> segments(int c) {
        return data.template bit_cast_view<uint16_t>().template select<COUNT_S * 2 * WORDS, 1>(c * SLOT * 2 + (S * row_t::STRIDE + row_t::FIRST) / 2);
    }

    template <int S> ESIMD_INLINE simd<sycl::half, COUNT> scales() {
        simd<sycl::half, COUNT> s;
#pragma unroll
        for (int c = 0; c < COUNT; ++c) {
            s.template select<1, 1>(c) = data.template bit_cast_view<sycl::half>().template select<1, 1>(c * SLOT * 2 + S * row_t::STRIDE / 2);
        }
        return s;
    }
};

// the queries of a group: [segment][word][lane], the heads are the first lanes
template <typename row_t> struct queries {
    simd<uint32_t, row_t::SEGMENTS * WORDS * LANES> data;
    simd<float, row_t::SEGMENTS * HEADS>            scales;
};

// places in the local memory, in words
template <typename row_t> struct local_memory {
    static constexpr int SLICE   = 2 * LANES;                                        // dimensions of a head that one thread adds up at the end
    static constexpr int SLICES  = row_t::DIM / 2 / SLICE * HEADS;                   // of the output of a thread
    static constexpr int QUERY   = 0;                                                // [segment][word][head]
    static constexpr int SCALES  = QUERY + row_t::SEGMENTS * WORDS * HEADS;          // [segment][head]
    static constexpr int ROUNDS  = SCALES + row_t::SEGMENTS * HEADS;                 // [thread]: the rounds in which it found a live entry, a bit for each
    static constexpr int PEAKS   = ROUNDS + TEAM;                                    // [odd round][thread][head]
    static constexpr int SCORES  = PEAKS + 2 * TEAM * HEADS;                         // [odd round][thread][cell][head]
    static constexpr int SUMS    = SCORES + 2 * TEAM * CELLS * HEADS;                // [tile][head]
    static constexpr int OUT     = SUMS + TILES * HEADS;                             // [tile][half][slice]
    static constexpr int SIZE    = OUT + TILES * 2 * SLICES * SLICE;
};

// one query in the type of the cells
template <typename row_t> static ESIMD_INLINE void prepare_query(const attention & a, int token, int first_head, int head) {
    using local                 = local_memory<row_t>;
    simd<float, row_t::DIM>   x = load<float, row_t::DIM>(a.q + token / a.tokens_of_list * a.q_list + token % a.tokens_of_list * a.q_token + (first_head + head) * a.q_head, properties{ alignment<4> }) * a.scale;
    simd<uint32_t, row_t::SEGMENTS * WORDS> words;
    if constexpr (HAS_SCALES<row_t>) {
        simd<float, row_t::SEGMENTS> scales;
        repeat<row_t::SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int S = value;
            simd<float, row_t::DIMS> part = x.template select<row_t::DIMS, 1>(S * row_t::DIMS);
            const float              peak = hmax<float>(simd<float, row_t::DIMS>(sycl::ext::intel::esimd::abs<float, row_t::DIMS>(part)));
            scales[S]                     = peak / 127.0f;
            words.template bit_cast_view<int8_t>().template select<row_t::DIMS, 1>(S * row_t::DIMS) = convert<int8_t>(simd<float, row_t::DIMS>(rnde<float, row_t::DIMS>(simd<float, row_t::DIMS>(part * (peak > 0.0f ? 127.0f / peak : 0.0f)))));
        });
        simd<uint32_t, row_t::SEGMENTS> at(local::SCALES * 4 + head * 4, HEADS * 4);
        slm_scatter<float, row_t::SEGMENTS>(at, scales);
    } else {
        simd<sycl::half, row_t::DIM> v = convert<sycl::half>(x);
        words                          = v.template bit_cast_view<uint32_t>();
    }
#pragma unroll
    for (int i = 0; i < row_t::SEGMENTS * WORDS; i += LANES) {
        simd<uint32_t, LANES> at(((local::QUERY + i * HEADS) + head) * 4, HEADS * 4);
        slm_scatter<uint32_t, LANES>(at, simd<uint32_t, LANES>(words.template select<LANES, 1>(i)));
    }
}

template <typename row_t> static ESIMD_INLINE void read_queries(queries<row_t> & q) {
    using local                                             = local_memory<row_t>;
    simd<uint32_t, row_t::SEGMENTS * WORDS * HEADS> compact = load_slm<row_t::SEGMENTS * WORDS * HEADS, uint32_t>(local::QUERY);
    q.data                                                  = 0;
#pragma unroll
    for (int w = 0; w < row_t::SEGMENTS * WORDS; ++w) {
        q.data.template select<HEADS, 1>(w * LANES) = compact.template select<HEADS, 1>(w * HEADS);
    }
    if constexpr (HAS_SCALES<row_t>) {
        q.scales = load_slm<row_t::SEGMENTS * HEADS>(local::SCALES);
    }
}

static constexpr float LOWEST = -1.0e30f;  // below the score of every live cell

template <int COUNT> static ESIMD_INLINE simd<float, COUNT> mask_of(const attention & a, int token, int entry) {
    return convert<float>(load<sycl::half, COUNT>(a.mask + (size_t) token * a.n_entries + entry, properties{ alignment<4> }));
}

// the mask of a tile of a round, dead behind the last entry
static ESIMD_INLINE simd<float, TILE> mask_of_tile(const attention & a, int token, int round, int tile) {
    simd<float, TILE> mask  = -std::numeric_limits<float>::infinity();
    const int         entry = round * ROUND + tile * TILE;
    if (round >= 0 && entry < a.n_entries) {
        mask = mask_of<TILE>(a, token, entry);
    }
    return mask;
}

// the rounds with a live entry in the part of the mask that belongs to a thread
static ESIMD_INLINE uint32_t live_rounds(const attention & a, int token, int member) {
    uint32_t rounds = 0;
    for (int at = member * ENTRIES; at < a.n_entries; at += TEAM * ENTRIES) {
        if ((mask_of<ENTRIES>(a, token, at) > LOWEST).any()) {
            rounds |= 1u << at / ROUND;
        }
    }
    return rounds;
}

// reduce() of ESIMD has only sums and products, with another operation it returns garbage
template <int N> static ESIMD_INLINE uint32_t union_of(simd<uint32_t, N> bits) {
    if constexpr (N == 1) {
        return bits[0];
    } else {
        return union_of<N / 2>(simd<uint32_t, N / 2>(bits.template select<N / 2, 1>(0) | bits.template select<N / 2, 1>(N / 2)));
    }
}

// an entry without a cell is dead in the mask too, it takes any cell
template <int COUNT> static ESIMD_INLINE simd<int32_t, COUNT> cells_of(const attention & a, int token, int entry) {
    if (a.cells != nullptr) {
        return max<int32_t>(block_load<int32_t, COUNT>(a.cells + (size_t) (token / a.tokens_of_list) * a.n_entries + entry), simd<int32_t, COUNT>(0));
    }
    return simd<int32_t, COUNT>(entry, 1);
}

// [cell][head]
template <typename row_t, typename rows_t> static ESIMD_INLINE simd<float, CELLS * HEADS> scores(queries<row_t> & q, rows_t & k) {
    constexpr int              N   = CELLS * LANES;
    simd<float, N>             dot = 0.0f;
    simd<float, CELLS * HEADS> sum = 0.0f;
    repeat<row_t::SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int S = value;
        simd<uint16_t, CELLS * 2 * WORDS> cells;
#pragma unroll
        for (int c = 0; c < CELLS; ++c) {
            cells.template select<2 * WORDS, 1>(c * 2 * WORDS) = k.template segments<S>(c);
        }
        using value_t = typename row_t::value_t;
        simd<value_t, WORDS * LANES * 4 / sizeof(value_t)> of_heads = q.data.template select<WORDS * LANES, 1>(S * WORDS * LANES).template bit_cast_view<value_t>();
        simd<value_t, CELLS * WORDS * 4 / sizeof(value_t)> of_cells = cells.template bit_cast_view<value_t>();
        if constexpr (HAS_SCALES<row_t>) {
            simd<int32_t, N>           dots   = xmx::dpas<WORDS, CELLS, int32_t>(of_heads, of_cells);
            simd<float, CELLS>         of_k   = convert<float>(k.template scales<S>());
            simd<float, HEADS>         of_q   = q.scales.template select<HEADS, 1>(S * HEADS);
            simd<float, CELLS * HEADS> value  = convert<float>(simd<int32_t, CELLS * HEADS>(dots.template bit_cast_view<int32_t, CELLS, LANES>().template select<CELLS, 1, HEADS, 1>(0, 0)));
            simd<float, CELLS * HEADS> factor = of_k.template replicate_vs_w_hs<CELLS, 1, HEADS, 0>(0) * of_q.template replicate<CELLS>();
            sum += value * factor;
        } else {
            dot = xmx::dpas<WORDS, CELLS, float>(dot, of_heads, of_cells);
        }
    });
    if constexpr (!HAS_SCALES<row_t>) {
        sum = dot.template bit_cast_view<float, CELLS, LANES>().template select<CELLS, 1, HEADS, 1>(0, 0);
    }
    return sum;
}

// The values of two cells and 32 dimensions for the systolic array: 2 blocks [lane][cell of the pair]. A block has the even or the odd dimensions of Q8_0, and 16 dimensions side by side of F16.
template <typename row_t, int N> static ESIMD_INLINE simd<sycl::half, 4 * LANES> pair_of(simd<uint16_t, N> a, simd<uint16_t, N> b) {
    simd<uint16_t, 4 * LANES> bits;
    if constexpr (HAS_SCALES<row_t>) {
        // The bits of the half 1664 + x are 0x6680 + x. This needs half of the instructions of a conversion.
        bits.template select<LANES, 2>(0)             = (a & 0xff) ^ 0x6680;
        bits.template select<LANES, 2>(1)             = (b & 0xff) ^ 0x6680;
        bits.template select<LANES, 2>(2 * LANES)     = a >> 8;
        bits.template select<LANES, 2>(2 * LANES + 1) = b >> 8;
        bits.template select<2 * LANES, 1>(2 * LANES) ^= 0x6680;
        simd<sycl::half, 4 * LANES> x = bits.template bit_cast_view<sycl::half>();
        return x - sycl::half(1664.0f);
    } else {
        bits.template select<LANES, 2>(0)             = a.template select<LANES, 1>(0);
        bits.template select<LANES, 2>(1)             = b.template select<LANES, 1>(0);
        bits.template select<LANES, 2>(2 * LANES)     = a.template select<LANES, 1>(LANES);
        bits.template select<LANES, 2>(2 * LANES + 1) = b.template select<LANES, 1>(LANES);
        return bits.template bit_cast_view<sycl::half>();
    }
}

// out [block of 16 dimensions][head][lane] += the values of a tile * weight [head][cell]
template <typename row_t, typename rows_t, int N> static ESIMD_INLINE void add_values(rows_t & v, simd<sycl::half, HEADS * TILE> & weight, simd<float, N> & out) {
    constexpr int PER_32 = 32 / row_t::DIMS;  // segments
    repeat<row_t::DIM / 2 / 32>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int S = value;
        simd<sycl::half, HEADS * TILE> w = weight;
        if constexpr (HAS_SCALES<row_t>) {
            w *= v.template scales<S>().template replicate<HEADS>();
        }
        simd<sycl::half, TILE * LANES> block[2];  // [pair of cells][lane][cell of the pair]
#pragma unroll
        for (int c = 0; c < TILE; c += 2) {
            simd<sycl::half, 4 * LANES> pair = pair_of<row_t, PER_32 * LANES>(v.template segments<S * PER_32, PER_32>(c), v.template segments<S * PER_32, PER_32>(c + 1));
            block[0].template select<2 * LANES, 1>(c * LANES) = pair.template select<2 * LANES, 1>(0);
            block[1].template select<2 * LANES, 1>(c * LANES) = pair.template select<2 * LANES, 1>(2 * LANES);
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            constexpr int         SIZE = HEADS * LANES;
            simd<float, SIZE>     sum  = out.template select<SIZE, 1>((S * 2 + b) * SIZE);
            out.template select<SIZE, 1>((S * 2 + b) * SIZE) = xmx::dpas<WORDS, HEADS, float>(sum, block[b], w);
        }
    });
}

template <typename row_t> static sycl::event launch_attention(sycl::queue & queue, const attention & a) {
    using local            = local_memory<row_t>;
    constexpr int SEGMENTS = row_t::SEGMENTS;
    static_assert(SEGMENTS / 2 * row_t::STRIDE % row_t::ALIGN == 0, "the second half of a row must be aligned");
    return launch<256>(queue, sycl::nd_range<1>((size_t) a.n_tokens * a.n_heads / HEADS * TEAM, TEAM), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<local::SIZE * 4>();
        const int       group = it.get_group(0), member = it.get_local_id(0);
        const int       token = group / (a.n_heads / HEADS), first_head = group % (a.n_heads / HEADS) * HEADS;
        const int       kv_head = first_head / (a.n_heads / a.n_kv_heads);
        const int       tile = member / 2, half = member % 2;
        const uint8_t * k = a.k + kv_head * a.k_head;
        const uint8_t * v = a.v + kv_head * a.v_head + half * (SEGMENTS / 2 * row_t::STRIDE);

        // the first cells are on their way during the preparations, then always the ones of the next round
        cell_rows<row_t, SEGMENTS, CELLS>    keys;
        cell_rows<row_t, SEGMENTS / 2, TILE> values;
        simd<float, TILE>                    of_tile    = mask_of_tile(a, token, 0, tile);
        simd<float, CELLS>                   mask       = of_tile.template select<CELLS, 1>(half * CELLS);
        bool                                 has_keys   = (mask > LOWEST).any();
        bool                                 has_values = (of_tile > LOWEST).any();
        if (has_keys) {
            keys.read(k, a.k_cell, cells_of<CELLS>(a, token, member * CELLS));
        }
        if (has_values) {
            values.read(v, a.v_cell, cells_of<TILE>(a, token, tile * TILE));
        }
        if (member < HEADS) {
            prepare_query<row_t>(a, token, first_head, member);
        }
        slm_block_store<uint32_t, 1>((local::ROUNDS + member) * 4, simd<uint32_t, 1>(live_rounds(a, token, member)));
        barrier();
        queries<row_t> q;
        read_queries(q);
        const uint32_t rounds = union_of<TEAM>(load_slm<TEAM, uint32_t>(local::ROUNDS));

        simd<float, row_t::DIM / 2 * HEADS> out  = 0.0f;
        simd<float, HEADS>                  sum  = 0.0f;
        simd<float, HEADS>                  peak = LOWEST;
        int                                 odd  = 0;
#pragma unroll 1
        for (int round = 0; round >= 0; odd ^= 1) {
            // a fast thread writes the scores of the next round while others still read the ones of this round
            const int                  at_peaks  = local::PEAKS + odd * TEAM * HEADS;
            const int                  at_scores = local::SCORES + odd * TEAM * CELLS * HEADS;
            const uint32_t             rest      = rounds >> round >> 1;
            const int                  next      = rest != 0 ? round + 1 + (int) fbl(rest) : -1;
            simd<float, CELLS * HEADS> score     = LOWEST;
            if (has_keys) {
                score = scores<row_t>(q, keys) + mask.template replicate_vs_w_hs<CELLS, 1, HEADS, 0>(0);
            }
            slm_block_store<float, CELLS * HEADS>((at_scores + member * CELLS * HEADS) * 4, score);
            slm_block_store<float, HEADS>((at_peaks + member * HEADS) * 4, max_rows<CELLS, HEADS>(score));
            of_tile  = mask_of_tile(a, token, next, tile);
            mask     = of_tile.template select<CELLS, 1>(half * CELLS);
            has_keys = (mask > LOWEST).any();
            if (has_keys) {
                keys.read(k, a.k_cell, cells_of<CELLS>(a, token, next * ROUND + member * CELLS));
            }
            barrier();

            simd<float, HEADS> top = max<float>(max_rows<TEAM, HEADS>(load_slm<TEAM * HEADS>(at_peaks)), peak);
            if (round > 0) {
                simd<float, HEADS> shrink = exp2(simd<float, HEADS>((peak - top) * LOG2_E));
                sum *= shrink;
#pragma unroll
                for (int b = 0; b < row_t::DIM / 2 / LANES; ++b) {
                    out.template select<HEADS * LANES, 1>(b * HEADS * LANES) *= shrink.template replicate_vs_w_hs<HEADS, 1, LANES, 0>(0);
                }
            }
            peak = top;
            if (has_values) {
                simd<float, TILE * HEADS> p = load_slm<TILE * HEADS>(at_scores + tile * TILE * HEADS);
                p                           = exp2(simd<float, TILE * HEADS>((p - peak.template replicate<TILE>()) * LOG2_E));
                sum += sum_rows<TILE, HEADS>(p);
                simd<sycl::half, HEADS * TILE> weight;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    weight.template select<TILE, 1>(h * TILE) = convert<sycl::half>(simd<float, TILE>(p.template select<TILE, HEADS>(h)));
                }
                add_values<row_t>(values, weight, out);
            }
            has_values = (of_tile > LOWEST).any();
            if (has_values) {
                values.read(v, a.v_cell, cells_of<TILE>(a, token, next * ROUND + tile * TILE));
            }
            round = next;
        }

        // add up the tiles
        if (half == 0) {
            slm_block_store<float, HEADS>((local::SUMS + tile * HEADS) * 4, sum);
        }
#pragma unroll
        for (int s = 0; s < local::SLICES; ++s) {
            const int                 block = s / HEADS * 2, head = s % HEADS;
            simd<float, local::SLICE> part;
            part.template select<LANES, 1>(0)     = out.template select<LANES, 1>((block * HEADS + head) * LANES);
            part.template select<LANES, 1>(LANES) = out.template select<LANES, 1>(((block + 1) * HEADS + head) * LANES);
            slm_block_store<float, local::SLICE>((local::OUT + ((tile * 2 + half) * local::SLICES + s) * local::SLICE) * 4, part);
        }
        barrier();
        const int slice = member / 2, head = slice % HEADS;
        if (slice >= local::SLICES) {
            return;
        }
        simd<float, HEADS>        total = sum_rows<TILES, HEADS>(load_slm<TILES * HEADS>(local::SUMS));
        simd<float, local::SLICE> y     = 0.0f;
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
            y += slm_block_load<float, local::SLICE>((local::OUT + ((t * 2 + half) * local::SLICES + slice) * local::SLICE) * 4);
        }
        const float all = total[head];
        y *= all > 0.0f ? 1.0f / all : 0.0f;
        if constexpr (HAS_SCALES<row_t>) {
            simd<float, local::SLICE> sorted;
            sorted.template select<LANES, 2>(0) = y.template select<LANES, 1>(0);
            sorted.template select<LANES, 2>(1) = y.template select<LANES, 1>(LANES);
            y                                   = sorted;
        }
        block_store<float, local::SLICE>(a.out + ((size_t) token * a.n_heads + first_head + head) * row_t::DIM + half * (row_t::DIM / 2) + slice / HEADS * local::SLICE, y);
    });
}

}  // namespace ggml_sycl_fattn_few

#endif  // GGML_SYCL_FATTN_FEW_KERNELS_HPP
