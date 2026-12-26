#pragma once

#include "common-reduce.cuh"
#include "q8_1-targets.cuh"

static __device__ __forceinline__ void ggml_cuda_zero_mmq_few_pad(
        int4 * __restrict__ yg,
        const int g,
        const int s,
        const int lane8,
        const int lane16) {
    const int qs_s = (s >> 1) * WARP_SIZE + (lane8 & 3);
    const int ds_s = 4 * WARP_SIZE + (s >> 1);
    const int4 zero4 = make_int4(0, 0, 0, 0);

    if ((lane16 & 12) == 0) {
        for (int gp = g + 1; gp < GGML_CUDA_Q8_1_FEW_NCOLS; ++gp) {
            yg[qs_s + 4 * gp] = zero4;
        }
    }
    if ((g & 1) == 0 && lane8 == 0) {
        ((uint32_t *) (yg + ds_s + 4 * (g >> 1)))[2 * (s & 1) + 1] = 0u;
    }
    if (lane16 == 0) {
        for (int gp2 = (g >> 1) + 1; gp2 < 4; ++gp2) {
            yg[ds_s + 4 * gp2] = zero4;
        }
    }
}

// Inline bit-exact MMQ_FEW Q8_1 emitter matching quantize_mmq_few_store (8 lanes x float4 = 32 floats).
// Precondition: full 32-lane uniform warps with (col4 & 31) == (threadIdx.x & 31).
template <bool write_d4, bool write_ds4, bool check_ptrs = false>
static __device__ __forceinline__ void ggml_cuda_store_mmq_few_vec4(
        int4 * __restrict__ tile_d4,
        int4 * __restrict__ tile_ds4,
        const int    col4,
        const int    row,
        const int    ch,
        const int    nunits,
        const int    ncg,
        const int    ne11,
        const float4 xi) {
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float  d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const int8_t qx    = (int8_t) roundf(xi.x * d_inv);
    const int8_t qy    = (int8_t) roundf(xi.y * d_inv);
    const int8_t qz    = (int8_t) roundf(xi.z * d_inv);
    const int8_t qw    = (int8_t) roundf(xi.w * d_inv);
    const float  d     = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    int32_t q4;
    int8_t * qp = (int8_t *) &q4;
    qp[0] = qx;
    qp[1] = qy;
    qp[2] = qz;
    qp[3] = qw;

    [[maybe_unused]] half2 ds_h2 = make_half2(0.0f, 0.0f);
    if constexpr (write_ds4) {
        if (!check_ptrs || tile_ds4 != nullptr) {
            const float sum = d * warp_reduce_sum<8, true>((int) qx + (int) qy + (int) qz + (int) qw);
            ds_h2 = make_half2(d, sum);
        }
    }

    // Pack 4 int32 sub-block entries across lanes +0/+4/+8/+12 into one coalesced 128-bit store.
    const int q_y = __shfl_down_sync(0xffffffffu, q4, 4);
    const int q_z = __shfl_down_sync(0xffffffffu, q4, 8);
    const int q_w = __shfl_down_sync(0xffffffffu, q4, 12);
    const int4 q_vec = make_int4(q4, q_y, q_z, q_w);

    const int     unit     = col4 >> 6;
    const int     s        = (col4 & 63) >> 3;
    const int     lane8    = col4 & 7;
    const int     lane16   = col4 & 15;
    const int     cg       = row >> 3;
    const int     g        = row & 7;
    const int64_t yg_off   = int64_t((ch * nunits + unit) * ncg + cg) * GGML_CUDA_Q8_1_FEW_INT4;
    const int     qs_off   = (s >> 1) * WARP_SIZE + 4 * g + (lane8 & 3);
    const int     ds_off   = 4 * WARP_SIZE + 4 * (g >> 1) + (s >> 1);
    const int     ds_idx   = 2 * (s & 1) + (g & 1);
    const bool    is_pad   = (row == ne11 - 1) && (g < GGML_CUDA_Q8_1_FEW_NCOLS - 1);

    if constexpr (write_d4) {
        if (!check_ptrs || tile_d4 != nullptr) {
            int4 * yg = tile_d4 + yg_off;
            if ((lane16 & 12) == 0) {
                yg[qs_off] = q_vec;
            }
            if (lane8 == 0) {
                ((float *) (yg + ds_off))[ds_idx] = d;
            }
            if (is_pad) {
                ggml_cuda_zero_mmq_few_pad(yg, g, s, lane8, lane16);
            }
        }
    }
    if constexpr (write_ds4) {
        if (!check_ptrs || tile_ds4 != nullptr) {
            int4 * yg = tile_ds4 + yg_off;
            if ((lane16 & 12) == 0) {
                yg[qs_off] = q_vec;
            }
            if (lane8 == 0) {
                ((half2 *) (yg + ds_off))[ds_idx] = ds_h2;
            }
            if (is_pad) {
                ggml_cuda_zero_mmq_few_pad(yg, g, s, lane8, lane16);
            }
        }
    }
}

// Inline bit-exact MMQ_FEW Q8_1 emitter for 1-float-per-thread warps (32 lanes = 32 floats).
static __device__ __forceinline__ void ggml_cuda_store_mmq_few_warp32(
        int4 * __restrict__ tile_d4,
        int4 * __restrict__ tile_ds4,
        const int   i0,
        const int   row,
        const int   ch,
        const int   nunits,
        const int   ncg,
        const int   ne11,
        const float xi) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const int8_t q     = (int8_t) roundf(xi * d_inv);
    const float  d     = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    half2 ds_h2 = make_half2(0.0f, 0.0f);
    if (tile_ds4 != nullptr) {
        const float sum = d * warp_reduce_sum<QK8_1, true>((int) q);
        ds_h2 = make_half2(d, sum);
    }

    const int lane32 = i0 & 31;
    const int q0     = (int) (uint8_t) q;
    const int q1     = __shfl_down_sync(0xffffffffu, q0, 1);
    const int q2     = __shfl_down_sync(0xffffffffu, q0, 2);
    const int q3     = __shfl_down_sync(0xffffffffu, q0, 3);

    if ((lane32 & 3) != 0) {
        return;
    }
    const int32_t q4 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    const int     unit     = i0 >> 8;
    const int     s        = (i0 & 255) >> 5;
    const int     lane8    = lane32 >> 2;
    const int     cg       = row >> 3;
    const int     g        = row & 7;
    const int64_t yg_off   = int64_t((ch * nunits + unit) * ncg + cg) * GGML_CUDA_Q8_1_FEW_INT4;
    const int     qs_sub   = 2 * (s & 1) + (lane8 >> 2);
    const int     qs_base  = (s >> 1) * WARP_SIZE + (lane8 & 3);
    const int     ds_off_s = 4 * WARP_SIZE + (s >> 1);
    const int     ds_idx_s = 2 * (s & 1);
    const bool    is_pad   = (row == ne11 - 1) && (g < GGML_CUDA_Q8_1_FEW_NCOLS - 1);

    if (tile_d4 != nullptr) {
        int4 * yg = tile_d4 + yg_off;
        ((int *) (yg + qs_base + 4 * g))[qs_sub] = q4;
        if (lane8 == 0) {
            ((float *) (yg + ds_off_s + 4 * (g >> 1)))[ds_idx_s + (g & 1)] = d;
        }
        if (is_pad) {
            for (int gp = g + 1; gp < GGML_CUDA_Q8_1_FEW_NCOLS; ++gp) {
                ((int *) (yg + qs_base + 4 * gp))[qs_sub] = 0;
                if (lane8 == 0) {
                    ((uint32_t *) (yg + ds_off_s + 4 * (gp >> 1)))[ds_idx_s + (gp & 1)] = 0u;
                }
            }
        }
    }
    if (tile_ds4 != nullptr) {
        int4 * yg = tile_ds4 + yg_off;
        ((int *) (yg + qs_base + 4 * g))[qs_sub] = q4;
        if (lane8 == 0) {
            ((half2 *) (yg + ds_off_s + 4 * (g >> 1)))[ds_idx_s + (g & 1)] = ds_h2;
        }
        if (is_pad) {
            for (int gp = g + 1; gp < GGML_CUDA_Q8_1_FEW_NCOLS; ++gp) {
                ((int *) (yg + qs_base + 4 * gp))[qs_sub] = 0;
                if (lane8 == 0) {
                    ((uint32_t *) (yg + ds_off_s + 4 * (gp >> 1)))[ds_idx_s + (gp & 1)] = 0u;
                }
            }
        }
    }
}

// Inline bit-exact block_q8_1_mmq emitter matching quantize_mmq_q8_1 (32 lanes x float4 = 128 floats = 1 block_q8_1_mmq).
// Precondition: full 32-lane uniform warps with (col4 & 31) == (threadIdx.x & 31).
template <bool write_d4, bool write_ds4, bool check_ptrs = false>
static __device__ __forceinline__ void ggml_cuda_store_mmq_vec4(
        int4 * __restrict__ mmq_d4,
        int4 * __restrict__ mmq_ds4,
        const int    col4,
        const int    row,
        const int    ch,
        const int    n_kblocks,
        const int    ne11,
        const float4 xi) {
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float  d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const int8_t qx    = (int8_t) roundf(xi.x * d_inv);
    const int8_t qy    = (int8_t) roundf(xi.y * d_inv);
    const int8_t qz    = (int8_t) roundf(xi.z * d_inv);
    const int8_t qw    = (int8_t) roundf(xi.w * d_inv);
    const float  d     = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    int32_t q4;
    int8_t * qp = (int8_t *) &q4;
    qp[0] = qx;
    qp[1] = qy;
    qp[2] = qz;
    qp[3] = qw;

    [[maybe_unused]] uint32_t ds_u32 = 0u;
    if constexpr (write_ds4) {
        if (!check_ptrs || mmq_ds4 != nullptr) {
            const int   sum_q = warp_reduce_sum<8, true>((int) qx + (int) qy + (int) qz + (int) qw);
            const half2 ds_h2 = make_half2(d, d * float(sum_q));
            memcpy(&ds_u32, &ds_h2, sizeof(ds_u32));
        }
    }

    const int     k_block = col4 >> 5;
    const int     iqs4    = col4 & 31;
    const int64_t ib      = (int64_t(ch) * n_kblocks + k_block) * ne11 + row;
    const int64_t blk_off = ib * GGML_CUDA_Q8_1_MMQ_INT4;

    if constexpr (write_d4) {
        if (!check_ptrs || mmq_d4 != nullptr) {
            int4 * blk = mmq_d4 + blk_off;
            ((int32_t *) (blk + 1))[iqs4] = q4;
            const float d1 = __shfl_sync(0xffffffffu, d, 8);
            const float d2 = __shfl_sync(0xffffffffu, d, 16);
            const float d3 = __shfl_sync(0xffffffffu, d, 24);
            if (iqs4 == 0) {
                *(float4 *) blk = make_float4(d, d1, d2, d3);
            }
        }
    }
    if constexpr (write_ds4) {
        if (!check_ptrs || mmq_ds4 != nullptr) {
            int4 * blk = mmq_ds4 + blk_off;
            ((int32_t *) (blk + 1))[iqs4] = q4;
            const uint32_t s1 = __shfl_sync(0xffffffffu, ds_u32, 8);
            const uint32_t s2 = __shfl_sync(0xffffffffu, ds_u32, 16);
            const uint32_t s3 = __shfl_sync(0xffffffffu, ds_u32, 24);
            if (iqs4 == 0) {
                *(uint4 *) blk = make_uint4(ds_u32, s1, s2, s3);
            }
        }
    }
}

// Inline bit-exact block_q8_1_mmq emitter for 1-float-per-thread warps (32 lanes = 32 floats).
static __device__ __forceinline__ void ggml_cuda_store_mmq_warp32(
        int4 * __restrict__ mmq_d4,
        int4 * __restrict__ mmq_ds4,
        const int   i0,
        const int   row,
        const int   ch,
        const int   n_kblocks,
        const int   ne11,
        const float xi) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    const int8_t q     = (int8_t) roundf(xi * d_inv);
    const float  d     = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    half2 ds_h2 = make_half2(0.0f, 0.0f);
    if (mmq_ds4 != nullptr) {
        const float sum = d * warp_reduce_sum<QK8_1, true>((int) q);
        ds_h2 = make_half2(d, sum);
    }

    const int lane32 = i0 & 31;
    const int q0     = (int) (uint8_t) q;
    const int q1     = __shfl_down_sync(0xffffffffu, q0, 1);
    const int q2     = __shfl_down_sync(0xffffffffu, q0, 2);
    const int q3     = __shfl_down_sync(0xffffffffu, q0, 3);

    if ((lane32 & 3) != 0) {
        return;
    }
    const int32_t q4 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    const int     k_block = i0 >> 7;
    const int     iqs4    = (i0 & 127) >> 2;
    const int     ds_idx  = (i0 & 127) >> 5;
    const int64_t ib      = (int64_t(ch) * n_kblocks + k_block) * ne11 + row;
    const int64_t blk_off = ib * GGML_CUDA_Q8_1_MMQ_INT4;

    if (mmq_d4 != nullptr) {
        int4 * blk = mmq_d4 + blk_off;
        ((int32_t *) (blk + 1))[iqs4] = q4;
        if (lane32 == 0) {
            ((float *) blk)[ds_idx] = d;
        }
    }
    if (mmq_ds4 != nullptr) {
        int4 * blk = mmq_ds4 + blk_off;
        ((int32_t *) (blk + 1))[iqs4] = q4;
        if (lane32 == 0) {
            ((half2 *) blk)[ds_idx] = ds_h2;
        }
    }
}

// row `row` of channel ch of the tiles of mode; a tile row has n values, a channel ne11 rows
struct ggml_cuda_q8_1_tiles {
    int    row;
    int    ch;
    int    nunits; // MMQ_FEW units or block_q8_1_mmq per tile row
    int    ncg;    // MMQ_FEW column groups
    int    ne11;
};

template <int mode>
static __device__ __forceinline__ ggml_cuda_q8_1_tiles ggml_cuda_q8_1_tiles_row(const int row, const int ch, const int n, const int ne11) {
    constexpr int unit = ggml_cuda_q8_1_mode_mmq(mode) ? GGML_CUDA_Q8_1_MMQ_UNIT : GGML_CUDA_Q8_1_FEW_UNIT;
    return { row, ch, n / unit, (ne11 + GGML_CUDA_Q8_1_FEW_NCOLS - 1) / GGML_CUDA_Q8_1_FEW_NCOLS, ne11 };
}

// The q8_1 copies of mode for one float4 per thread, see ggml_cuda_q8_1_mode:
// block ib of the block_q8_1 rows at lane, and float4 column i4 of the tile row t.
template <int mode>
static __device__ __forceinline__ void ggml_cuda_store_q8_1_copies_vec4(
        block_q8_1 * __restrict__ rows, const int64_t ib, const int lane,
        int4 * __restrict__ tile_d4, int4 * __restrict__ tile_ds4, const ggml_cuda_q8_1_tiles & t, const int i4, const float4 v) {
    constexpr bool any = mode == GGML_CUDA_Q8_1_FEW_ANY || mode == GGML_CUDA_Q8_1_MMQ_ANY;
    if constexpr (mode == GGML_CUDA_Q8_1_MMVQ) {
        ggml_cuda_store_q8_1_vec4(rows, ib, lane, v);
    } else if constexpr (any) {
        if (rows != nullptr) {
            ggml_cuda_store_q8_1_vec4(rows, ib, lane, v);
        }
    }
    if constexpr (ggml_cuda_q8_1_mode_tiles(mode)) {
        constexpr bool d4  = any || mode == GGML_CUDA_Q8_1_FEW_D4  || mode == GGML_CUDA_Q8_1_MMQ_D4;
        constexpr bool ds4 = any || mode == GGML_CUDA_Q8_1_FEW_DS4 || mode == GGML_CUDA_Q8_1_MMQ_DS4;
        if (any && tile_d4 == nullptr && tile_ds4 == nullptr) {
            return;
        }
        if constexpr (ggml_cuda_q8_1_mode_mmq(mode)) {
            ggml_cuda_store_mmq_vec4<d4, ds4, any>(tile_d4, tile_ds4, i4, t.row, t.ch, t.nunits, t.ne11, v);
        } else {
            ggml_cuda_store_mmq_few_vec4<d4, ds4, any>(tile_d4, tile_ds4, i4, t.row, t.ch, t.nunits, t.ncg, t.ne11, v);
        }
    }
}

// as ggml_cuda_store_q8_1_copies_vec4 for one float per thread, column i of the tile row
template <int mode>
static __device__ __forceinline__ void ggml_cuda_store_q8_1_copies_warp32(
        block_q8_1 * __restrict__ rows, const int64_t ib, const int lane,
        int4 * __restrict__ tile_d4, int4 * __restrict__ tile_ds4, const ggml_cuda_q8_1_tiles & t, const int i, const float v) {
    static_assert(mode == GGML_CUDA_Q8_1_NONE || mode == GGML_CUDA_Q8_1_MMVQ || mode == GGML_CUDA_Q8_1_FEW_ANY || mode == GGML_CUDA_Q8_1_MMQ_ANY,
        "the warp32 stores check the pointers at run time");
    if constexpr (mode == GGML_CUDA_Q8_1_MMVQ) {
        ggml_cuda_store_q8_1_warp32(rows, ib, lane, v);
    } else if constexpr (mode != GGML_CUDA_Q8_1_NONE) {
        if (rows != nullptr) {
            ggml_cuda_store_q8_1_warp32(rows, ib, lane, v);
        }
        if (tile_d4 == nullptr && tile_ds4 == nullptr) {
            return;
        }
        if constexpr (mode == GGML_CUDA_Q8_1_MMQ_ANY) {
            ggml_cuda_store_mmq_warp32(tile_d4, tile_ds4, i, t.row, t.ch, t.nunits, t.ne11, v);
        } else {
            ggml_cuda_store_mmq_few_warp32(tile_d4, tile_ds4, i, t.row, t.ch, t.nunits, t.ncg, t.ne11, v);
        }
    }
}
