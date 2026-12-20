#pragma once

#include "common.cuh"
#include "common-reduce.cuh"

// Matches MMQ_FEW_NCOLS, MMQ_FEW_Q8_1_INT4, and sizeof(block_q8_1_mmq) without pulling in mmq.cuh.
static constexpr int GGML_CUDA_Q8_1_FEW_NCOLS = 8;
static constexpr int GGML_CUDA_Q8_1_FEW_INT4  = 4 * WARP_SIZE + 4 * 4;
static constexpr int GGML_CUDA_Q8_1_MMQ_INT4  = 9; // sizeof(block_q8_1_mmq) / sizeof(int4) = 144 / 16

// which q8_1 copies a producer writes besides its F32 output; a kernel variant per mode
enum ggml_cuda_q8_1_mode : int {
    GGML_CUDA_Q8_1_NONE    = 0,
    GGML_CUDA_Q8_1_MMVQ    = 1, // block_q8_1 rows only
    GGML_CUDA_Q8_1_FEW_D4  = 2, // MMQ_FEW tiles with the D4 layout only
    GGML_CUDA_Q8_1_FEW_DS4 = 3, // MMQ_FEW tiles with the DS4 layout only
    GGML_CUDA_Q8_1_FEW_ANY = 4, // MMQ_FEW tiles and block_q8_1 rows, each when its pointer is set
    GGML_CUDA_Q8_1_MMQ_D4  = 5,
    GGML_CUDA_Q8_1_MMQ_DS4 = 6,
    GGML_CUDA_Q8_1_MMQ_ANY = 7,
    GGML_CUDA_Q8_1_N_MODES = 8,
};

static constexpr __host__ __device__ bool ggml_cuda_q8_1_mode_rows(int mode) {
    return mode == GGML_CUDA_Q8_1_MMVQ || mode == GGML_CUDA_Q8_1_FEW_ANY || mode == GGML_CUDA_Q8_1_MMQ_ANY;
}
static constexpr __host__ __device__ bool ggml_cuda_q8_1_mode_tiles(int mode) { return mode >= GGML_CUDA_Q8_1_FEW_D4; }
static constexpr __host__ __device__ bool ggml_cuda_q8_1_mode_mmq(int mode)   { return mode >= GGML_CUDA_Q8_1_MMQ_D4; }

// the coarse mode of kernels that check the pointers at run time
enum ggml_cuda_q8_1_kind : int {
    GGML_CUDA_Q8_1_KIND_NONE = 0,
    GGML_CUDA_Q8_1_KIND_ROWS = 1, // block_q8_1 rows only
    GGML_CUDA_Q8_1_KIND_FEW  = 2, // MMQ_FEW tiles and block_q8_1 rows, each when its pointer is set
    GGML_CUDA_Q8_1_KIND_MMQ  = 3, // MMQ tiles and block_q8_1 rows, each when its pointer is set
    GGML_CUDA_Q8_1_N_KINDS   = 4,
};

// how a producer output may map onto the src1 of the matmul that reads it
enum ggml_cuda_q8_1_shape : int {
    GGML_CUDA_Q8_1_SHAPE_NONE     = 0, // no tiles, block_q8_1 rows only
    GGML_CUDA_Q8_1_SHAPE_DIRECT   = 1, // same shape
    GGML_CUDA_Q8_1_SHAPE_COLLAPSE = 2, // dims 0 and 1 of the producer form one row of src1
    GGML_CUDA_Q8_1_SHAPE_ANY_2D   = 3, // any 2D src1 with the same number of elements
};

struct ggml_cuda_q8_1_targets {
    void *  mmvq     = nullptr; // block_q8_1 rows for MMVQ
    int4 *  d4       = nullptr; // tiles with the D4 layout
    int4 *  ds4      = nullptr; // tiles with the DS4 layout
    bool    mmq      = false;   // the tiles are MMQ tiles, else MMQ_FEW tiles
    bool    collapse = false;   // dims 0 and 1 of the producer form one tile row
    int64_t ne10     = 0;       // src1 shape of the tiles
    int64_t ne11     = 0;

    bool tiles()   const { return d4 != nullptr || ds4 != nullptr; }
    bool any()     const { return mmvq != nullptr || tiles(); }
    bool has_few() const { return tiles() && !mmq; }
    bool has_mmq() const { return tiles() && mmq; }

    ggml_cuda_q8_1_mode mode() const {
        if (!tiles()) {
            return mmvq != nullptr ? GGML_CUDA_Q8_1_MMVQ : GGML_CUDA_Q8_1_NONE;
        }
        if (mmvq == nullptr && (d4 == nullptr) != (ds4 == nullptr)) {
            if (mmq) {
                return d4 != nullptr ? GGML_CUDA_Q8_1_MMQ_D4 : GGML_CUDA_Q8_1_MMQ_DS4;
            }
            return d4 != nullptr ? GGML_CUDA_Q8_1_FEW_D4 : GGML_CUDA_Q8_1_FEW_DS4;
        }
        return mmq ? GGML_CUDA_Q8_1_MMQ_ANY : GGML_CUDA_Q8_1_FEW_ANY;
    }

    ggml_cuda_q8_1_kind kind() const {
        return has_mmq() ? GGML_CUDA_Q8_1_KIND_MMQ : has_few() ? GGML_CUDA_Q8_1_KIND_FEW :
            mmvq != nullptr ? GGML_CUDA_Q8_1_KIND_ROWS : GGML_CUDA_Q8_1_KIND_NONE;
    }
};

// calls f(std::integral_constant<int, mode>{}) for a mode in [0, n_modes)
template <int n_modes, int m = 0, typename F>
static void ggml_cuda_q8_1_dispatch(const int mode, F && f) {
    if constexpr (m < n_modes) {
        if (mode == m) {
            f(std::integral_constant<int, m>{});
            return;
        }
        ggml_cuda_q8_1_dispatch<n_modes, m + 1>(mode, f);
    } else {
        GGML_ABORT("invalid q8_1 mode %d", mode);
    }
}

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
static __device__ __forceinline__ void ggml_cuda_store_mmq_few_vec4_t(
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
    ggml_cuda_store_mmq_few_vec4_t<true, true, true>(tile_d4, tile_ds4, col4, row, ch, nunits, ncg, ne11, xi);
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
static __device__ __forceinline__ void ggml_cuda_store_mmq_vec4_t(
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

static __device__ __forceinline__ void ggml_cuda_store_mmq_vec4(
        int4 * __restrict__ mmq_d4,
        int4 * __restrict__ mmq_ds4,
        const int    col4,
        const int    row,
        const int    ch,
        const int    n_kblocks,
        const int    ne11,
        const float4 xi) {
    ggml_cuda_store_mmq_vec4_t<true, true, true>(mmq_d4, mmq_ds4, col4, row, ch, n_kblocks, ne11, xi);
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
