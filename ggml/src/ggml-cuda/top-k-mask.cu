#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"

#include <climits>

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#endif

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const uint3 ne1_fd, const uint3 ne2_fd,
        const uint3 m1_fd, const uint3 m2_fd, const uint3 m3_fd,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const uint2   ir_dm1 = fast_div_modulo(blockIdx.x, ne1_fd);
    const uint2   ir_dm2 = fast_div_modulo(ir_dm1.x, ne2_fd);
    const int64_t i1     = ir_dm1.y;
    const int64_t i2     = ir_dm2.y;
    const int64_t i3     = ir_dm2.x;

    const int64_t mi1 = fastmodulo(ir_dm1.y, m1_fd);
    const int64_t mi2 = fastmodulo(ir_dm2.y, m2_fd);
    const int64_t mi3 = fastmodulo(ir_dm2.x, m3_fd);

    const T       * mask_row  = mask  + mi1*sm1 + mi2*sm2 + mi3*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, init_fastdiv_values(dst->ne[1]), init_fastdiv_values(dst->ne[2]),
            init_fastdiv_values(mask->ne[1]), init_fastdiv_values(mask->ne[2]), init_fastdiv_values(mask->ne[3]),
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const uint3 ne1_fd, const uint3 ne2_fd, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const uint3 n_blk_fd, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const uint2   ir_dm1 = fast_div_modulo(blockIdx.x, ne1_fd);
    const uint2   ir_dm2 = fast_div_modulo(ir_dm1.x, ne2_fd);
    const int64_t i1     = ir_dm1.y;
    const int64_t i2     = ir_dm2.y;
    const int64_t i3     = ir_dm2.x;

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    // the picks of the row, to rank each pick among them
    extern __shared__ int32_t picks[];
    for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
        picks[j] = top_k_row[j*sk0];
    }
    __syncthreads();

    const uint32_t e = blockIdx.y*blockDim.x + threadIdx.x;
    if ((int64_t) e < n_res) {
        int32_t c = -1;
        int64_t d = e;
        if ((int64_t) e < n_top*n_blk) {
            const uint2   e_dm = fast_div_modulo(e, n_blk_fd);
            const int64_t k    = e_dm.x;
            const int64_t b    = e_dm.y;
            const int32_t p    = picks[k];
            int64_t r = 0;
            for (int64_t j = 0; j < n_top; ++j) {
                r += picks[j] < p || (picks[j] == p && j < k);
            }
            d = r*n_blk + b;
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[b*sb0 + p*sb1] : p;
            }
        } else if ((int64_t) e < n_top*n_blk + n_extra) {
            c = extra[((int64_t) e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

#ifdef GGML_CUDA_USE_CUB
// Parallel block radix-sort path for top_k_rows when n_top <= BLOCK_SIZE * ITEMS_PER_THREAD:
// replaces the O(n_top * n_res) all-pairs rank loop with O(n_top) CUB BlockRadixSort in shared memory
// and emits dst_row[e] in fully coalesced order with 1 block per row.
template <typename T, int BLOCK_SIZE, int ITEMS_PER_THREAD, bool dual_i32 = false>
static __global__ void top_k_rows_kernel_cub_sort(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        int32_t * dst_i32,
        const int64_t n_res, const uint3 ne1_fd, const uint3 ne2_fd, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const uint3 n_blk_fd, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sdi1, const int64_t sdi2, const int64_t sdi3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    constexpr int N_SORT = BLOCK_SIZE * ITEMS_PER_THREAD;
    using BlockSort = cub::BlockRadixSort<int32_t, BLOCK_SIZE, ITEMS_PER_THREAD>;

    __shared__ union {
        typename BlockSort::TempStorage sort_storage;
        int32_t picks[N_SORT];
    } smem;

    const uint2   ir_dm1 = fast_div_modulo(blockIdx.x, ne1_fd);
    const uint2   ir_dm2 = fast_div_modulo(ir_dm1.x, ne2_fd);
    const int64_t i1     = ir_dm1.y;
    const int64_t i2     = ir_dm2.y;
    const int64_t i3     = ir_dm2.x;

    T             * dst_row     = dst     + i1*sd1  + i2*sd2  + i3*sd3;
    int32_t       * dst_i32_row = dual_i32 ? (dst_i32 + i1*sdi1 + i2*sdi2 + i3*sdi3) : nullptr;
    const int32_t * top_k_row   = top_k   + i1*sk1  + i2*sk2  + i3*sk3;

    ggml_cuda_pdl_sync();

    // Coalesced load of picks into smem, then blocked register load for BlockRadixSort.
    // When all picks are valid non-negative indices in [0, n_pick), bound radix sort to
    // [0, bit_width(n_pick)) instead of all 32 bits (e.g. 3 passes vs 8 passes at d=8192).
    bool all_in_range = true;
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = threadIdx.x + i * BLOCK_SIZE;
        const int32_t v = idx < n_top ? top_k_row[idx * sk0] : INT_MAX;
        smem.picks[idx] = v;
        if (idx < n_top && (v < 0 || v >= n_pick)) {
            all_in_range = false;
        }
    }
    const bool fast_bits = __syncthreads_and(all_in_range) && n_pick > 0 && n_pick < INT_MAX;

    bool local_sorted = true;
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = threadIdx.x + i * BLOCK_SIZE;
        if (idx + 1 < n_top && smem.picks[idx] > smem.picks[idx + 1]) {
            local_sorted = false;
        }
    }

    if (!__syncthreads_and(local_sorted)) {
        int32_t keys[ITEMS_PER_THREAD];
#pragma unroll
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            const int idx = threadIdx.x * ITEMS_PER_THREAD + i;
            keys[i] = (fast_bits && idx >= n_top) ? (int32_t) n_pick : smem.picks[idx];
        }
        __syncthreads();

        if (fast_bits) {
            const int end_bit = 32 - __clz((unsigned int) n_pick);
            BlockSort(smem.sort_storage).Sort(keys, 0, end_bit);
        } else {
            BlockSort(smem.sort_storage).Sort(keys);
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            smem.picks[threadIdx.x * ITEMS_PER_THREAD + i] = keys[i];
        }
        __syncthreads();
    }

    const int64_t n_top_blk = n_top * n_blk;
    const int64_t n_end_ext = n_top_blk + n_extra;
    for (uint32_t e = threadIdx.x; (int64_t) e < n_res; e += BLOCK_SIZE) {
        int32_t c = -1;
        if ((int64_t) e < n_top_blk) {
            const uint2   e_dm = fast_div_modulo(e, n_blk_fd);
            const int64_t k    = e_dm.x;
            const int64_t b    = e_dm.y;
            const int32_t p    = smem.picks[k];
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[b*sb0 + p*sb1] : p;
            }
        } else if ((int64_t) e < n_end_ext) {
            c = extra[((int64_t) e - n_top_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }
        if constexpr (dual_i32) {
            dst_row[e]     = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
            dst_i32_row[e] = c;
        } else if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[e] = c;
        } else {
            dst_row[e] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}
#endif // GGML_CUDA_USE_CUB

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size, bool dual_i32 = false>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        int32_t * dst_i32, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const uint3 n_grp1_fd, const uint3 ne2_fd, const int32_t n_kv, const int n_group,
        const int64_t n_top, const uint3 n_top_fd, const int64_t n_pick, const int64_t n_blk, const uint3 n_blk_fd, const int64_t n_extra, const uint3 n_extra_fd,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sdi1, const int64_t sdi2, const int64_t sdi3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig     = blockIdx.x;
    const uint2   ig_dm1 = fast_div_modulo(blockIdx.x, n_grp1_fd);
    const uint2   ig_dm2 = fast_div_modulo(ig_dm1.x, ne2_fd);
    const int64_t g      = ig_dm1.y;
    const int64_t i2     = ig_dm2.y;
    const int64_t i3     = ig_dm2.x;

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (dual_i32) {
            dst_i32[g*sdi1 + i2*sdi2 + i3*sdi3 + e] = c;
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        } else if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    const uint32_t n_group_top = (uint32_t) (n_group * n_top);
    for (uint32_t k = threadIdx.x; k < n_group_top; k += block_size) {
        const uint2   k_dm = fast_div_modulo(k, n_top_fd);
        const int     j    = (int) k_dm.x;
        const int64_t i1   = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[k_dm.y*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int      warp_count[n_warps];
    __shared__ int32_t  s_p[block_size];
    __shared__ uint32_t s_rows[block_size];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    const T val_zero = ggml_cuda_cast<T>(0.0f);
    const T val_ninf = ggml_cuda_cast<T>(-INFINITY);

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        if (rows != 0) {
            const int pos = before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            s_p[pos]    = (int32_t) p;
            s_rows[pos] = rows;
        }
        __syncthreads();

        if (total > 0) {
            const uint32_t total_emit = (uint32_t) (total * n_blk);
            const int64_t  e_base     = n_listed * n_blk;
            if constexpr (std::is_same_v<T, int32_t>) {
                T * dst_g = dst + g*sd1 + i2*sd2 + i3*sd3 + e_base;
                for (uint32_t k = threadIdx.x; k < total_emit; k += block_size) {
                    const uint2   dm = fast_div_modulo(k, n_blk_fd);
                    const int32_t pk = s_p[dm.x];
                    const int32_t c  = blocks ? blocks[dm.y*sb0 + pk*sb1] : pk;
                    dst_g[k] = (c >= 0 && c < n_kv) ? c : -1;
                }
            } else {
                T * dst_base = dst + i2*sd2 + i3*sd3 + e_base;
                int32_t * dst_i32_g = dual_i32 ? (dst_i32 + g*sdi1 + i2*sdi2 + i3*sdi3 + e_base) : nullptr;
                for (uint32_t k = threadIdx.x; k < total_emit; k += block_size) {
                    const uint2    dm    = fast_div_modulo(k, n_blk_fd);
                    const int32_t  pk    = s_p[dm.x];
                    const int32_t  c_raw = blocks ? blocks[dm.y*sb0 + pk*sb1] : pk;
                    const int32_t  c_ok  = (c_raw >= 0 && c_raw < n_kv) ? c_raw : -1;
                    const uint32_t rmask = c_ok >= 0 ? s_rows[dm.x] : 0u;
                    if constexpr (dual_i32) {
                        dst_i32_g[k] = c_ok;
                    }
                    for (int j = 0; j < n_group; ++j) {
                        dst_base[(g*n_group + j)*sd1 + k] = ((rmask >> j) & 1u) ? val_zero : val_ninf;
                    }
                }
            }
        }
        __syncthreads();
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t  e_extra       = n_listed*n_blk;
    const uint32_t n_group_extra = (uint32_t) (n_group * n_extra);
    for (uint32_t k = threadIdx.x; k < n_group_extra; k += block_size) {
        const uint2   k_dm = fast_div_modulo(k, n_extra_fd);
        const int     j    = (int) k_dm.x;
        const int64_t i1   = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[k_dm.y*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    const int64_t e_pad = e_extra + n_group*n_extra;
    if constexpr (std::is_same_v<T, int32_t>) {
        T * dst_g = dst + g*sd1 + i2*sd2 + i3*sd3;
        for (int64_t e = e_pad + threadIdx.x; e < n_res; e += block_size) {
            dst_g[e] = -1;
        }
    } else {
        if constexpr (dual_i32) {
            int32_t * dst_i32_g = dst_i32 + g*sdi1 + i2*sdi2 + i3*sdi3;
            for (int64_t e = e_pad + threadIdx.x; e < n_res; e += block_size) {
                dst_i32_g[e] = -1;
            }
        }
        T * dst_base = dst + i2*sd2 + i3*sd3;
        for (int j = 0; j < n_group; ++j) {
            T * dst_row = dst_base + (g*n_group + j)*sd1;
            for (int64_t e = e_pad + threadIdx.x; e < n_res; e += block_size) {
                dst_row[e] = val_ninf;
            }
        }
    }
}

template <typename T, bool dual_i32 = false>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * dst_i32 = nullptr) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(!dual_i32 || (dst_i32 != nullptr && dst_i32->nb[0] == sizeof(int32_t)));
    GGML_ASSERT(n_groups <= INT_MAX);

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    const int64_t n_top_v   = top_k->ne[0];
    const int64_t n_blk_v   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra_v = extra ? extra->ne[0] : 0;
    GGML_ASSERT(n_group * n_top_v   <= UINT32_MAX);
    GGML_ASSERT(n_group * n_extra_v <= UINT32_MAX);

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE, dual_i32>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            dual_i32 ? (int32_t *) dst_i32->data : nullptr,
            rows_of.get(),
            n_res, top_k->ne[1], init_fastdiv_values(n_grp1), init_fastdiv_values(top_k->ne[2]), n_kv, n_group,
            n_top_v, init_fastdiv_values(n_top_v > 0 ? n_top_v : 1), n_pick, n_blk_v, init_fastdiv_values(n_blk_v),
            n_extra_v, init_fastdiv_values(n_extra_v > 0 ? n_extra_v : 1),
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            dual_i32 ? dst_i32->nb[1]/si : 0, dual_i32 ? dst_i32->nb[2]/si : 0, dual_i32 ? dst_i32->nb[3]/si : 0,
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T, bool dual_i32 = false>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * dst_i32 = nullptr) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T, dual_i32>(ctx, dst, dst_i32);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(!dual_i32 || (dst_i32 != nullptr && dst_i32->nb[0] == sizeof(int32_t)));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t n_blk_v = blocks ? blocks->ne[0] : 1;
#ifdef GGML_CUDA_USE_CUB
    if (top_k->ne[0] > 0 && top_k->ne[0] <= 2048) {
        const dim3 grid_dims_s(ggml_nrows(dst), 1, 1);
        if (top_k->ne[0] <= 512) {
            const ggml_cuda_kernel_launch_params lp(grid_dims_s, dim3(256, 1, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(top_k_rows_kernel_cub_sort<T, 256, 2, dual_i32>, lp,
                    (const int32_t *) top_k->data,
                    score  ? (const float   *) score->data  : nullptr,
                    blocks ? (const int32_t *) blocks->data : nullptr,
                    extra  ? (const int32_t *) extra->data  : nullptr,
                    (T *) dst->data,
                    dual_i32 ? (int32_t *) dst_i32->data : nullptr,
                    n_res, init_fastdiv_values(dst->ne[1]), init_fastdiv_values(dst->ne[2]), n_kv,
                    top_k->ne[0], n_pick, n_blk_v, init_fastdiv_values(n_blk_v), extra ? extra->ne[0] : 0,
                    dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                    dual_i32 ? dst_i32->nb[1]/si : 0, dual_i32 ? dst_i32->nb[2]/si : 0, dual_i32 ? dst_i32->nb[3]/si : 0,
                    top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                    score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                    blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                    extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        } else {
            const ggml_cuda_kernel_launch_params lp(grid_dims_s, dim3(512, 1, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(top_k_rows_kernel_cub_sort<T, 512, 4, dual_i32>, lp,
                    (const int32_t *) top_k->data,
                    score  ? (const float   *) score->data  : nullptr,
                    blocks ? (const int32_t *) blocks->data : nullptr,
                    extra  ? (const int32_t *) extra->data  : nullptr,
                    (T *) dst->data,
                    dual_i32 ? (int32_t *) dst_i32->data : nullptr,
                    n_res, init_fastdiv_values(dst->ne[1]), init_fastdiv_values(dst->ne[2]), n_kv,
                    top_k->ne[0], n_pick, n_blk_v, init_fastdiv_values(n_blk_v), extra ? extra->ne[0] : 0,
                    dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                    dual_i32 ? dst_i32->nb[1]/si : 0, dual_i32 ? dst_i32->nb[2]/si : 0, dual_i32 ? dst_i32->nb[3]/si : 0,
                    top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                    score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                    blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                    extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        }
        return;
    }
#endif // GGML_CUDA_USE_CUB

    if constexpr (dual_i32) {
        top_k_rows_cuda<T, false>(ctx, dst);
        top_k_rows_cuda<int32_t, false>(ctx, dst_i32);
        return;
    }

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const size_t smem = top_k->ne[0]*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, init_fastdiv_values(dst->ne[1]), init_fastdiv_values(dst->ne[2]), n_kv,
            top_k->ne[0], n_pick, n_blk_v, init_fastdiv_values(n_blk_v), extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

void ggml_cuda_op_top_k_rows_dual(ggml_backend_cuda_context & ctx, ggml_tensor * dst_mask, ggml_tensor * dst_i32) {
    GGML_ASSERT(dst_i32->type == GGML_TYPE_I32);
    switch (dst_mask->type) {
        case GGML_TYPE_F16:
            top_k_rows_cuda<half, true>(ctx, dst_mask, dst_i32);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float, true>(ctx, dst_mask, dst_i32);
            break;
        default:
            GGML_ABORT("unsupported mask type");
    }
}
