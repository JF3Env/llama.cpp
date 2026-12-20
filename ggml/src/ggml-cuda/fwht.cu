#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fwht.cuh"

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

template <int N, typename T>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
    }

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <typename T>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 2048:
                ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 4096:
                ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst);
        default:
            return false;
    }
}

#if !defined(GGML_USE_HIP)
// Fused warp-level FWHT + Q8_0 quantization scatter into KV cache:
// reg[i] across 32 warp lanes is already one exact 32-element block_q8_0, avoiding SMEM, barriers, and intermediate F32 DRAM traffic.
template <int N, typename T, typename idx_t>
__launch_bounds__(4 * QK8_0, 1)
static __global__ void fwht_cuda_set_rows_q8_0(
        const T * __restrict__ src,
        const idx_t * __restrict__ idxs,
        block_q8_0 * __restrict__ dst,
        const int64_t n_heads,
        const int64_t n_tokens,
        const int64_t s1_blk,
        const float   scale) {
    constexpr int el_w = N / QK8_0;
    static_assert(N % QK8_0 == 0, "bad FWHT Q8_0 shape");

    const int64_t head = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (head >= n_heads) {
        return;
    }

    const int lane = threadIdx.x;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    for (int64_t tok = (int64_t) blockIdx.y; tok < n_tokens; tok += (int64_t) gridDim.y) {
        const T * src_row = src + (tok * n_heads + head) * N;
        float reg[el_w];
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            reg[i] = ggml_cuda_cast<float>(src_row[i * QK8_0 + lane]) * scale;
        }

#pragma unroll
        for (int h = 1; h < QK8_0; h *= 2) {
#pragma unroll
            for (int j = 0; j < el_w; ++j) {
                const float val  = reg[j];
                const float val2 = ggml_cuda_shfl_xor(val, h, QK8_0);
                reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
            }
        }

#pragma unroll
        for (int h = QK8_0; h < N; h *= 2) {
            const int step = h / QK8_0;
#pragma unroll
            for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
                for (int k = 0; k < step; ++k) {
                    const float x = reg[j + k];
                    const float y = reg[j + k + step];
                    reg[j + k]        = x + y;
                    reg[j + k + step] = x - y;
                }
            }
        }

        const int64_t dst_row = (int64_t) idxs[tok];
        block_q8_0 * dst_head = dst + dst_row * s1_blk + head * el_w;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const float v    = reg[i];
            const float amax = warp_reduce_max<QK8_0>(fabsf(v));
            const float d    = amax / ((1 << 7) - 1);
            const float id   = d ? 1.0f / d : 0.0f;
            if (lane == 0) {
                dst_head[i].d = d;
            }
            dst_head[i].qs[lane] = roundf(v * id);
        }
    }
}

template <typename T, typename idx_t>
static void fwht_set_rows_q8_0_launch(
        const T * src_d, const idx_t * idxs_d, block_q8_0 * dst_d,
        const int n, const int64_t n_heads, const int64_t n_tokens, const int64_t s1_blk, cudaStream_t stream) {
    constexpr int rows_per_block = 4;
    const dim3 block_dims(QK8_0, rows_per_block, 1);
    const dim3 grid_dims((unsigned int) ((n_heads + rows_per_block - 1) / rows_per_block),
                         (unsigned int) std::min<int64_t>(n_tokens, 65535), 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
    const float scale = 1.0f / sqrtf((float) n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda_set_rows_q8_0<64, T, idx_t>, lp, src_d, idxs_d, dst_d, n_heads, n_tokens, s1_blk, scale);
            return;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda_set_rows_q8_0<128, T, idx_t>, lp, src_d, idxs_d, dst_d, n_heads, n_tokens, s1_blk, scale);
            return;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda_set_rows_q8_0<256, T, idx_t>, lp, src_d, idxs_d, dst_d, n_heads, n_tokens, s1_blk, scale);
            return;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda_set_rows_q8_0<512, T, idx_t>, lp, src_d, idxs_d, dst_d, n_heads, n_tokens, s1_blk, scale);
            return;
        default:
            GGML_ABORT("unsupported FWHT Q8_0 width %d", n);
    }
}
#endif

bool ggml_cuda_op_fwht_set_rows_q8_0_supported(
        const ggml_tensor * fwht,
        const ggml_tensor * resh,
        const ggml_tensor * view,
        const ggml_tensor * set_rows) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(fwht, resh, view, set_rows);
    return false;
#else
    if (fwht == nullptr || resh == nullptr || view == nullptr || set_rows == nullptr) {
        return false;
    }
    if (!ggml_cuda_op_mul_mat_use_fwht(fwht)) {
        return false;
    }
    const ggml_tensor * src = fwht->src[1];
    if (src == nullptr || (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t n = fwht->ne[0];
    if (n != 64 && n != 128 && n != 256 && n != 512) {
        return false;
    }
    if (resh->op != GGML_OP_RESHAPE || resh->src[0] != fwht || resh->view_src != fwht || resh->view_offs != 0 ||
            resh->type != GGML_TYPE_F32 || !ggml_is_contiguous(resh)) {
        return false;
    }
    if (view->op != GGML_OP_VIEW || view->src[0] != resh || (view->view_src != resh && view->view_src != fwht) ||
            view->view_offs != 0 || view->type != GGML_TYPE_F32 || !ggml_is_contiguous(view) ||
            view->ne[0] <= 0 || view->ne[1] <= 0 || view->ne[2] != 1 || view->ne[3] != 1 ||
            (view->ne[0] % n) != 0 || ggml_nelements(view) != ggml_nelements(fwht)) {
        return false;
    }
    if (set_rows->op != GGML_OP_SET_ROWS || set_rows->src[0] != view || set_rows->type != GGML_TYPE_Q8_0 ||
            set_rows->ne[0] != view->ne[0] || set_rows->ne[2] != 1 || set_rows->ne[3] != 1 ||
            set_rows->nb[0] != sizeof(block_q8_0) || (set_rows->nb[1] % sizeof(block_q8_0)) != 0) {
        return false;
    }
    const ggml_tensor * idxs = set_rows->src[1];
    if (idxs == nullptr || (idxs->type != GGML_TYPE_I64 && idxs->type != GGML_TYPE_I32) || !ggml_is_contiguous(idxs) ||
            idxs->ne[0] != view->ne[1] || idxs->ne[1] != 1 || idxs->ne[2] != 1 || idxs->ne[3] != 1) {
        return false;
    }
    return ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == QK8_0;
#endif
}

void ggml_cuda_op_fwht_set_rows_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * fwht,
        const ggml_tensor * view,
        ggml_tensor * set_rows) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, fwht, view, set_rows);
    GGML_ABORT("fwht_set_rows_q8_0 not supported on HIP");
#else
    const ggml_tensor * src  = fwht->src[1];
    const ggml_tensor * idxs = set_rows->src[1];
    const int     n        = (int) fwht->ne[0];
    const int64_t n_chunks = view->ne[0] / n;
    const int64_t n_tokens = view->ne[1];
    const int64_t s1_blk   = set_rows->nb[1] / sizeof(block_q8_0);
    block_q8_0 *  dst_d    = (block_q8_0 *) set_rows->data;
    cudaStream_t  stream   = ctx.stream();

    if (src->type == GGML_TYPE_F32) {
        if (idxs->type == GGML_TYPE_I64) {
            fwht_set_rows_q8_0_launch((const float *) src->data, (const int64_t *) idxs->data, dst_d, n, n_chunks, n_tokens, s1_blk, stream);
        } else {
            fwht_set_rows_q8_0_launch((const float *) src->data, (const int32_t *) idxs->data, dst_d, n, n_chunks, n_tokens, s1_blk, stream);
        }
    } else {
        if (idxs->type == GGML_TYPE_I64) {
            fwht_set_rows_q8_0_launch((const half *) src->data, (const int64_t *) idxs->data, dst_d, n, n_chunks, n_tokens, s1_blk, stream);
        } else {
            fwht_set_rows_q8_0_launch((const half *) src->data, (const int32_t *) idxs->data, dst_d, n, n_chunks, n_tokens, s1_blk, stream);
        }
    }
#endif
}
