#include "fwht.hpp"
#include "cpy.hpp"

#include <cmath>
#define P 1.0f
#define N -1.0f

// constant Hadamard matrix via Paley I construction
static constexpr float H12[12][12] = {
    { P, P, P, P, P, P, P, P, P, P, P, P },
    { P, N, P, N, P, P, P, N, N, N, P, N },
    { P, N, N, P, N, P, P, P, N, N, N, P },
    { P, P, N, N, P, N, P, P, P, N, N, N },
    { P, N, P, N, N, P, N, P, P, P, N, N },
    { P, N, N, P, N, N, P, N, P, P, P, N },
    { P, N, N, N, P, N, N, P, N, P, P, P },
    { P, P, N, N, N, P, N, N, P, N, P, P },
    { P, P, P, N, N, N, P, N, N, P, N, P },
    { P, P, P, P, N, N, N, P, N, N, P, N },
    { P, N, P, P, P, N, N, N, P, N, N, P },
    { P, P, N, P, P, P, N, N, N, P, N, N }
};

static constexpr float H20[20][20] = {
    { P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, P },
    { P, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N },
    { P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P },
    { P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P },
    { P, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N },
    { P, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N, N },
    { P, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N, N },
    { P, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P, N },
    { P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N, P },
    { P, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P, N },
    { P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N, P },
    { P, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P, N },
    { P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P, P },
    { P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P, P },
    { P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P, P },
    { P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N, P },
    { P, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N, N },
    { P, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P, N },
    { P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N, P },
    { P, P, N, N, P, P, P, P, N, P, N, P, N, N, N, N, P, P, N, N }
};

#undef P
#undef N

template <int N, typename T>
static void fwht_kernel(const T * __restrict__ src, float * __restrict__ dst, const int64_t n_rows,
                        const float scale, const sycl::nd_item<2> & item) {
    const sycl::sub_group sg = item.get_sub_group();

    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int el_w = N / WARP_SIZE;
    static_assert(el_w >= 1 && N % WARP_SIZE == 0, "row must be a whole number of sub-group widths");

    float     reg[el_w];
    const int lane = sg.get_local_linear_id();

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = static_cast<float>(src[i * WARP_SIZE + lane]) * scale;
    }

    // Butterflies inside the sub-group. The partner of a lane with bit h clear is the
    // lower index of the pair, so it takes the sum and the upper takes lower - upper.
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // Butterflies across registers: h is a multiple of WARP_SIZE, so the partner of
    // element i*WARP_SIZE + lane lives in reg[i + h/WARP_SIZE] on the same lane.
#pragma unroll
    for (int h = WARP_SIZE; h < N; h *= 2) {
        const int step = h / WARP_SIZE;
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

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * WARP_SIZE + lane] = reg[i];
    }
}

template <int N, typename T>
static void launch_fwht(const T * src, float * dst, const int64_t n_rows, const float scale,
                        dpct::queue_ptr stream) {
    constexpr int rows_per_block = 4;

    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    // dim 1 is the fastest-varying, so a sub-group is exactly one row's WARP_SIZE lanes.
    const sycl::range<2> global(num_blocks * rows_per_block, WARP_SIZE);
    const sycl::range<2> local(rows_per_block, WARP_SIZE);

    stream->parallel_for(sycl::nd_range<2>(global, local),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             fwht_kernel<N, T>(src, dst, n_rows, scale, item);
                         });
}

// Wide blocks: one row per work-group instead of per sub-group, so each work-item
// keeps N/NT values rather than N/WARP_SIZE. Butterflies below the sub-group width
// still shuffle; those up to NT go through work-group local memory; the rest stay
// in registers.
template <int N, int NT, typename T>
static void fwht_kernel_wide(const T * __restrict__ src,
                             float * __restrict__ dst,
                             const int64_t            n_rows,
                             const float              scale,
                             const sycl::nd_item<2> & item,
                             float *                  smem) {
    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int el_w = N / NT;
    static_assert(el_w >= 1 && N % NT == 0, "row must be a whole number of work-group widths");

    const int tid = item.get_local_id(1);

    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = static_cast<float>(src[i * NT + tid]) * scale;
    }

    const sycl::sub_group sg   = item.get_sub_group();
    const int             lane = sg.get_local_linear_id();

    // Butterflies inside the sub-group, same pattern as the narrow kernel.
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // Butterflies from the sub-group width up to NT: the partner lane is outside
    // this sub-group, so it goes through work-group local memory instead of a shuffle.
    for (int h = WARP_SIZE; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            smem[j * NT + tid] = reg[j];
        }
        sycl::group_barrier(item.get_group());
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = smem[j * NT + (tid ^ h)];
            reg[j]           = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        sycl::group_barrier(item.get_group());
    }

    // Butterflies across registers: h is a multiple of NT, so the partner of element
    // i*NT + tid lives in reg[i + h/NT] on the same work-item.
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
        for (int j = 0; j < el_w; j += 2 * step) {
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <int N, int NT, typename T>
static void launch_fwht_wide(const T *       src,
                             float *         dst,
                             const int64_t   n_rows,
                             const float     scale,
                             dpct::queue_ptr stream) {
    const sycl::range<2> global(n_rows, NT);
    const sycl::range<2> local(1, NT);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(N), cgh);
        cgh.parallel_for(sycl::nd_range<2>(global, local),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             fwht_kernel_wide<N, NT, T>(src, dst, n_rows, scale, item, get_pointer(smem));
                         });
    });
}

template <int N, int m, typename T>
static void kronecker_kernel(const T * __restrict__ src,
                             float * __restrict__ dst,
                             const int64_t            n_rows,
                             const float              scale,
                             const sycl::nd_item<2> & item) {
    static_assert(m == 12 || m == 20, "block size has to be 12 or 20.");

    const sycl::sub_group sg = item.get_sub_group();

    const int64_t r = item.get_global_id(0);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int blocks_per_group = N / m;
    constexpr int el_w             = blocks_per_group / WARP_SIZE;
    static_assert(el_w >= 1 && blocks_per_group % WARP_SIZE == 0, "blocks_per_group must be a multiple of WARP_SIZE");
    float     reg[el_w * m];
    const int lane = sg.get_local_linear_id();

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int b_idx = i * WARP_SIZE + lane;

#pragma unroll
        for (int j = 0; j < m; ++j) {
            reg[i * m + j] = static_cast<float>(src[b_idx * m + j]) * scale;
        }
    }

#pragma unroll
    for (int b = 0; b < el_w; ++b) {
        float z[m] = { 0.0f };

#pragma unroll
        for (int i = 0; i < m; ++i) {
#pragma unroll
            for (int j = 0; j < m; ++j) {
                const float h = (m == 12 ? H12[j][i] : H20[j][i]);
                z[i] += reg[b * m + j] * h;
            }
        }

#pragma unroll
        for (int i = 0; i < m; ++i) {
            reg[b * m + i] = z[i];
        }
    }

#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
#pragma unroll
            for (int k = 0; k < m; ++k) {
                const float val  = reg[j * m + k];
                const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

                reg[j * m + k] = (lane & h) == 0 ? val + val2 : val2 - val;
            }
        }
    }

#pragma unroll
    for (int h = WARP_SIZE; h < blocks_per_group; h *= 2) {
        const int step = h / WARP_SIZE;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int s = 0; s < step; ++s) {
#pragma unroll
                for (int k = 0; k < m; ++k) {
                    const float x = reg[(j + s) * m + k];
                    const float y = reg[(j + s + step) * m + k];

                    reg[(j + s) * m + k]        = x + y;
                    reg[(j + s + step) * m + k] = x - y;
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int b_idx = i * WARP_SIZE + lane;
#pragma unroll
        for (int k = 0; k < m; ++k) {
            dst[b_idx * m + k] = reg[i * m + k];
        }
    }
}

template <int N, int m, typename T>
static void launch_kronecker(const T *       src,
                             float *         dst,
                             const int64_t   n_rows,
                             const float     scale,
                             dpct::queue_ptr stream) {
    constexpr int rows_per_block = 4;

    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    // dim 1 is the fastest-varying, so a sub-group is exactly one row's WARP_SIZE lanes.
    const sycl::range<2> global(num_blocks * rows_per_block, WARP_SIZE);
    const sycl::range<2> local(rows_per_block, WARP_SIZE);

    stream->parallel_for(sycl::nd_range<2>(global, local),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             kronecker_kernel<N, m, T>(src, dst, n_rows, scale, item);
                         });
}

template <typename T>
static bool ggml_sycl_op_fwht_impl(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = (int) src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *       src_d  = (const T *) src->data;
    float *         dst_d  = (float *) dst->data;
    dpct::queue_ptr stream = ctx.stream();

    const float scale = 1.0f / std::sqrt((float) n);

    switch (n) {
        case 64:
            launch_fwht<64>(src_d, dst_d, rows, scale, stream);
            return true;
        case 128:
            launch_fwht<128>(src_d, dst_d, rows, scale, stream);
            return true;
        case 256:
            launch_fwht<256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 512:
            launch_fwht<512>(src_d, dst_d, rows, scale, stream);
            return true;
        case 384:
            launch_kronecker<384, 12>(src_d, dst_d, rows, scale, stream);
            return true;
        case 768:
            launch_kronecker<768, 12>(src_d, dst_d, rows, scale, stream);
            return true;
        case 640:
            launch_kronecker<640, 20>(src_d, dst_d, rows, scale, stream);
            return true;
        case 1280:
            launch_kronecker<1280, 20>(src_d, dst_d, rows, scale, stream);
            return true;
        case 1024:
            launch_fwht_wide<1024, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 2048:
            launch_fwht_wide<2048, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 4096:
            launch_fwht_wide<4096, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 8192:
            launch_fwht_wide<8192, 256>(src_d, dst_d, rows, scale, stream);
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_op_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(src, dst)) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_sycl_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_sycl_op_fwht_impl<sycl::half>(ctx, src, dst);
        default:
            return false;
    }
}

template <int N, typename TIn, typename TOut>
static void fwht_set_rows_kernel(const TIn * __restrict__ src, const int64_t * __restrict__ idxs,
                                 char * __restrict__ dst_d, const int64_t n_head, const int64_t n_tokens,
                                 const size_t dst_nb1, const float scale,
                                 uint32_t * __restrict__ slm_q8,
                                 const sycl::nd_item<2> & item) {
    const sycl::sub_group sg = item.get_sub_group();

    const int64_t r      = item.get_global_id(0);
    const int64_t n_rows = n_head * n_tokens;
    if (r >= n_rows) {
        return;
    }

    constexpr int el_w = N / WARP_SIZE;
    static_assert(el_w >= 1 && N % WARP_SIZE == 0, "row must be a whole number of sub-group widths");

    src += r * N;

    float     reg[el_w];
    const int lane = sg.get_local_linear_id();

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = static_cast<float>(src[i * WARP_SIZE + lane]) * scale;
    }

#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = dpct::permute_sub_group_by_xor(sg, val, h, WARP_SIZE);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = WARP_SIZE; h < N; h *= 2) {
        const int step = h / WARP_SIZE;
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

    const int64_t tok     = r / n_head;
    const int64_t head    = r % n_head;
    const int64_t dst_row = idxs[tok];
    char *        row_ptr = dst_d + (size_t) dst_row * dst_nb1;

    if constexpr (std::is_same_v<TOut, block_q8_0>) {
        static_assert(WARP_SIZE == 16 && N % (2 * QK8_0) == 0, "block_q8_0 path requires WARP_SIZE=16 and even block count");
        constexpr int n_blk       = N / QK8_0;
        constexpr int n_u32_sg    = (n_blk * sizeof(block_q8_0)) / sizeof(uint32_t);
        char *        dst_head    = row_ptr + (size_t) head * n_blk * sizeof(block_q8_0);
        const bool    aligned_u32 = (reinterpret_cast<uintptr_t>(dst_head) & 3u) == 0;
        const int     sg_row      = (int) item.get_local_id(0);
        uint32_t *    sg_u32      = slm_q8 + sg_row * n_u32_sg;
        uint16_t *    sg_u16      = reinterpret_cast<uint16_t *>(sg_u32);

        auto quant_block_16 = [&](const float v0, const float v1, uint16_t & d_u16, uint32_t & q0_u, uint32_t & q1_u) {
            float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
#pragma unroll
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                amax = sycl::fmax(amax, dpct::permute_sub_group_by_xor(sg, amax, mask, WARP_SIZE));
            }
            const float d  = amax * (1.0f / 127.0f);
            const float id = amax != 0.0f ? 127.0f * sycl::native::recip(amax) : 0.0f;
            const int   i0 = sycl::clamp((int) sycl::round(v0 * id), -127, 127);
            const int   i1 = sycl::clamp((int) sycl::round(v1 * id), -127, 127);
            d_u16          = sycl::bit_cast<uint16_t>(sycl::half(d));
            q0_u           = (uint32_t) (uint8_t) (int8_t) i0;
            q1_u           = (uint32_t) (uint8_t) (int8_t) i1;
        };

#pragma unroll
        for (int b = 0; b < n_blk; ++b) {
            uint16_t d_u16 = 0;
            uint32_t q0_u  = 0;
            uint32_t q1_u  = 0;
            quant_block_16(reg[2 * b], reg[2 * b + 1], d_u16, q0_u, q1_u);
            const uint32_t pair0 = q0_u | (dpct::permute_sub_group_by_xor(sg, q0_u, 1, WARP_SIZE) << 8);
            const uint32_t pair1 = q1_u | (dpct::permute_sub_group_by_xor(sg, q1_u, 1, WARP_SIZE) << 8);
            uint16_t *     blk16 = sg_u16 + b * 17;
            if (lane == 0) {
                blk16[0] = d_u16;
            }
            if ((lane & 1) == 0) {
                const int half_idx = lane >> 1;
                blk16[1 + half_idx] = (uint16_t) pair0;
                blk16[9 + half_idx] = (uint16_t) pair1;
            }
        }
        sycl::group_barrier(sg);

        if (aligned_u32) {
            uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(dst_head);
#pragma unroll
            for (int off = 0; off + WARP_SIZE <= n_u32_sg; off += WARP_SIZE) {
                dst_u32[off + lane] = sg_u32[off + lane];
            }
            const int rem = n_u32_sg & (WARP_SIZE - 1);
            if (lane < rem) {
                const int idx = (n_u32_sg - rem) + lane;
                dst_u32[idx]  = sg_u32[idx];
            }
        } else {
            uint16_t *       p16     = reinterpret_cast<uint16_t *>(dst_head);
            constexpr int    n_u16   = n_u32_sg * 2;
#pragma unroll
            for (int off = 0; off + WARP_SIZE <= n_u16; off += WARP_SIZE) {
                p16[off + lane] = sg_u16[off + lane];
            }
            const int rem = n_u16 & (WARP_SIZE - 1);
            if (lane < rem) {
                const int idx = (n_u16 - rem) + lane;
                p16[idx]      = sg_u16[idx];
            }
        }
    } else {
        TOut * dst_p = reinterpret_cast<TOut *>(row_ptr) + head * N;
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            dst_p[i * WARP_SIZE + lane] = static_cast<TOut>(reg[i]);
        }
    }
}

template <int N, typename TIn, typename TOut, int ROWS_PER_BLOCK>
static void launch_fwht_set_rows_rpb(const TIn * src, const int64_t * idxs, char * dst_d, const int64_t n_head,
                                     const int64_t n_tokens, const size_t dst_nb1, const float scale,
                                     dpct::queue_ptr stream) {
    const int64_t n_rows     = n_head * n_tokens;
    const int64_t num_blocks = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    const sycl::range<2> global(num_blocks * ROWS_PER_BLOCK, WARP_SIZE);
    const sycl::range<2> local(ROWS_PER_BLOCK, WARP_SIZE);
    constexpr size_t     slm_words = std::is_same_v<TOut, block_q8_0>
        ? (size_t) ROWS_PER_BLOCK * ((N / QK8_0) * sizeof(block_q8_0) / sizeof(uint32_t))
        : 1;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> slm_q8(sycl::range<1>(slm_words), cgh);
        cgh.parallel_for(sycl::nd_range<2>(global, local),
                         [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             fwht_set_rows_kernel<N, TIn, TOut>(
                                 src, idxs, dst_d, n_head, n_tokens, dst_nb1, scale,
                                 slm_q8.template get_multi_ptr<sycl::access::decorated::no>().get(), item);
                         });
    });
}

template <int N, typename TIn, typename TOut>
static void launch_fwht_set_rows(const TIn * src, const int64_t * idxs, char * dst_d, const int64_t n_head,
                                 const int64_t n_tokens, const size_t dst_nb1, const float scale,
                                 dpct::queue_ptr stream) {
    const int64_t n_rows = n_head * n_tokens;
    if (n_rows <= 32) {
        launch_fwht_set_rows_rpb<N, TIn, TOut, 1>(src, idxs, dst_d, n_head, n_tokens, dst_nb1, scale, stream);
    } else {
        launch_fwht_set_rows_rpb<N, TIn, TOut, 4>(src, idxs, dst_d, n_head, n_tokens, dst_nb1, scale, stream);
    }
}

template <typename TIn, typename TOut>
static bool ggml_sycl_op_fwht_set_rows_impl(ggml_backend_sycl_context & ctx, const ggml_tensor * src, int64_t n_head,
                                            int64_t n_tokens, const ggml_tensor * idxs, ggml_tensor * dst) {
    const int       n      = (int) src->ne[0];
    const TIn *     src_d  = (const TIn *) src->data;
    const int64_t * idxs_d = (const int64_t *) idxs->data;
    char *          dst_d  = (char *) dst->data;
    const size_t    nb1    = dst->nb[1];
    dpct::queue_ptr stream = ctx.stream();
    const float     scale  = 1.0f / std::sqrt((float) n);

    switch (n) {
        case 64:
            launch_fwht_set_rows<64, TIn, TOut>(src_d, idxs_d, dst_d, n_head, n_tokens, nb1, scale, stream);
            return true;
        case 128:
            launch_fwht_set_rows<128, TIn, TOut>(src_d, idxs_d, dst_d, n_head, n_tokens, nb1, scale, stream);
            return true;
        case 256:
            launch_fwht_set_rows<256, TIn, TOut>(src_d, idxs_d, dst_d, n_head, n_tokens, nb1, scale, stream);
            return true;
        case 512:
            launch_fwht_set_rows<512, TIn, TOut>(src_d, idxs_d, dst_d, n_head, n_tokens, nb1, scale, stream);
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_op_fwht_set_rows(ggml_backend_sycl_context & ctx, const ggml_tensor * src, int64_t n_head,
                                int64_t n_tokens, const ggml_tensor * idxs, ggml_tensor * dst) {
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(idxs) || idxs->type != GGML_TYPE_I64 ||
            n_head <= 0 || n_tokens <= 0 || ggml_nrows(src) != n_head * n_tokens) {
        return false;
    }
    if (src->type == GGML_TYPE_F32) {
        if (dst->type == GGML_TYPE_Q8_0) {
            return ggml_sycl_op_fwht_set_rows_impl<float, block_q8_0>(ctx, src, n_head, n_tokens, idxs, dst);
        }
        if (dst->type == GGML_TYPE_F16) {
            return ggml_sycl_op_fwht_set_rows_impl<float, sycl::half>(ctx, src, n_head, n_tokens, idxs, dst);
        }
        if (dst->type == GGML_TYPE_F32) {
            return ggml_sycl_op_fwht_set_rows_impl<float, float>(ctx, src, n_head, n_tokens, idxs, dst);
        }
    } else if (src->type == GGML_TYPE_F16) {
        if (dst->type == GGML_TYPE_Q8_0) {
            return ggml_sycl_op_fwht_set_rows_impl<sycl::half, block_q8_0>(ctx, src, n_head, n_tokens, idxs, dst);
        }
        if (dst->type == GGML_TYPE_F16) {
            return ggml_sycl_op_fwht_set_rows_impl<sycl::half, sycl::half>(ctx, src, n_head, n_tokens, idxs, dst);
        }
        if (dst->type == GGML_TYPE_F32) {
            return ggml_sycl_op_fwht_set_rows_impl<sycl::half, float>(ctx, src, n_head, n_tokens, idxs, dst);
        }
    }
    return false;
}
