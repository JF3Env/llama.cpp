#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "set-rows.cuh"
#include "cpy-utils.cuh"
#include "q8_1-few-store.cuh"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

#if !defined(GGML_USE_HIP)
template <typename src_t, typename idx_t>
static __global__ void k_set_rows_q8_0_warp(const src_t * __restrict__ src0,
                                            const idx_t * __restrict__ src1,
                                            block_q8_0 * __restrict__ dst,
                                            const int64_t ne_total,
                                            const int64_t s01,
                                            const int64_t s02,
                                            const int64_t s03,
                                            const int64_t s10,
                                            const int64_t s11,
                                            const int64_t s12,
                                            const int64_t s1,
                                            const int64_t s2,
                                            const int64_t s3,
                                            const uint3   ne00,
                                            const uint3   ne01,
                                            const uint3   ne02,
                                            const uint3   ne11_fd,
                                            const uint3   ne12_fd) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (i >= ne_total) {
        return;
    }

    const int     lane   = threadIdx.x;
    const int64_t i_base = i * QK8_0;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src_block = src0 + i01*s01 + i02*s02 + i03*s03 + i00;
    block_q8_0  * dst_block = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_q8_0) + i00 / QK8_0;

    const float v    = ggml_cuda_cast<float>(src_block[lane]);
    const float amax = warp_reduce_max<QK8_0>(fabsf(v));
    const float d    = amax / ((1 << 7) - 1);
    const float id   = d ? 1.0f / d : 0.0f;

    if (lane == 0) {
        dst_block->d = d;
    }
    dst_block->qs[lane] = roundf(v * id);
}
#endif

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

#if !defined(GGML_USE_HIP)
        if constexpr (std::is_same_v<block_type, block_q8_0> && qk == QK8_0) {
            if (ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == QK8_0) {
                constexpr int warps_per_block = 4;
                const dim3 w_block(QK8_0, warps_per_block, 1);
                const dim3 w_grid((unsigned int) ((ne_total + warps_per_block - 1) / warps_per_block), 1, 1);
                const ggml_cuda_kernel_launch_params lp(w_grid, w_block, 0, stream);
                ggml_cuda_kernel_launch(k_set_rows_q8_0_warp<src_t, idx_t>, lp,
                    src0_d, src1_d, dst_d, ne_total, s01, s02, s03, s10, s11, s12, s1, s2, s3,
                    ne00_fd, ne01_fd, ne02_fd, ne11_fd, ne12_fd);
                return;
            }
        }
#endif

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda(
            src0_d, src1_d, (ggml_fp8_e4m3_t *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}

template <typename idx_t, typename dst_t>
static __global__ void k_set_rows_concat_fill(
        const float * __restrict__ src0,
        const idx_t * __restrict__ idxs,
        dst_t * __restrict__ dst,
        const float fill_val,
        const int64_t ne_raw,
        const int64_t ne_total_cols,
        const int64_t nrows,
        const int64_t s01,
        const int64_t s1) {
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (col >= ne_total_cols || row >= nrows) {
        return;
    }
    ggml_cuda_pdl_sync();
    const int64_t dst_row = (int64_t) idxs[row];
    ggml_cuda_pdl_lc();
    const float v = (col < ne_raw) ? src0[row * s01 + col] : fill_val;
    dst[dst_row * s1 + col] = ggml_cuda_cast<dst_t>(v);
}

template <typename idx_t, typename dst_t>
static void set_rows_concat_fill_launch(
        const float * src0_d, const idx_t * idxs_d, dst_t * dst_d,
        float fill_val, int64_t ne_raw, int64_t ne_total_cols, int64_t nrows,
        int64_t s01, int64_t s1, cudaStream_t stream) {
    const dim3 block_dims(CUDA_SET_ROWS_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims((unsigned int) ((ne_total_cols + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE), (unsigned int) nrows, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
    ggml_cuda_kernel_launch(k_set_rows_concat_fill<idx_t, dst_t>, lp,
        src0_d, idxs_d, dst_d, fill_val, ne_raw, ne_total_cols, nrows, s01, s1);
}

template <typename idx_t>
static __global__ void k_set_rows_concat_fill_q8_0_warp(
        const float * __restrict__ src0,
        const idx_t * __restrict__ idxs,
        block_q8_0 * __restrict__ dst,
        const float fill_val,
        const int64_t ne_raw,
        const int64_t nblks_total,
        const int64_t nrows,
        const int64_t s01,
        const int64_t s1) {
    const int64_t blk = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t row = blockIdx.y;
    if (blk >= nblks_total || row >= nrows) {
        return;
    }
    const int lane = threadIdx.x;
    ggml_cuda_pdl_sync();
    const int64_t dst_row = (int64_t) idxs[row];
    ggml_cuda_pdl_lc();

    const int64_t col  = blk * QK8_0 + lane;
    const float   v    = (col < ne_raw) ? src0[row * s01 + col] : fill_val;
    const float   amax = warp_reduce_max<QK8_0>(fabsf(v));
    const float   d    = amax / ((1 << 7) - 1);
    const float   id   = d ? 1.0f / d : 0.0f;
    block_q8_0 * dst_blk = dst + dst_row * s1 + blk;
    if (lane == 0) {
        dst_blk->d = d;
    }
    dst_blk->qs[lane] = roundf(v * id);
}

void ggml_cuda_op_set_rows_concat_fill(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, float fill_val,
        int64_t ne_pad, const ggml_tensor * idxs, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src0->nb[0] == sizeof(float));
    GGML_ASSERT(idxs->type == GGML_TYPE_I64 || idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_Q8_0);

    const int64_t ne_raw        = src0->ne[0];
    const int64_t ne_total_cols = ne_raw + ne_pad;
    const int64_t nrows         = src0->ne[1];
    GGML_ASSERT(dst->ne[0] == ne_total_cols && nrows > 0 && nrows <= 65535);
    const int64_t s01 = src0->nb[1] / sizeof(float);
    const int64_t s1  = dst->nb[1] / ggml_type_size(dst->type);
    const float * src0_d = (const float *) src0->data;
    cudaStream_t  stream = ctx.stream();

    if (dst->type == GGML_TYPE_Q8_0) {
        GGML_ASSERT(ne_raw % QK8_0 == 0 && ne_pad % QK8_0 == 0 && dst->nb[1] % sizeof(block_q8_0) == 0);
        GGML_ASSERT(ggml_cuda_info().devices[ctx.device].warp_size == QK8_0);
        const int64_t nblks_total = ne_total_cols / QK8_0;
        constexpr int warps_per_block = 4;
        const dim3 block_dims(QK8_0, warps_per_block, 1);
        const dim3 grid_dims((unsigned int) ((nblks_total + warps_per_block - 1) / warps_per_block), (unsigned int) nrows, 1);
        const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
        if (idxs->type == GGML_TYPE_I64) {
            ggml_cuda_kernel_launch(k_set_rows_concat_fill_q8_0_warp<int64_t>, lp,
                src0_d, (const int64_t *) idxs->data, (block_q8_0 *) dst->data, fill_val, ne_raw, nblks_total, nrows, s01, s1);
        } else {
            ggml_cuda_kernel_launch(k_set_rows_concat_fill_q8_0_warp<int32_t>, lp,
                src0_d, (const int32_t *) idxs->data, (block_q8_0 *) dst->data, fill_val, ne_raw, nblks_total, nrows, s01, s1);
        }
        return;
    }

    if (idxs->type == GGML_TYPE_I64) {
        const int64_t * idxs_d = (const int64_t *) idxs->data;
        if (dst->type == GGML_TYPE_F16) {
            set_rows_concat_fill_launch(src0_d, idxs_d, (half *) dst->data, fill_val, ne_raw, ne_total_cols, nrows, s01, s1, stream);
        } else if (dst->type == GGML_TYPE_F32) {
            set_rows_concat_fill_launch(src0_d, idxs_d, (float *) dst->data, fill_val, ne_raw, ne_total_cols, nrows, s01, s1, stream);
        } else {
            set_rows_concat_fill_launch(src0_d, idxs_d, (nv_bfloat16 *) dst->data, fill_val, ne_raw, ne_total_cols, nrows, s01, s1, stream);
        }
    } else {
        const int32_t * idxs_d = (const int32_t *) idxs->data;
        if (dst->type == GGML_TYPE_F16) {
            set_rows_concat_fill_launch(src0_d, idxs_d, (half *) dst->data, fill_val, ne_raw, ne_total_cols, nrows, s01, s1, stream);
        } else if (dst->type == GGML_TYPE_F32) {
            set_rows_concat_fill_launch(src0_d, idxs_d, (float *) dst->data, fill_val, ne_raw, ne_total_cols, nrows, s01, s1, stream);
        } else {
            set_rows_concat_fill_launch(src0_d, idxs_d, (nv_bfloat16 *) dst->data, fill_val, ne_raw, ne_total_cols, nrows, s01, s1, stream);
        }
    }
}
