#include "fill.cuh"
#include "convert.cuh"

#define CUDA_FILL_BLOCK_SIZE 256

template <typename T>
static __global__ void fill_kernel(T * dst, const int64_t k, const T value) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    dst[i] = value;
}

static __global__ void fill_kernel_f32_vec4(float4 * __restrict__ dst4, const int64_t k4, const float value) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k4) {
        return;
    }
    ggml_cuda_pdl_sync();
    dst4[i] = make_float4(value, value, value, value);
}

void ggml_cuda_op_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(dst));

    float value;
    memcpy(&value, dst->op_params, sizeof(float));

    const int64_t k = ggml_nelements(dst);
    if (k == 0) {
        return;
    }

    switch (dst->type) {
        case GGML_TYPE_F32:
            if ((k % 4) == 0 && (((uintptr_t) dst_d) & 15) == 0) {
                const int64_t k4 = k / 4;
                const int bs = k4 <= 1024 ? 64 : (k4 <= 16384 ? 128 : CUDA_FILL_BLOCK_SIZE);
                const int64_t num_blocks = (k4 + bs - 1) / bs;
                const ggml_cuda_kernel_launch_params lp((dim3) num_blocks, bs, 0, stream);
                ggml_cuda_kernel_launch(fill_kernel_f32_vec4, lp, (float4 *) dst_d, k4, value);
            } else {
                const int64_t num_blocks = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
                const ggml_cuda_kernel_launch_params lp((dim3) num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream);
                ggml_cuda_kernel_launch(fill_kernel<float>, lp, (float *) dst_d, k, value);
            }
            break;
        case GGML_TYPE_F16: {
            const int64_t num_blocks = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
            const ggml_cuda_kernel_launch_params lp((dim3) num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream);
            ggml_cuda_kernel_launch(fill_kernel<half>, lp, (half *) dst_d, k, ggml_cuda_cast<half>(value));
            break;
        }
        case GGML_TYPE_BF16: {
            const int64_t num_blocks = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;
            const ggml_cuda_kernel_launch_params lp((dim3) num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream);
            ggml_cuda_kernel_launch(fill_kernel<nv_bfloat16>, lp, (nv_bfloat16 *) dst_d, k, ggml_cuda_cast<nv_bfloat16>(value));
            break;
        }
        default:
            GGML_ABORT("unsupported type");
    }
}
