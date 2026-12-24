#include "dense.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "dense-kernels.hpp"
#include "ggml-backend-impl.h"

using namespace ggml_sycl_dense;

static constexpr int MIN_INPUTS  = 256;   // of a thread
static constexpr int MAX_BYTES   = 2048;  // of a row for one thread
static constexpr int MIN_THREADS = 512;   // half of the threads of a B-series GPU with 256 registers each

// The threads of a team share a row. Few long threads need fewer starts, but they must be enough to keep the memory busy.
static int inputs_of_thread(const ggml_tensor * w, int input_bytes) {
    int n = MIN_INPUTS;
    while (2 * n * input_bytes <= MAX_BYTES && w->ne[0] % (2 * n) == 0 && w->ne[1] / ROWS * (w->ne[0] / (2 * n)) >= MIN_THREADS) {
        n *= 2;
    }
    return n;
}

template <typename F> static void with_matrix_type(ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            return f([](auto... args) { return q8_0_matrix(args...); });
        case GGML_TYPE_F32:
            return f([](auto... args) { return float_matrix<float>(args...); });
        case GGML_TYPE_F16:
            return f([](auto... args) { return float_matrix<sycl::half>(args...); });
        case GGML_TYPE_BF16:
            return f([](auto... args) { return float_matrix<bf16_bits>(args...); });
        default:
            GGML_ABORT("no dense kernel for %s", ggml_type_name(type));
    }
}

bool ggml_sycl_can_mul_mat_dense(const ggml_backend_sycl_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    return g_ggml_sycl_dense_fp32 && g_ggml_sycl_enable_esimd && ggml_sycl_xmx_enabled(ctx.device) && dst->op == GGML_OP_MUL_MAT &&
           (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
           x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->ne[1] <= MAX_TOKENS && ggml_nrows(x) == x->ne[1] && ggml_nrows(w) == w->ne[1] &&
           ggml_is_contiguous(w) && x->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && w->ne[0] % MIN_INPUTS == 0 && w->ne[1] % ROWS == 0 &&
           w->ne[0] <= MIN_INPUTS * MAX_TEAM && w->buffer != nullptr && w->buffer->buft == ggml_backend_sycl_buffer_type(ctx.device) && (uintptr_t) w->data % 8 == 0;
}

template <int T, typename matrix_t> static void mul_mat(sycl::queue & q, int n_inputs, const matrix_t & m, const token_inputs & x, float * out, size_t out_stride) {
    constexpr int MAX_INPUTS = MAX_BYTES / matrix_t::INPUT_BYTES;
    if (n_inputs == 256) {
        launch_mul_mat<T, 256>(q, m, x, out, out_stride);
    } else if (n_inputs == 512) {
        launch_mul_mat<T, 512>(q, m, x, out, out_stride);
    } else if constexpr (MAX_INPUTS >= 1024) {
        if (n_inputs == 1024) {
            launch_mul_mat<T, 1024>(q, m, x, out, out_stride);
        } else if constexpr (MAX_INPUTS >= 2048) {
            launch_mul_mat<T, 2048>(q, m, x, out, out_stride);
        }
    }
}

bool ggml_sycl_mul_mat_dense(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w     = dst->src[0];
    const ggml_tensor * x     = dst->src[1];
    const auto *        extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    if (w->type == GGML_TYPE_Q8_0 && (extra == nullptr || !extra->optimized_feature.reorder)) {
        return false;
    }
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const token_inputs inputs{ static_cast<const float *>(x->data), x->nb[1] / sizeof(float), (int) x->ne[1] };
    with_matrix_type(w->type, [&](auto make) {
        const auto m = make(w->data, (int) w->ne[0], (int) w->ne[1]);
        const int  n = inputs_of_thread(w, m.INPUT_BYTES);
        const auto run = [&](auto tokens) { mul_mat<tokens>(*ctx.stream(), n, m, inputs, static_cast<float *>(dst->data), dst->nb[1] / sizeof(float)); };
        if (inputs.n_tokens == 1) {
            run(std::integral_constant<int, 1>{});
        } else if (inputs.n_tokens == 2) {
            run(std::integral_constant<int, 2>{});
        } else if (inputs.n_tokens <= 4) {
            run(std::integral_constant<int, 4>{});
        } else {
            run(std::integral_constant<int, 8>{});
        }
    });
    return true;
}

#else

bool ggml_sycl_can_mul_mat_dense(const ggml_backend_sycl_context &, const ggml_tensor *) {
    return false;
}

bool ggml_sycl_mul_mat_dense(ggml_backend_sycl_context &, ggml_tensor *) {
    return false;
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
