#ifndef GGML_SYCL_DENSE_HPP
#define GGML_SYCL_DENSE_HPP

#include "common.hpp"

// Dense weights times the inputs of up to 8 tokens in FP32 arithmetic (dense-kernels.hpp)

bool ggml_sycl_can_mul_mat_dense(const ggml_backend_sycl_context & ctx, const ggml_tensor * dst);

// returns false for a Q8_0 weight that is not in the reordered layout
bool ggml_sycl_mul_mat_dense(ggml_backend_sycl_context & ctx, const ggml_tensor * dst);

#endif  // GGML_SYCL_DENSE_HPP
