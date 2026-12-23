#pragma once

#include "common.hpp"

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_internal_top_k_rows_supported(const ggml_tensor * op);
void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_top_k_rows_dual(ggml_backend_sycl_context & ctx, ggml_tensor * dst_mask, ggml_tensor * dst_i32);

bool ggml_sycl_internal_dflash2_conv_supported(const ggml_tensor * op);
void ggml_sycl_op_dflash2_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
