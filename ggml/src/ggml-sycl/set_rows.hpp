#ifndef GGML_SYCL_SET_ROWS_HPP
#define GGML_SYCL_SET_ROWS_HPP

#include "common.hpp"

void ggml_sycl_op_set_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_set_rows_concat_fill(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                       float fill_val, int64_t n_fill, const ggml_tensor * idxs,
                                       ggml_tensor * dst);

#endif // GGML_SYCL_SET_ROWS_HPP
