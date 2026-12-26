#ifndef GGML_SYCL_LIGHTNING_INDEXER_HPP
#define GGML_SYCL_LIGHTNING_INDEXER_HPP

#include "common.hpp"

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_lightning_indexer_indexed(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                            const ggml_tensor * k_raw, const ggml_tensor * k_idx);

#endif // GGML_SYCL_LIGHTNING_INDEXER_HPP
