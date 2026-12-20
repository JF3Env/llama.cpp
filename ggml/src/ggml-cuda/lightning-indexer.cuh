#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_lightning_indexer_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * get_rows, bool copy_ids);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
// the weights are const_w for all heads
void ggml_cuda_lightning_indexer_const_w(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float const_w);
