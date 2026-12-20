#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"
#include "q8_1-few-store.cuh"

static inline bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// acquire q8_1_cache producer slots (SLOT_MMVQ and/or SLOT_MMQ_FEW_D4 / SLOT_MMQ_FEW_DS4) for downstream quantized MUL_MAT/MUL_MAT_ID consumers
ggml_cuda_q8_1_targets ggml_cuda_q8_1_try_acquire_producer_targets(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int start_idx,
        const ggml_tensor * produced_dst, bool require_pad_multiple = true,
        ggml_cuda_q8_1_few_mode few_mode = GGML_CUDA_Q8_1_FEW_NONE, bool allow_few_3d = false);

// acquire a q8_1_cache SLOT_MMVQ buffer for a dual-output producer if a downstream quantized MUL_MAT/MUL_MAT_ID will consume dst via MMVQ
void * ggml_cuda_q8_1_try_acquire_producer(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int start_idx, const ggml_tensor * produced_dst, bool require_pad_multiple = true);
// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);
