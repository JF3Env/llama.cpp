#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "q8_1-few-store.cuh"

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
