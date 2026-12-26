#pragma once

#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_sycl_gated_delta_net_fused_cache {
    void *    data;                       // rollback slot 0
    int64_t   slot_stride;                // between rollback slots (0 when K==1)
    ggml_type state_type = GGML_TYPE_F32; // F32 or F16

    // replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

// fused-kernel prologue: raw q/k rms_norm+scale, alpha softplus+mul, beta sigmoid, optional norm+gate epilogue
struct ggml_sycl_gated_delta_net_prologue {
    const ggml_tensor * q     = nullptr;
    const ggml_tensor * k     = nullptr;
    const ggml_tensor * alpha = nullptr;
    const ggml_tensor * beta  = nullptr;
    const float *       dt    = nullptr;
    const float *       a     = nullptr;
    float               eps   = 0.0f;
    float               qk_scale = 1.0f;

    bool                fuse_norm_gate = false;
    bool                norm_gate_silu = false;
    float               norm_eps       = 0.0f;
    const float *       norm_w         = nullptr;
    const float *       norm_gate      = nullptr;
    float *             norm_dst       = nullptr;
    int64_t             norm_w_s1      = 0;
    int64_t             norm_g_s1      = 0;
    int64_t             norm_g_s2      = 0;
    int64_t             norm_g_s3      = 0;
};

void ggml_sycl_op_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_sycl_try_gdn_cache_fusion)
void ggml_sycl_op_gated_delta_net_fused_cache(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              ggml_sycl_gated_delta_net_fused_cache cache);

void ggml_sycl_op_gated_delta_net_prologue(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                           ggml_sycl_gated_delta_net_fused_cache cache,
                                           const ggml_sycl_gated_delta_net_prologue & prologue);
