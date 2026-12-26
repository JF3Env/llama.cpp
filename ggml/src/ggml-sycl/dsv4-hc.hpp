#ifndef GGML_SYCL_DSV4_HC_HPP
#define GGML_SYCL_DSV4_HC_HPP

#include "common.hpp"

struct ggml_sycl_hc_post_rms_mul_args {
    const ggml_tensor * moe_experts       = nullptr;
    const ggml_tensor * moe_experts_add   = nullptr;
    const ggml_tensor * moe_expert_scale  = nullptr;
    const ggml_tensor * moe_weights       = nullptr;
    int                 moe_n_expert_used = 0;
    const ggml_tensor * w_gate  = nullptr;
    const ggml_tensor * x_in    = nullptr;
    const ggml_tensor * gate_in = nullptr;
    const ggml_tensor * shexp   = nullptr;
    const ggml_tensor * x       = nullptr;
    const ggml_tensor * scale   = nullptr;
    ggml_tensor *       hc_post = nullptr;
    const ggml_tensor * rms     = nullptr;
    const ggml_tensor * norm_w  = nullptr;
    ggml_tensor *       dst     = nullptr;
};

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_dsv4_hc_pre_gate_mm_supported(int device, const ggml_tensor * mm, const ggml_tensor * hc);
void ggml_sycl_op_dsv4_hc_pre_gate_mm(ggml_backend_sycl_context & ctx, const ggml_tensor * mm, ggml_tensor * hc,
                                      const ggml_tensor * scale = nullptr, bool write_scale_dst = false);
void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                               const ggml_tensor * gate_scale_in = nullptr,
                               const ggml_tensor * gate_scale_out = nullptr);

bool ggml_sycl_dsv4_hc_post_rms_norm_mul_supported(int device, const ggml_sycl_hc_post_rms_mul_args & args);
void ggml_sycl_op_dsv4_hc_post_rms_norm_mul(ggml_backend_sycl_context & ctx,
                                            const ggml_sycl_hc_post_rms_mul_args & args);

void ggml_sycl_op_sigmoid_bcast_mul_add(ggml_backend_sycl_context & ctx, const ggml_tensor * gate_in,
                                        const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst);
void ggml_sycl_op_dot_sigmoid_bcast_mul_add(ggml_backend_sycl_context & ctx, const ggml_tensor * w_gate,
                                            const ggml_tensor * x, const ggml_tensor * shexp,
                                            const ggml_tensor * moe_out, ggml_tensor * dst);

#endif // GGML_SYCL_DSV4_HC_HPP
