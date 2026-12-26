#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

struct ggml_cuda_q8_1_targets;

// also write q8_1 copies of dst for the matmuls that read it
void ggml_cuda_op_dsv4_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_q8_1_targets & q8_1);

// [SCALE -> [VIEW] -> SILU ->] MUL_MAT(w_up) -> DSV4_HC_PRE(gated) for one token: the gate is not written to memory
bool ggml_cuda_dsv4_hc_pre_gate_mm_supported(const ggml_tensor * mm, const ggml_tensor * hc_pre);
void ggml_cuda_op_dsv4_hc_pre_gate_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * hc_pre,
        const ggml_cuda_q8_1_targets & q8_1, ggml_tensor * scale_node = nullptr, bool write_scale_dst = false);

// SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL(norm_w), optionally with the gated shared expert added to x first:
// x + shexp*sigmoid(dot(w_gate, x_in)) or x + shexp*sigmoid(gate_in)
struct ggml_cuda_hc_post_rms_mul_args {
    const ggml_tensor * x       = nullptr;
    const ggml_tensor * scale   = nullptr;
    ggml_tensor *       hc_post = nullptr;
    const ggml_tensor * rms     = nullptr;
    const ggml_tensor * norm_w  = nullptr;
    ggml_tensor *       dst     = nullptr;
    const ggml_tensor * shexp   = nullptr;
    const ggml_tensor * w_gate  = nullptr;
    const ggml_tensor * x_in    = nullptr;
    const ggml_tensor * gate_in = nullptr;
};

bool ggml_cuda_dsv4_hc_post_rms_norm_mul_supported(const ggml_cuda_hc_post_rms_mul_args & args);
void ggml_cuda_op_dsv4_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_post_rms_mul_args & args,
        const ggml_cuda_q8_1_targets & q8_1);
