#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"

#include <cstdint>
#include <cstring>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
    ggml_type       state_in_type;
    ggml_type       state_out_type;
};

static __device__ __forceinline__ float gdn_load_state_scalar(const void * ptr, int64_t idx, ggml_type t) {
    if (t == GGML_TYPE_BF16) {
        return ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(ptr)[idx]);
    }
    if (t == GGML_TYPE_F16) {
        return __half2float(reinterpret_cast<const half *>(ptr)[idx]);
    }
    return reinterpret_cast<const float *>(ptr)[idx];
}

static __device__ __forceinline__ void gdn_store_state_scalar(void * ptr, int64_t idx, float val, ggml_type t) {
    if (t == GGML_TYPE_BF16) {
        reinterpret_cast<nv_bfloat16 *>(ptr)[idx] = ggml_cuda_cast<nv_bfloat16>(val);
    } else if (t == GGML_TYPE_F16) {
        reinterpret_cast<half *>(ptr)[idx] = __float2half_rn(val);
    } else {
        reinterpret_cast<float *>(ptr)[idx] = val;
    }
}

template <typename state_t>
static __device__ __forceinline__ float4 gdn_load_state4(const state_t * ptr, int idx4);

template <>
__device__ __forceinline__ float4 gdn_load_state4<float>(const float * ptr, int idx4) {
    return reinterpret_cast<const float4 *>(ptr)[idx4];
}

template <>
__device__ __forceinline__ float4 gdn_load_state4<half>(const half * ptr, int idx4) {
    const uint2 u = reinterpret_cast<const uint2 *>(ptr)[idx4];
    half2 h0, h1;
    memcpy(&h0, &u.x, sizeof(h0));
    memcpy(&h1, &u.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <>
__device__ __forceinline__ float4 gdn_load_state4<nv_bfloat16>(const nv_bfloat16 * ptr, int idx4) {
    const uint2 u = reinterpret_cast<const uint2 *>(ptr)[idx4];
#if defined(GGML_USE_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nv_bfloat162 b0, b1;
    memcpy(&b0, &u.x, sizeof(b0));
    memcpy(&b1, &u.y, sizeof(b1));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
#else
    nv_bfloat16 b[4];
    memcpy(b, &u, sizeof(b));
    return make_float4(ggml_cuda_cast<float>(b[0]), ggml_cuda_cast<float>(b[1]),
                       ggml_cuda_cast<float>(b[2]), ggml_cuda_cast<float>(b[3]));
#endif
}

template <typename state_t>
static __device__ __forceinline__ void gdn_store_state4(state_t * ptr, int idx4, float4 v);

template <>
__device__ __forceinline__ void gdn_store_state4<float>(float * ptr, int idx4, float4 v) {
    reinterpret_cast<float4 *>(ptr)[idx4] = v;
}

template <>
__device__ __forceinline__ void gdn_store_state4<half>(half * ptr, int idx4, float4 v) {
    const half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 u;
    memcpy(&u.x, &h0, sizeof(h0));
    memcpy(&u.y, &h1, sizeof(h1));
    reinterpret_cast<uint2 *>(ptr)[idx4] = u;
}

template <>
__device__ __forceinline__ void gdn_store_state4<nv_bfloat16>(nv_bfloat16 * ptr, int idx4, float4 v) {
#if defined(GGML_USE_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 u;
    memcpy(&u.x, &b0, sizeof(b0));
    memcpy(&u.y, &b1, sizeof(b1));
    reinterpret_cast<uint2 *>(ptr)[idx4] = u;
#else
    nv_bfloat16 b[4] = {
        ggml_cuda_cast<nv_bfloat16>(v.x), ggml_cuda_cast<nv_bfloat16>(v.y),
        ggml_cuda_cast<nv_bfloat16>(v.z), ggml_cuda_cast<nv_bfloat16>(v.w)
    };
    uint2 u;
    memcpy(&u, b, sizeof(u));
    reinterpret_cast<uint2 *>(ptr)[idx4] = u;
#endif
}

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const void *  curr_state,
                                     float *       dst,
                                     void *        state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128 && std::is_same_v<T, float>), "the prologue is for F32, S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v + col * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = gdn_load_state_scalar(curr_state, state_in_offset + i, rep.state_in_type);
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                gdn_store_state_scalar(state, state_out_offset + col * S_v + r * lanes_per_col + lane_in_col, s_shard[r], rep.state_out_type);
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
            q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                const int64_t slot_off = state_out_offset + target_slot * state_slot_stride + col * S_v;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    gdn_store_state_scalar(state, slot_off + i, s_shard[r], rep.state_out_type);
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            gdn_store_state_scalar(state, state_out_offset + col * S_v + i, s_shard[r], rep.state_out_type);
        }
    }
}

// Vectorized float4 (128-bit coalesced LDG.E.128 / STG.E.128) S_v=128 GDN kernel for !KDA.
// Each warp segment of lanes_per_col lanes owns 1 state column (128 floats = 32 float4s -> 128B/256B coalesced).
// For multi-token prologue execution (!single_token && prologue), the 8-warp CTA (32 cols/CTA)
// cooperatively precomputes chunks of 8 tokens into shared memory (9.4 KiB): 1 warp per token loads
// k/q (coalesced LDG.E.128) and v (128B coalesced), computes bit-exact 8-lane k_sq/q_sq simultaneously
// across lanes 0..15, runs MUFU transcendentals once per token (instead of 32x per CTA), and stages
// raw k/q/v + (g_val, g_log, beta, k_scale, out_scale) in SMEM so the inner state loop has zero MUFU,
// zero global k/q/v loads, and bit-exact floating-point parity with the non-SMEM path.
struct gdn_vec4_chunk_smem {
    static constexpr int T_CHUNK = 8;
    float4 k[T_CHUNK][32];
    float4 q[T_CHUNK][32];
    float  v[T_CHUNK][32];
    float  g_val[T_CHUNK];
    float  g_log[T_CHUNK];
    float  beta[T_CHUNK];
    float  k_scale[T_CHUNK];
    float  out_scale[T_CHUNK];
};
struct gdn_vec4_empty_smem {};

template <typename state_t, bool keep_rs_t, bool replay = false, int cols_per_warp = 2, bool prologue = false, bool single_token = false, int max_warps = 4>
__global__ void __launch_bounds__(32 * max_warps, max_warps == 8 ? 3 : (cols_per_warp == 2 ? 8 : 6))
gated_delta_net_cuda_vec4(
        const float *   __restrict__ q,
        const float *   __restrict__ k,
        const float *   __restrict__ v,
        const float *   __restrict__ g,
        const float *   __restrict__ beta,
        const state_t * __restrict__ curr_state,
        float *         __restrict__ dst,
        state_t *       __restrict__ state,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       n_seqs,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale,
        int64_t       state_slot_stride,
        int           K,
        const gdn_replay_args rep) {
#if defined(__CUDA_ARCH__)
    constexpr int S_v           = 128;
    constexpr int S_v4          = S_v / 4; // 32 float4s per column
    constexpr int warp_size     = 32;
    constexpr int lanes_per_col = warp_size / cols_per_warp; // 16 (cpw=2) or 8 (cpw=4)
    constexpr int vec_per_lane  = S_v4 / lanes_per_col;      // 2  (cpw=2) or 4 (cpw=4)
    static_assert(S_v4 % lanes_per_col == 0, "S_v4 must be a multiple of lanes_per_col");
    static_assert(!prologue || !keep_rs_t, "prologue does not support keep_rs_t");

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col         = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;

    const int64_t state_in_offset  = (sequence * H + h_idx) * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    const state_t * curr_state_col = curr_state + state_in_offset  + col * S_v;
    state_t *       state_col      = state      + state_out_offset + col * S_v;

    float4 s_shard[vec_per_lane];

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < vec_per_lane; r++) {
        s_shard[r] = gdn_load_state4(curr_state_col, r * lanes_per_col + lane_in_col);
    }

    constexpr bool use_smem_prologue = !single_token && prologue;
    __shared__ typename std::conditional<use_smem_prologue, gdn_vec4_chunk_smem, gdn_vec4_empty_smem>::type smem;

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        if constexpr (use_smem_prologue) {
            constexpr int T_CHUNK = gdn_vec4_chunk_smem::T_CHUNK;
            const int col_base   = blockIdx.z * blockDim.y * cols_per_warp;
            const int col_local  = threadIdx.y * cols_per_warp + col_in_warp;
            const int n_cols_cta = blockDim.y * cols_per_warp;
            const float * pv_cta = pv + col_base;
            for (int t0 = 0; t0 < n_r; t0 += T_CHUNK) {
                const int n_chunk = (n_r - t0) < T_CHUNK ? (n_r - t0) : T_CHUNK;
                for (int dt = threadIdx.y; dt < n_chunk; dt += blockDim.y) {
                    const int t = t0 + dt;
                    const float4 * k_t4 = (const float4 *) (pk + t * rep.sk2);
                    smem.k[dt][lane] = k_t4[lane];
                    if (lane < n_cols_cta) {
                        smem.v[dt][lane] = pv_cta[t * rep.sv2 + lane];
                    }
                    if (lane == 0) {
                        smem.g_val[dt] = expf(pgb[t * rep.sg2]);
                        smem.beta[dt]  = pgb[(rep.n_pend + t) * rep.sg2];
                    }
                }
                __syncthreads();

                for (int dt = 0; dt < n_chunk; dt++) {
                    float4 k_reg[vec_per_lane];
#pragma unroll
                    for (int r = 0; r < vec_per_lane; r++) {
                        k_reg[r] = smem.k[dt][r * lanes_per_col + lane_in_col];
                    }
                    const float v_col    = smem.v[dt][col_local];
                    const float g_val    = smem.g_val[dt];
                    const float beta_val = smem.beta[dt];

                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < vec_per_lane; r++) {
                        kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
                        kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
                        kv_shard = fmaf(s_shard[r].z, k_reg[r].z, kv_shard);
                        kv_shard = fmaf(s_shard[r].w, k_reg[r].w, kv_shard);
                    }
                    const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
                    const float delta_col = (v_col - g_val * kv_col) * beta_val;

#pragma unroll
                    for (int r = 0; r < vec_per_lane; r++) {
                        s_shard[r].x = fmaf(k_reg[r].x, delta_col, g_val * s_shard[r].x);
                        s_shard[r].y = fmaf(k_reg[r].y, delta_col, g_val * s_shard[r].y);
                        s_shard[r].z = fmaf(k_reg[r].z, delta_col, g_val * s_shard[r].z);
                        s_shard[r].w = fmaf(k_reg[r].w, delta_col, g_val * s_shard[r].w);
                    }
                }
                __syncthreads();
            }
        } else {
            for (int t = 0; t < n_r; t++) {
                const float4 * k_t4     = (const float4 *) (pk + t * rep.sk2);
                const float    v_col    = pv[t * rep.sv2 + col];
                const float    g_val    = expf(pgb[t * rep.sg2]);
                const float    beta_val = pgb[(rep.n_pend + t) * rep.sg2];

                float4 k_reg[vec_per_lane];
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < vec_per_lane; r++) {
                    k_reg[r] = k_t4[r * lanes_per_col + lane_in_col];
                    kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
                    kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
                    kv_shard = fmaf(s_shard[r].z, k_reg[r].z, kv_shard);
                    kv_shard = fmaf(s_shard[r].w, k_reg[r].w, kv_shard);
                }
                const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
                const float delta_col = (v_col - g_val * kv_col) * beta_val;

#pragma unroll
                for (int r = 0; r < vec_per_lane; r++) {
                    s_shard[r].x = fmaf(k_reg[r].x, delta_col, g_val * s_shard[r].x);
                    s_shard[r].y = fmaf(k_reg[r].y, delta_col, g_val * s_shard[r].y);
                    s_shard[r].z = fmaf(k_reg[r].z, delta_col, g_val * s_shard[r].z);
                    s_shard[r].w = fmaf(k_reg[r].w, delta_col, g_val * s_shard[r].w);
                }
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < vec_per_lane; r++) {
                gdn_store_state4(state_col, r * lanes_per_col + lane_in_col, s_shard[r]);
            }
        }
    }

    const float * q_base  = q    + iq3 * sq3 + iq1 * sq1;
    const float * k_base  = k    + iq3 * sq3 + iq1 * sq1;
    const float * v_base  = v    + sequence * sv3 + h_idx * sv1 + col;
    const float * gb_base = g    + sequence * sb3 + h_idx * sb1;
    const float * bt_base = beta + sequence * sb3 + h_idx * sb1;

    [[maybe_unused]] const float dt_h = prologue ? rep.dt[h_idx] : 0.0f;
    [[maybe_unused]] const float a_h  = prologue ? rep.a[h_idx]  : 0.0f;

    if constexpr (use_smem_prologue) {
        constexpr int T_CHUNK = gdn_vec4_chunk_smem::T_CHUNK;
        const int col_base   = blockIdx.z * blockDim.y * cols_per_warp;
        const int col_local  = threadIdx.y * cols_per_warp + col_in_warp;
        const int n_cols_cta = blockDim.y * cols_per_warp;
        const float * v_cta_base = v + sequence * sv3 + h_idx * sv1 + col_base;
        const int n_tok = (int) n_tokens;
        for (int t0 = 0; t0 < n_tok; t0 += T_CHUNK) {
            const int n_chunk = (n_tok - t0) < T_CHUNK ? (n_tok - t0) : T_CHUNK;

            // Cooperative chunk prologue: each warp processes tokens strided by blockDim.y.
            for (int dt = threadIdx.y; dt < n_chunk; dt += blockDim.y) {
                const int t = t0 + dt;
                const float4 * k_t4 = (const float4 *) (k_base + t * sq2);
                const float4 * q_t4 = (const float4 *) (q_base + t * sq2);
                const float4 k4 = k_t4[lane];
                const float4 q4 = q_t4[lane];
                const float  v_ld  = (lane < n_cols_cta) ? v_cta_base[t * sv2 + lane] : 0.0f;
                const float  bt_ld = (lane == 0) ? bt_base[t * sb2] : 0.0f;
                const float  gb_ld = (lane == 0) ? gb_base[t * sb2] : 0.0f;

                smem.k[dt][lane] = k4;
                smem.q[dt][lane] = q4;
                if (lane < n_cols_cta) {
                    smem.v[dt][lane] = v_ld;
                }
                __syncwarp();

                // Bit-exact 8-lane k_sq (lanes 0..7) and q_sq (lanes 8..15) computed simultaneously
                // in a single uniform branchless loop (half the prologue latency, zero greedy drift).
                if (lane < 16) {
                    const float4 * vec_smem = (lane < 8) ? smem.k[dt] : smem.q[dt];
                    const int l = lane & 7;
                    float sq = 0.0f;
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        const float4 vv = vec_smem[r * 8 + l];
                        sq = fmaf(vv.x, vv.x, sq);
                        sq = fmaf(vv.y, vv.y, sq);
                        sq = fmaf(vv.z, vv.z, sq);
                        sq = fmaf(vv.w, vv.w, sq);
                    }
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        sq += __shfl_xor_sync(0x0000FFFFu, sq, off, 8);
                    }
                    if (l == 0) {
                        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;
                        if (lane == 0) {
                            const float beta_val = 1.0f / (1.0f + expf(-bt_ld));
                            const float alpha    = gb_ld + dt_h;
                            const float g_log    = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * a_h;
                            const float g_val    = expf(g_log);

                            smem.g_val[dt]   = g_val;
                            smem.g_log[dt]   = g_log;
                            smem.beta[dt]    = beta_val;
                            smem.k_scale[dt] = inv_rms;
                        } else {
                            smem.out_scale[dt] = inv_rms * scale;
                        }
                    }
                }
            }
            __syncthreads();

            for (int dt = 0; dt < n_chunk; dt++) {
                const int t = t0 + dt;
                float4 k_reg[vec_per_lane];
                float4 q_reg[vec_per_lane];
#pragma unroll
                for (int r = 0; r < vec_per_lane; r++) {
                    k_reg[r] = smem.k[dt][r * lanes_per_col + lane_in_col];
                }
                const float v_col     = smem.v[dt][col_local];
                const float g_val     = smem.g_val[dt];
                const float beta_val  = smem.beta[dt];
                const float k_scale   = smem.k_scale[dt];
                const float out_scale = smem.out_scale[dt];

                if constexpr (replay) {
                    if (rep.st[0] != nullptr) {
                        const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                        if (first && h_idx < neqk1_magic.z) {
                            float4 * dk4 = (float4 *) (rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v);
#pragma unroll
                            for (int r = 0; r < vec_per_lane; r++) {
                                dk4[r * lanes_per_col + lane_in_col] = make_float4(
                                    k_reg[r].x * k_scale, k_reg[r].y * k_scale, k_reg[r].z * k_scale, k_reg[r].w * k_scale);
                            }
                        }
                        if (lane_in_col == 0) {
                            rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_col;
                        }
                        if (first && lane_in_col == 0) {
                            rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = smem.g_log[dt];
                            rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }

                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < vec_per_lane; r++) {
                    kv_shard = fmaf(s_shard[r].x, k_reg[r].x, kv_shard);
                    kv_shard = fmaf(s_shard[r].y, k_reg[r].y, kv_shard);
                    kv_shard = fmaf(s_shard[r].z, k_reg[r].z, kv_shard);
                    kv_shard = fmaf(s_shard[r].w, k_reg[r].w, kv_shard);
                }

                // Overlap q LDS.128 with kv_col warp shuffle and state update.
#pragma unroll
                for (int r = 0; r < vec_per_lane; r++) {
                    q_reg[r] = smem.q[dt][r * lanes_per_col + lane_in_col];
                }

                const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard) * k_scale;
                const float delta_col = (v_col - g_val * kv_col) * beta_val;
                const float delta_k   = delta_col * k_scale;

                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < vec_per_lane; r++) {
                    s_shard[r].x = fmaf(k_reg[r].x, delta_k, g_val * s_shard[r].x);
                    s_shard[r].y = fmaf(k_reg[r].y, delta_k, g_val * s_shard[r].y);
                    s_shard[r].z = fmaf(k_reg[r].z, delta_k, g_val * s_shard[r].z);
                    s_shard[r].w = fmaf(k_reg[r].w, delta_k, g_val * s_shard[r].w);
                    attn_partial = fmaf(s_shard[r].x, q_reg[r].x, attn_partial);
                    attn_partial = fmaf(s_shard[r].y, q_reg[r].y, attn_partial);
                    attn_partial = fmaf(s_shard[r].z, q_reg[r].z, attn_partial);
                    attn_partial = fmaf(s_shard[r].w, q_reg[r].w, attn_partial);
                }

                const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
                if (lane_in_col == 0) {
                    attn_data[col] = attn_col * out_scale;
                }
                attn_data += S_v * H;
            }
            if (t0 + T_CHUNK < n_tok) {
                __syncthreads();
            }
        }
    } else {
    const int n_tok_loop = single_token ? 1 : (int) n_tokens;
    for (int t = 0; t < n_tok_loop; t++) {
        const float4 * k_t4  = (const float4 *) (single_token ? k_base : (k_base + t * sq2));
        const float4 * q_t4  = (const float4 *) (single_token ? q_base : (q_base + t * sq2));
        const float    v_col = single_token ? *v_base  : v_base[t * sv2];
        float beta_val       = single_token ? *bt_base : bt_base[t * sb2];
        float g_log          = single_token ? *gb_base : gb_base[t * sb2];

        float4 k_reg[vec_per_lane];
        float kv_shard   = 0.0f;
        float k_sq_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < vec_per_lane; r++) {
            const float4 k4 = k_t4[r * lanes_per_col + lane_in_col];
            k_reg[r] = k4;
            kv_shard = fmaf(s_shard[r].x, k4.x, kv_shard);
            kv_shard = fmaf(s_shard[r].y, k4.y, kv_shard);
            kv_shard = fmaf(s_shard[r].z, k4.z, kv_shard);
            kv_shard = fmaf(s_shard[r].w, k4.w, kv_shard);
            if constexpr (prologue) {
                k_sq_shard = fmaf(k4.x, k4.x, k_sq_shard);
                k_sq_shard = fmaf(k4.y, k4.y, k_sq_shard);
                k_sq_shard = fmaf(k4.z, k4.z, k_sq_shard);
                k_sq_shard = fmaf(k4.w, k4.w, k_sq_shard);
            }
        }

        float kv_col  = warp_reduce_sum<lanes_per_col>(kv_shard);
        float k_scale = 1.0f;
        if constexpr (prologue) {
            const float k_sq = warp_reduce_sum<lanes_per_col>(k_sq_shard);
            k_scale = rsqrtf(k_sq * (1.0f / 128.0f) + rep.eps) * rep.qk_scale;
            kv_col *= k_scale;

            beta_val = 1.0f / (1.0f + expf(-beta_val));
            const float alpha = g_log + dt_h;
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * a_h;
        }

        if constexpr (replay) {
            if (rep.st[0] != nullptr) {
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float4 * dk4 = (float4 *) (rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v);
#pragma unroll
                    for (int r = 0; r < vec_per_lane; r++) {
                        if constexpr (prologue) {
                            dk4[r * lanes_per_col + lane_in_col] = make_float4(
                                k_reg[r].x * k_scale, k_reg[r].y * k_scale, k_reg[r].z * k_scale, k_reg[r].w * k_scale);
                        } else {
                            dk4[r * lanes_per_col + lane_in_col] = k_reg[r];
                        }
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_col;
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        const float g_val     = expf(g_log);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;
        const float delta_k   = prologue ? (delta_col * k_scale) : delta_col;

        float attn_partial = 0.0f;
        float q_sq_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < vec_per_lane; r++) {
            const float4 q4 = q_t4[r * lanes_per_col + lane_in_col];
            s_shard[r].x = fmaf(k_reg[r].x, delta_k, g_val * s_shard[r].x);
            s_shard[r].y = fmaf(k_reg[r].y, delta_k, g_val * s_shard[r].y);
            s_shard[r].z = fmaf(k_reg[r].z, delta_k, g_val * s_shard[r].z);
            s_shard[r].w = fmaf(k_reg[r].w, delta_k, g_val * s_shard[r].w);
            attn_partial = fmaf(s_shard[r].x, q4.x, attn_partial);
            attn_partial = fmaf(s_shard[r].y, q4.y, attn_partial);
            attn_partial = fmaf(s_shard[r].z, q4.z, attn_partial);
            attn_partial = fmaf(s_shard[r].w, q4.w, attn_partial);
            if constexpr (prologue) {
                q_sq_partial = fmaf(q4.x, q4.x, q_sq_partial);
                q_sq_partial = fmaf(q4.y, q4.y, q_sq_partial);
                q_sq_partial = fmaf(q4.z, q4.z, q_sq_partial);
                q_sq_partial = fmaf(q4.w, q4.w, q_sq_partial);
            }
        }

        const float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);
        float out_scale = scale;
        if constexpr (prologue) {
            const float q_sq = warp_reduce_sum<lanes_per_col, true>(q_sq_partial);
            out_scale = rsqrtf(q_sq * (1.0f / 128.0f) + rep.eps) * rep.qk_scale * scale;
        }
        if (lane_in_col == 0) {
            attn_data[col] = attn_col * out_scale;
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                state_t * snap_col = state + state_out_offset + target_slot * state_slot_stride + col * S_v;
#pragma unroll
                for (int r = 0; r < vec_per_lane; r++) {
                    gdn_store_state4(snap_col, r * lanes_per_col + lane_in_col, s_shard[r]);
                }
            }
        }
    }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < vec_per_lane; r++) {
            gdn_store_state4(state_col, r * lanes_per_col + lane_in_col, s_shard[r]);
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, curr_state, dst, state, H, n_tokens, n_seqs,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
    NO_DEVICE_CODE;
#endif
}

template <typename state_t, bool keep_rs_t, bool replay>
static bool try_launch_gated_delta_net_vec4(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const state_t * s_d,
        float * dst_d, state_t * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep,
        int warp_size, int nsm, cudaStream_t stream, bool prologue) {
    constexpr uintptr_t state_align_mask = sizeof(state_t) * 4 - 1;
    const bool vec4_ok = (S_v == 128) && (warp_size == 32) &&
        (((uintptr_t) q_d     & 15) == 0) && (((uintptr_t) k_d     & 15) == 0) &&
        (((uintptr_t) s_d     & state_align_mask) == 0) && (((uintptr_t) state_d & state_align_mask) == 0) &&
        ((sq1 & 3) == 0) && ((sq2 & 3) == 0) && ((sq3 & 3) == 0) && ((state_slot_stride & 3) == 0) &&
        (!replay || ((((uintptr_t) rep.pk & 15) == 0) && ((rep.sk1 & 3) == 0) && ((rep.sk2 & 3) == 0) && ((rep.sk3 & 3) == 0) &&
            (!rep.st[0] || ((((uintptr_t) rep.st[0] & 15) == 0) && ((rep.st2[0] & 3) == 0) && ((rep.st3[0] & 3) == 0)))));
    if (!vec4_ok) {
        return false;
    }
    if constexpr (!replay && !keep_rs_t) {
        if (n_tokens == 1) {
            constexpr int cpw = 2;
            int num_warps = 4;
            while (num_warps > 1 && H * n_seqs * (S_v / (cpw * num_warps)) < nsm) { num_warps /= 2; }
            const dim3 grid_dims(H, n_seqs, S_v / (cpw * num_warps));
            const dim3 block_dims(32, num_warps, 1);
            const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
            if (prologue) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda_vec4<state_t, false, false, 2, true, true>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_cuda_vec4<state_t, false, false, 2, false, true>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            }
            return true;
        }
    }
    constexpr int cpw = 4;
    if constexpr (!keep_rs_t) {
        if (prologue) {
            int num_warps = 8;
            while (num_warps > 1 && H * n_seqs * (S_v / (cpw * num_warps)) < nsm) { num_warps /= 2; }
            const dim3 grid_dims(H, n_seqs, S_v / (cpw * num_warps));
            const dim3 block_dims(32, num_warps, 1);
            const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
            ggml_cuda_kernel_launch(gated_delta_net_cuda_vec4<state_t, false, replay, 4, true, false, 8>, lp,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return true;
        }
    }
    int num_warps = 4;
    while (num_warps > 1 && H * n_seqs * (S_v / (cpw * num_warps)) < nsm) { num_warps /= 2; }
    const dim3 grid_dims(H, n_seqs, S_v / (cpw * num_warps));
    const dim3 block_dims(32, num_warps, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
    GGML_ASSERT(!prologue);
    ggml_cuda_kernel_launch(gated_delta_net_cuda_vec4<state_t, keep_rs_t, replay, 4, false, false, 4>, lp,
        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
    return true;
}

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const void * s_d,
        float * dst_d, void * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    if constexpr (!KDA && std::is_same_v<T, float>) {
        if (rep.state_in_type == rep.state_out_type) {
            if (rep.state_in_type == GGML_TYPE_F32 &&
                try_launch_gated_delta_net_vec4<float, keep_rs_t, replay>(
                    q_d, k_d, v_d, g_d, b_d, (const float *) s_d, dst_d, (float *) state_d,
                    S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, warp_size, nsm, stream, prologue)) {
                return;
            }
            if constexpr (!keep_rs_t) {
                if (rep.state_in_type == GGML_TYPE_BF16 &&
                    try_launch_gated_delta_net_vec4<nv_bfloat16, false, replay>(
                        q_d, k_d, v_d, g_d, b_d, (const nv_bfloat16 *) s_d, dst_d, (nv_bfloat16 *) state_d,
                        S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, warp_size, nsm, stream, prologue)) {
                    return;
                }
                if (rep.state_in_type == GGML_TYPE_F16 &&
                    try_launch_gated_delta_net_vec4<half, false, replay>(
                        q_d, k_d, v_d, g_d, b_d, (const half *) s_d, dst_d, (half *) state_d,
                        S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                        neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep, warp_size, nsm, stream, prologue)) {
                    return;
                }
            }
        }
    }

    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const void *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
        state->type,
        GGML_TYPE_F32,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args<float> args = ggml_cuda_gdn_mma_args_from_tensor<float>(dst);
    args.state_out      = cache.data;
    args.state_out_type = cache.state_type;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const T *     q_d = (const T *) src_q->data;
    const T *     k_d = (const T *) src_k->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;
    if constexpr (std::is_same_v<T, float>) {
        // with a prologue the kernel reads what the q, k, g and beta nodes read
        if (pro) {
            q_d = pro->q;
            k_d = pro->k;
            g_d = pro->alpha;
            b_d = pro->beta;
        }
    } else {
        GGML_ASSERT(pro == nullptr);
    }

    const void *  s_d   = src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(T);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(T);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    void *    state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t   state_slot_stride = S_v * S_v * H * n_seqs;
    ggml_type state_out_type    = GGML_TYPE_F32;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
        state_out_type    = cache->state_type;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    rep.state_in_type   = src_state->type;
    rep.state_out_type  = state_out_type;
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out      = state_d;
        args.state_out_type = state_out_type;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state          = state_d;
        args.state_in_type  = state_out_type;
        args.state_out      = state_d;
        args.state_out_type = state_out_type;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
