#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int PER_WARP, int V, int N, int warps, typename Acc>
static __device__ __forceinline__ void gdn_mma_load_state_tiles(
        Acc (&state)[PER_WARP], const void * ptr, ggml_type t, int64_t soff, int v0, int warp) {
    if (t == GGML_TYPE_BF16) {
        const nv_bfloat16 * p = reinterpret_cast<const nv_bfloat16 *>(ptr) + soff;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < Acc::ne; ++i) {
                state[j].x[i] = ggml_cuda_cast<float>(p[(v0 + c + Acc::get_j(i)) * D + r + Acc::get_i(i)]);
            }
        }
    } else if (t == GGML_TYPE_F16) {
        const half * p = reinterpret_cast<const half *>(ptr) + soff;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < Acc::ne; ++i) {
                state[j].x[i] = __half2float(p[(v0 + c + Acc::get_j(i)) * D + r + Acc::get_i(i)]);
            }
        }
    } else {
        const float * p = reinterpret_cast<const float *>(ptr) + soff;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < Acc::ne; ++i) {
                state[j].x[i] = p[(v0 + c + Acc::get_j(i)) * D + r + Acc::get_i(i)];
            }
        }
    }
}

template <int PER_WARP, int V, int N, int warps, typename Acc>
static __device__ __forceinline__ void gdn_mma_store_state_tiles(
        const Acc (&state)[PER_WARP], void * ptr, ggml_type t, int64_t soff, int v0, int warp) {
    if (t == GGML_TYPE_BF16) {
        nv_bfloat16 * p = reinterpret_cast<nv_bfloat16 *>(ptr) + soff;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < Acc::ne; ++i) {
                p[(v0 + c + Acc::get_j(i)) * D + r + Acc::get_i(i)] = ggml_cuda_cast<nv_bfloat16>(state[j].x[i]);
            }
        }
    } else if (t == GGML_TYPE_F16) {
        half * p = reinterpret_cast<half *>(ptr) + soff;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < Acc::ne; ++i) {
                p[(v0 + c + Acc::get_j(i)) * D + r + Acc::get_i(i)] = __float2half_rn(state[j].x[i]);
            }
        }
    } else {
        float * p = reinterpret_cast<float *>(ptr) + soff;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < Acc::ne; ++i) {
                p[(v0 + c + Acc::get_j(i)) * D + r + Acc::get_i(i)] = state[j].x[i];
            }
        }
    }
}

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C], decay[C], end_decay[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

// Compact shared layout for C=16, V=64 that overlays post-Q matrices (delta, p, inverse, lower)
// onto q's 8 KB slot once Q*S and Q*K^T finish, reducing smem from 56,576 B to 49,408 B so
// 2 CTAs/SM fit in Ada Lovelace's 100 KB shared memory (2 * (49,408 + 1,024) = 100,864 <= 102,400).
struct alignas(128) shared_c16_v64 {
    matrix<16, D> k;
    union {
        matrix<16, D> q;
        struct {
            matrix<16, 64> delta;
            matrix<16, 16> p;
            matrix<16, 16> inverse;
            float          lower[16 * 16];
        } post;
    } u;
    union {
        matrix<D, 64>  state;
        matrix<16, 64> solved;
    } scratch;
    float prefix[16], beta[16], decay[16], end_decay[16];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }
};
static_assert(sizeof(shared_c16_v64) == 49408, "shared_c16_v64 must fit 2 CTAs/SM on Ada");

// Compact shared layout for C=16, V=32 that overlays post-Q matrices (delta, p, inverse, lower)
// onto q's 8 KB slot once Q*S and Q*K^T finish, reducing smem from 38,144 B to 33,024 B so
// 3 CTAs/SM fit in Ada Lovelace's 100 KB shared memory (3 * (33,024 + 1,024) = 102,144 <= 102,400).
// On 46-SM Ada (138 CTAs/wave), H=32 (128 CTAs) finishes in 1 wave with 25% less state work per SM.
struct alignas(128) shared_c16_v32 {
    matrix<16, D> k;
    union {
        matrix<16, D> q;
        struct {
            matrix<16, 32> delta;
            matrix<16, 16> p;
            matrix<16, 16> inverse;
            float          lower[16 * 16];
        } post;
    } u;
    union {
        matrix<D, 32>  state;
        matrix<16, 32> solved;
    } scratch;
    float prefix[16], beta[16], decay[16], end_decay[16];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * 16 + c; }
};
static_assert(sizeof(shared_c16_v32) == 33024, "shared_c16_v32 must fit 3 CTAs/SM on Ada");

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
// Stagger al/bl lifetimes to cut peak fragment register pressure (eliminates spills at 128 regs).
template <int K, bool TA = false, bool TB = false, int UNROLL = 0, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
    if constexpr (UNROLL == 1) {
#pragma unroll 1
        for (int k = 0; k < K; k += 16) {
            const auto bh = load<b_tile, TB>(b, col, k, false);
            {
                const auto al = load<a_tile, TA>(a, row, k, true);
                mma(c, al, bh);
            }
            const auto ah = load<a_tile, TA>(a, row, k, false);
            mma(c, ah, bh);
            {
                const auto bl = load<b_tile, TB>(b, col, k, true);
                mma(c, ah, bl);
            }
        }
    } else if constexpr (UNROLL == 2) {
#pragma unroll 2
        for (int k = 0; k < K; k += 16) {
            const auto bh = load<b_tile, TB>(b, col, k, false);
            {
                const auto al = load<a_tile, TA>(a, row, k, true);
                mma(c, al, bh);
            }
            const auto ah = load<a_tile, TA>(a, row, k, false);
            mma(c, ah, bh);
            {
                const auto bl = load<b_tile, TB>(b, col, k, true);
                mma(c, ah, bl);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < K; k += 16) {
            const auto bh = load<b_tile, TB>(b, col, k, false);
            {
                const auto al = load<a_tile, TA>(a, row, k, true);
                mma(c, al, bh);
            }
            const auto ah = load<a_tile, TA>(a, row, k, false);
            mma(c, ah, bh);
            {
                const auto bl = load<b_tile, TB>(b, col, k, true);
                mma(c, ah, bl);
            }
        }
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
template <typename T, int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
    gdn_mma_load_state_tiles<PER_WARP, V, N, warps>(state, a.state, a.state_in_type, soff, v0, warp);
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                    return;
                }
            }
            q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                            ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
            k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                            ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                    s.decay[t]  = expf(g);
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
            const float g_end = s.prefix[valid - 1];
            for (int base = 0; base < C; base += warp_size) {
                const int t = base + lane;
                if (t < C) {
                    s.end_decay[t] = expf(g_end - s.prefix[t]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        constexpr int  OUT_TILES        = (C / 16) * (V / N);
        constexpr int  PROJ_WARPS       = SPLIT_PROJECTION ? 4 : warps;
        constexpr int  OUT_PER_WARP     = (OUT_TILES + PROJ_WARPS - 1) / PROJ_WARPS;
        acc            base_output[OUT_PER_WARP];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            if constexpr (OUT_PER_WARP == 1) {
#pragma unroll
                for (int ti = (V == 32 ? warp - 4 : warp); ti < OUT_TILES; ti += (V == 32 ? 4 : warps)) {
                    const int r = (ti / (V / N)) * 16;
                    const int c = (ti % (V / N)) * N;
                    {
                        acc qs;
                        product<D, false, true>(qs, s.q, s.scratch.state, r, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; ++i) {
                            const int t = r + acc::get_i(i);
                            base_output[0].x[i] = s.decay[t] * qs.x[i];
                        }
                    }
                    {
                        acc ks;
                        product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; ++i) {
                            const int t = r + acc::get_i(i);
                            const int v = c + acc::get_j(i);
                            const float vv = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                            s.delta.store(t, v, s.beta[t] * (vv - s.decay[t] * ks.x[i]));
                        }
                    }
                }
            } else {
                const int proj_warp = SPLIT_PROJECTION ? warp - 4 : warp;
#pragma unroll
                for (int p = 0; p < OUT_PER_WARP; ++p) {
                    const int ti = proj_warp + p * PROJ_WARPS;
                    if (ti >= OUT_TILES) {
                        break;
                    }
                    const int r = (ti / (V / N)) * 16;
                    const int c = (ti % (V / N)) * N;
                    {
                        acc qs;
                        product<D, false, true>(qs, s.q, s.scratch.state, r, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; ++i) {
                            const int t = r + acc::get_i(i);
                            base_output[p].x[i] = s.decay[t] * qs.x[i];
                        }
                    }
                    {
                        acc ks;
                        product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; ++i) {
                            const int t = r + acc::get_i(i);
                            const int v = c + acc::get_j(i);
                            const float vv = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                            s.delta.store(t, v, s.beta[t] * (vv - s.decay[t] * ks.x[i]));
                        }
                    }
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        if constexpr (OUT_PER_WARP == 1) {
#pragma unroll
            for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < OUT_TILES && (!SPLIT_PROJECTION || warp >= 4);
                 ti += warps) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc       x;
                product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    if (t < valid) {
                        out[(t0 + t) * a.H * D + v] = base_output[0].x[i] + x.x[i];
                    }
                }
            }
        } else {
            const int proj_warp = SPLIT_PROJECTION ? warp - 4 : warp;
#pragma unroll
            for (int p = 0; p < OUT_PER_WARP; ++p) {
                const int ti = proj_warp + p * PROJ_WARPS;
                if (ti >= OUT_TILES) {
                    break;
                }
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc       x;
                product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    if (t < valid) {
                        out[(t0 + t) * a.H * D + v] = base_output[p].x[i] + x.x[i];
                    }
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * s.end_decay[t]);
        }
        __syncthreads();
        const float decay = s.decay[valid - 1];
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
    gdn_mma_store_state_tiles<PER_WARP, V, N, warps>(state, a.state_out, a.state_out_type, soff, v0, warp);
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __global__ __launch_bounds__(256, 2) void gdn_single_c16_v64_b2(ggml_cuda_gdn_mma_args<float> a) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int C         = 16;
    constexpr int V         = 64;
    constexpr int warp_size = 32;
    constexpr int warps     = 8;
    constexpr int N         = 8;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_c16_v64 *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int slice = blockIdx.x % (D / V);
    const int h     = (blockIdx.x / (D / V)) % a.H;
    const int seq   = blockIdx.x / ((D / V) * a.H);
    const int v0    = slice * V;
    constexpr int PER_WARP = ((D / 16) * (V / N)) / warps; // 8
    acc state[PER_WARP];
    {
        const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
        gdn_mma_load_state_tiles<PER_WARP, V, N, warps>(state, a.state, a.state_in_type, soff, v0, warp);
    }
    const float * q_base    = a.q    + (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1 + 4 * lane;
    const float * k_base    = a.k    + (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1 + 4 * lane;
    const float * v_base    = a.v    + seq * a.sv3 + h * a.sv1 + v0;
    const float * g_base    = a.g    + seq * a.sb3 + h * a.sb1;
    const float * beta_base = a.beta + seq * a.sb3 + h * a.sb1;
    float *       out       = a.dst  + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = t * a.sq2;
            if ((((uintptr_t) (q_base + off) | (uintptr_t) (k_base + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(q_base + off);
                k = *reinterpret_cast<const float4 *>(k_base + off);
            } else {
                q = make_float4(q_base[off], q_base[off + 1], q_base[off + 2], q_base[off + 3]);
                k = make_float4(k_base[off], k_base[off + 1], k_base[off + 2], k_base[off + 3]);
            }
        }
    };
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / warps; ++j) {
            const int t = warp + warps * j;
            const int d = 4 * lane;
            float4 q, k;
            read_qk(t0 + t, q, k);
            s.u.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.u.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            float       g    = lane < valid ? g_base[(t0 + lane) * a.sb2] : 0.f;
            const float beta = lane < valid ? beta_base[(t0 + lane) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < C; offset *= 2) {
                const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                if (lane >= offset) {
                    g += previous;
                }
            }
            if (lane < C) {
                s.prefix[lane] = g;
                s.beta[lane]   = beta;
                s.decay[lane]  = expf(g);
            }
            const float g_end = ggml_cuda_shfl(g, valid - 1, warp_size);
            if (lane < C) {
                s.end_decay[lane] = expf(g_end - g);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();

        // Stage 1 (s.u.q live): Q*S -> base_output (all 8 warps), K*K^T (warps 0..1) and Q*K^T (warps 2..3) in regs
        acc base_output;
        {
            acc qs;
            product<D, false, true, 2>(qs, s.u.q, s.scratch.state, 0, warp * N);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i);
                base_output.x[i] = s.decay[t] * qs.x[i];
            }
        }
        acc gram_acc;
        if (warp < 4) {
            const bool gram = warp < 2;
            const int  c    = (warp & 1) * N;
            if (gram) {
                product<D, false, false, 2>(gram_acc, s.k, s.k, 0, c);
            } else {
                product<D, false, false, 2>(gram_acc, s.u.q, s.k, 0, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = acc::get_i(i), cc = c + acc::get_j(i);
                const float v  = rr < valid && cc <= rr ? gram_acc.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                gram_acc.x[i]  = gram ? v * s.beta[rr] : v;
            }
        }
        __syncthreads();

        // Stage 2 (s.u.q dead -> s.u.post live): store lower/p, compute K*S -> delta
        if (warp < 4) {
            const int c = (warp & 1) * N;
            if (warp < 2) {
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int rr = acc::get_i(i), cc = c + acc::get_j(i);
                    if (cc < rr) {
                        s.u.post.lower[s.lower_index(rr, cc)] = gram_acc.x[i];
                    }
                }
            } else {
                store(s.u.post.p, gram_acc, 0, c);
            }
        }
        {
            const int c = warp * N;
            acc ks;
            product<D, false, true, 2>(ks, s.k, s.scratch.state, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t  = acc::get_i(i);
                const int   v  = c + acc::get_j(i);
                const float vv = t < valid ? v_base[(t0 + t) * a.sv2 + v] : 0.f;
                ks.x[i]        = s.beta[t] * (vv - s.decay[t] * ks.x[i]);
            }
            store(s.u.post.delta, ks, 0, c);
        }
        __syncthreads();

        // Stage 3: forward substitution lower -> inverse (paired rows balance pivot work: 13-14 vs 20 iters)
        {
            const int rows[2] = {warp, C - 1 - warp};
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int row = rows[ri];
                float x = lane == row ? 1.f : (lane < row ? -s.u.post.lower[s.lower_index(row, lane)] : 0.f);
                for (int pivot = row - 1; pivot > 0; --pivot) {
                    const float xp = ggml_cuda_shfl(x, pivot, warp_size);
                    if (lane < pivot) {
                        x -= xp * s.u.post.lower[s.lower_index(pivot, lane)];
                    }
                }
                if (lane < C) {
                    s.u.post.inverse.store(row, lane, x);
                }
            }
        }
        __syncthreads();

        // Stage 4: solved = inverse * delta (overlays scratch.state)
        {
            const int c = warp * N;
            acc x;
            product<C, false, true>(x, s.u.post.inverse, s.u.post.delta, 0, c);
            store(s.scratch.solved, x, 0, c);
        }
        __syncthreads();

        // Stage 5: out = base_output + P * solved, then state update
        {
            const int c = warp * N;
            acc x;
            product<C, false, true>(x, s.u.post.p, s.scratch.solved, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output.x[i] + x.x[i];
                }
            }
        }
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.u.post.delta.store(t, v, x * s.end_decay[t]);
        }
        __syncthreads();
        const float decay = s.decay[valid - 1];
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.u.post.delta, r, c);
        }
        if (t0 + C < a.n_tokens) {
            __syncthreads();
        }
    }
    {
        const int e_slice  = blockIdx.x % (D / V);
        const int e_h      = (blockIdx.x / (D / V)) % a.H;
        const int e_seq    = blockIdx.x / ((D / V) * a.H);
        const int e_v0     = e_slice * V;
        const int64_t soff = ((int64_t) e_seq * a.H + e_h) * D * D;
        gdn_mma_store_state_tiles<PER_WARP, V, N, warps>(state, a.state_out, a.state_out_type, soff, e_v0, warp);
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif
}

static bool init_c16_v64_b2(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        const auto & info = ggml_cuda_info().devices[device];
        int smem_per_sm = 0, reserved_smem = 0;
        if (cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&reserved_smem, cudaDevAttrReservedSharedMemoryPerBlock, device) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        // Only enable when 2 CTAs/SM genuinely fit in SM shared memory (e.g. Ada 100 KB / Ampere+ >= 100 KB).
        if (sizeof(shared_c16_v64) > info.smpbo ||
            2 * (sizeof(shared_c16_v64) + (size_t) reserved_smem) > (size_t) smem_per_sm) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single_c16_v64_b2,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared_c16_v64));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

static __global__ __launch_bounds__(256, 3) void gdn_single_c16_v32_b3(ggml_cuda_gdn_mma_args<float> a) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int C         = 16;
    constexpr int V         = 32;
    constexpr int warp_size = 32;
    constexpr int warps     = 8;
    constexpr int N         = 8;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_c16_v32 *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int slice = blockIdx.x % (D / V);
    const int h     = (blockIdx.x / (D / V)) % a.H;
    const int seq   = blockIdx.x / ((D / V) * a.H);
    const int v0    = slice * V;
    constexpr int PER_WARP = ((D / 16) * (V / N)) / warps; // 4
    acc state[PER_WARP];
    {
        const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
        gdn_mma_load_state_tiles<PER_WARP, V, N, warps>(state, a.state, a.state_in_type, soff, v0, warp);
    }
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1 + 4 * lane;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    const int64_t out_base = ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / warps; ++j) {
            const int t = warp + warps * j;
            const int d = 4 * lane;
            float4 q = make_float4(0, 0, 0, 0);
            float4 k = make_float4(0, 0, 0, 0);
            if (t0 + t < a.n_tokens) {
                const int64_t off = qoff + (t0 + t) * a.sq2;
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                } else {
                    q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                    k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
                }
            }
            s.u.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.u.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            float       g    = lane < valid ? a.g[goff + (t0 + lane) * a.sb2] : 0.f;
            const float beta = lane < valid ? a.beta[goff + (t0 + lane) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < C; offset *= 2) {
                const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                if (lane >= offset) {
                    g += previous;
                }
            }
            if (lane < C) {
                s.prefix[lane] = g;
                s.beta[lane]   = beta;
                s.decay[lane]  = expf(g);
            }
            const float g_end = ggml_cuda_shfl(g, valid - 1, warp_size);
            if (lane < C) {
                s.end_decay[lane] = expf(g_end - g);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();

        // Stage 1 (s.u.q live): all 8 warps compute 1 product<128> in lockstep, then sync
        // immediately so s.u.q is dead before expf() and K*S starts with zero Stage 1 skew.
        acc stage1_acc;
        if (warp < 4) {
            const bool gram = warp < 2;
            const int  c    = (warp & 1) * N;
            if (gram) {
                product<D, false, false>(stage1_acc, s.k, s.k, 0, c);
            } else {
                product<D, false, false>(stage1_acc, s.u.q, s.k, 0, c);
            }
        } else {
            const int c = (warp - 4) * N;
            product<D, false, true>(stage1_acc, s.u.q, s.scratch.state, 0, c);
        }
        __syncthreads();

        // Stage 2+3 overlapped: warps 0..3 apply expf/beta, commit lower/p, then solve inverse
        // while warps 4..7 scale base_output and compute K*S -> delta concurrently.
        if (warp < 4) {
            const bool gram = warp < 2;
            const int  c    = (warp & 1) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = acc::get_i(i), cc = c + acc::get_j(i);
                const float v  = rr < valid && cc <= rr ? stage1_acc.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                stage1_acc.x[i] = gram ? v * s.beta[rr] : v;
            }
            if (gram) {
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int rr = acc::get_i(i), cc = c + acc::get_j(i);
                    if (cc < rr) {
                        s.u.post.lower[s.lower_index(rr, cc)] = stage1_acc.x[i];
                    }
                }
            } else {
                store(s.u.post.p, stage1_acc, 0, c);
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");
            // Balanced 4-row assignment per warp (26-27 pivot steps each)
            const int rows[4] = {warp, 7 - warp, 8 + warp, 15 - warp};
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row = rows[ri];
                float x = lane == row ? 1.f : (lane < row ? -s.u.post.lower[s.lower_index(row, lane)] : 0.f);
                for (int pivot = row - 1; pivot > 0; --pivot) {
                    const float xp = ggml_cuda_shfl(x, pivot, warp_size);
                    if (lane < pivot) {
                        x -= xp * s.u.post.lower[s.lower_index(pivot, lane)];
                    }
                }
                if (lane < C) {
                    s.u.post.inverse.store(row, lane, x);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                stage1_acc.x[i] *= s.decay[acc::get_i(i)];
            }
            const int c = (warp - 4) * N;
            acc ks;
            product<D, false, true>(ks, s.k, s.scratch.state, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t  = acc::get_i(i);
                const int   v  = c + acc::get_j(i);
                const float vv = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                ks.x[i]        = s.beta[t] * (vv - s.decay[t] * ks.x[i]);
            }
            store(s.u.post.delta, ks, 0, c);
        }
        __syncthreads();

        // Stage 4: warps 0..3 compute solved = inverse * delta (reusing dead stage1_acc in regs);
        // warps 4..7 prescale their state tiles concurrently.
        if (warp < 4) {
            const int c = warp * N;
            stage1_acc = acc();
            product<C, false, true>(stage1_acc, s.u.post.inverse, s.u.post.delta, 0, c);
            store(s.scratch.solved, stage1_acc, 0, c);
        } else {
            const float decay = s.decay[valid - 1];
#pragma unroll
            for (int j = 0; j < PER_WARP; ++j) {
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    state[j].x[i] *= decay;
                }
            }
        }
        __syncthreads();

        // Stage 5+6 overlapped: warps 0..3 write delta = solved * end_decay, signal barrier 2
        // via bar.arrive without waiting, sync among warps 0..3, and fall directly into Stage 6
        // while warps 4..7 finish out = base_output + P * solved.
        if (warp < 4) {
            const int c = warp * N;
#pragma unroll
            for (int i = 0; i < acc::ne; i += 2) {
                const float2 val     = make_float2(stage1_acc.x[i], stage1_acc.x[i + 1]);
                const auto   hi2     = __float22bfloat162_rn(val);
                const float2 r_hi    = __bfloat1622float2(hi2);
                const auto   lo2     = __float22bfloat162_rn(make_float2(val.x - r_hi.x, val.y - r_hi.y));
                const float2 r_lo    = __bfloat1622float2(lo2);
                const float  ed      = s.end_decay[acc::get_i(i)];
                stage1_acc.x[i]     = (r_hi.x + r_lo.x) * ed;
                stage1_acc.x[i + 1] = (r_hi.y + r_lo.y) * ed;
            }
            store(s.u.post.delta, stage1_acc, 0, c);
            asm volatile("bar.arrive 2, 256;" ::: "memory");
            const float decay = s.decay[valid - 1];
#pragma unroll
            for (int j = 0; j < PER_WARP; ++j) {
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    state[j].x[i] *= decay;
                }
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");
        } else {
            const int c = (warp - 4) * N;
            acc x;
            product<C, false, true>(x, s.u.post.p, s.scratch.solved, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    a.dst[out_base + (t0 + t) * a.H * D + v] = stage1_acc.x[i] + x.x[i];
                }
            }
            asm volatile("bar.sync 2, 256;" ::: "memory");
        }

        // Stage 6: state += K^T * delta (state already scaled by decay)
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int cc = (ti % (V / N)) * N;
            product<C, true, true>(state[j], s.k, s.u.post.delta, r, cc);
        }
        if (t0 + C < a.n_tokens) {
            __syncthreads();
        }
    }
    {
        const int e_slice  = blockIdx.x % (D / V);
        const int e_h      = (blockIdx.x / (D / V)) % a.H;
        const int e_seq    = blockIdx.x / ((D / V) * a.H);
        const int e_v0     = e_slice * V;
        const int64_t soff = ((int64_t) e_seq * a.H + e_h) * D * D;
        gdn_mma_store_state_tiles<PER_WARP, V, N, warps>(state, a.state_out, a.state_out_type, soff, e_v0, warp);
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif
}

static bool init_c16_v32_b3(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        const auto & info = ggml_cuda_info().devices[device];
        int smem_per_sm = 0, reserved_smem = 0;
        if (cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&reserved_smem, cudaDevAttrReservedSharedMemoryPerBlock, device) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        if (sizeof(shared_c16_v32) > info.smpbo ||
            3 * (sizeof(shared_c16_v32) + (size_t) reserved_smem) > (size_t) smem_per_sm) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single_c16_v32_b3,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared_c16_v32));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}
#endif

template <typename T, int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice32_three_blocks,
    slice64,
    slice64_two_blocks,
    whole_head
};

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    // When V=32 fits in a single full wave at 3 CTAs/SM (e.g. H=32 -> 128 <= 138 CTAs on 46-SM Ada),
    // compact V=32 @ 3 CTAs/SM eliminates the V=64 2-CTA-vs-1-CTA tail imbalance and cuts state MMA per SM by 25%.
    if (std::is_same_v<T, float> && a.H * a.n_seqs * 4 <= info.nsm * 3 && init_c16_v32_b3(device)) {
        return gdn_path::slice32_three_blocks;
    }
    // When whole-head grid exceeds SM count/2, compact V=64 @ 2 CTAs/SM doubles active warp occupancy
    // and halves Gram duplication vs V=32, cutting tail-wave latency on mid-SM GPUs (e.g. H=48 on 46-SM Ada).
    if (std::is_same_v<T, float> && init_c16_v64_b2(device)) {
        return gdn_path::slice64_two_blocks;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<T, 16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
#if !defined(GGML_USE_MUSA)
    } else if (path == gdn_path::slice32_three_blocks) {
        if constexpr (std::is_same_v<T, float>) {
            gdn_single_c16_v32_b3<<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared_c16_v32), stream>>>(a);
        }
    } else if (path == gdn_path::slice64_two_blocks) {
        if constexpr (std::is_same_v<T, float>) {
            gdn_single_c16_v64_b2<<<a.H * a.n_seqs * 2, dim3(32, 8), sizeof(shared_c16_v64), stream>>>(a);
        }
#endif
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);
