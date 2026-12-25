#include "fattn-few.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "fattn-few-kernels.hpp"
#include "ggml-impl.h"

using namespace ggml_sycl_fattn_few;

static constexpr int MAX_TOKENS  = 8;
static constexpr int MAX_ENTRIES = 4096;

template <typename F> static bool with_row_type(ggml_type type, int64_t dim, const F & f) {
    if (type == GGML_TYPE_Q8_0) {
        switch (dim) {
            case 128: f(q8_0_row<128>{}); return true;
            case 256: f(q8_0_row<256>{}); return true;
        }
    } else if (type == GGML_TYPE_F16) {
        switch (dim) {
            case  64: f(f16_row< 64>{}); return true;
            case 128: f(f16_row<128>{}); return true;
            case 256: f(f16_row<256>{}); return true;
        }
    }
    return false;
}

// f(HEADS) for the heads of Q that share a head of K and V
template <typename F> static bool with_heads(int64_t n_shared, const F & f) {
    if (n_shared % 8 == 0) {
        f(std::integral_constant<int, 8>{});
    } else if (n_shared % 4 == 0) {
        f(std::integral_constant<int, 4>{});
    }
    return n_shared % 4 == 0;
}

static bool is_cache_supported(const ggml_tensor * t, int64_t dim, int64_t n_heads) {
    const size_t align = t->type == GGML_TYPE_F16 ? 8 : 4;
    return t->ne[0] == dim && t->ne[2] == n_heads && t->ne[3] == 1 && t->nb[0] == ggml_type_size(t->type) && t->nb[1] % align == 0 && t->nb[2] % align == 0 && (uintptr_t) t->data % align == 0 && ggml_nbytes(t) <= UINT32_MAX;
}

bool ggml_sycl_flash_attn_ext_few_supported(int device, const ggml_tensor * dst) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];
    if (!g_ggml_sycl_fa_few || !g_ggml_sycl_enable_esimd || !ggml_sycl_xmx_enabled(device)) {
        return false;
    }
    const float max_bias = ggml_get_op_params_f32(dst, 1), logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (mask == nullptr || dst->src[4] != nullptr || ggml_flash_attn_ext_has_bias(dst) || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != v->type || mask->type != GGML_TYPE_F16 || !is_cache_supported(k, q->ne[0], k->ne[2]) || !is_cache_supported(v, q->ne[0], k->ne[2])) {
        return false;
    }
    const int64_t n_entries = kv_rows ? kv_rows->ne[0] : k->ne[1];
    if (q->ne[1] * q->ne[3] > MAX_TOKENS || (q->ne[3] != 1 && kv_rows == nullptr) || q->ne[2] % k->ne[2] != 0 || n_entries % TILE != 0 || n_entries > MAX_ENTRIES) {
        return false;
    }
    if (mask->ne[0] != n_entries || mask->ne[1] != q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != q->ne[3]) {
        return false;
    }
    size_t     local_mem = SIZE_MAX;
    const bool has_heads = with_heads(q->ne[2] / k->ne[2], [&](auto heads) {
        with_row_type(k->type, k->ne[0], [&](auto row) { local_mem = local_memory<decltype(row), heads>::SIZE * sizeof(float); });
    });
    return has_heads && local_mem <= ggml_sycl_info().devices[device].smpbo;
}

void ggml_sycl_flash_attn_ext_few(ggml_backend_sycl_context & ctx, const ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    attention a      = {};
    a.n_tokens       = q->ne[1] * q->ne[3];
    a.n_heads        = q->ne[2];
    a.n_kv_heads     = k->ne[2];
    a.n_entries      = mask->ne[0];
    a.q              = static_cast<const float *>(q->data);
    a.q_head         = q->nb[2] / sizeof(float);
    a.q_token        = q->nb[1] / sizeof(float);
    a.q_list         = q->nb[3] / sizeof(float);
    a.scale          = ggml_get_op_params_f32(dst, 0);
    a.k              = static_cast<const uint8_t *>(k->data);
    a.k_head         = k->nb[2];
    a.k_cell         = k->nb[1];
    a.v              = static_cast<const uint8_t *>(v->data);
    a.v_head         = v->nb[2];
    a.v_cell         = v->nb[1];
    a.cells          = kv_rows ? static_cast<const int32_t *>(kv_rows->data) : nullptr;
    a.tokens_of_list = q->ne[1];
    a.mask           = static_cast<const sycl::half *>(mask->data);
    a.out            = static_cast<float *>(dst->data);
    with_heads(a.n_heads / a.n_kv_heads, [&](auto heads) {
        with_row_type(k->type, k->ne[0], [&](auto row) {
            using row_t = decltype(row);
            // the parts fill all cores, and hold all entries
            const int n_cores = ggml_sycl_info().devices[ctx.device].nsm, n_groups = a.n_tokens * a.n_heads / heads;
            a.n_parts         = std::clamp(n_cores / n_groups, (a.n_entries + ENTRIES_OF_PART - 1) / ENTRIES_OF_PART, MAX_PARTS);
            ggml_sycl_pool_alloc<float> parts(ctx.pool());
            if (a.n_parts > 1) {
                a.parts = parts.alloc((size_t) a.n_tokens * a.n_heads * 4 * a.n_parts * part_size(row_t::DIM));
            }
            launch_attention<row_t, heads>(*ctx.stream(), a);
            if (a.n_parts > 1) {
                launch_join<row_t::DIM>(*ctx.stream(), a);
            }
        });
    });
}

#else

bool ggml_sycl_flash_attn_ext_few_supported(int, const ggml_tensor *) {
    return false;
}

void ggml_sycl_flash_attn_ext_few(ggml_backend_sycl_context &, const ggml_tensor *) {
    GGML_ABORT("no kernel for the attention of a few tokens");
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
