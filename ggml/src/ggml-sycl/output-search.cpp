#include "output-search.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "fusion.hpp"
#include "ggml-backend-impl.h"
#include "output-search-kernels.hpp"

#include <algorithm>
#include <random>
#include <vector>

using namespace ggml_sycl_output_search;

// for more tokens the logits of all rows take less time
static constexpr int MAX_TOKENS = 2 * TOKENS;

// The best token must be right. The last places of a longer list can use a smaller distance, it saves many candidates.
static constexpr float sigmas_of(int k) { return k == 1 ? 5.0f : 4.0f; }

struct output_search {
    ggml_tensor * logits  = nullptr;
    ggml_tensor * ids     = nullptr;
    ggml_tensor * scores  = nullptr;  // not in a search for one token
    int           n_nodes = 0;

    int k() const { return scores ? ids->ne[0] : 1; }
};

static bool can_search(const ggml_backend_sycl_context & ctx, const ggml_tensor * logits) {
    if (!g_ggml_sycl_output_search || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd || !ggml_sycl_xmx_enabled(ctx.device) || logits->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = logits->src[0];
    const ggml_tensor * x = logits->src[1];
    return w->type == GGML_TYPE_Q6_K && w->op == GGML_OP_NONE && w->view_src == nullptr && w->ne[0] == INPUTS && ggml_nrows(w) == w->ne[1] && w->ne[1] % BLOCK == 0 &&
           w->ne[1] >= MIN_ROWS && w->ne[1] <= MAX_ROWS && w->buffer != nullptr && w->buffer->buft == ggml_backend_sycl_buffer_type(ctx.device) &&
           x->type == GGML_TYPE_F32 && ggml_nrows(x) == x->ne[1] && x->ne[1] <= MAX_TOKENS && x->nb[0] == sizeof(float) &&
           ggml_get_src_scale(logits, 0) == nullptr && ggml_get_src_scale(logits, 1) == nullptr;
}

static output_search match_search(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!can_search(ctx, cgraph->nodes[i])) {
        return {};
    }
    output_search       s;
    const ggml_tensor * rows = nullptr;  // the logits as rows of one value
    s.logits                 = cgraph->nodes[i];
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * node = cgraph->nodes[j];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return {};
        }
        s.n_nodes = j - i + 1;
        if (node->op == GGML_OP_ARGMAX && node->src[0] == s.logits && ggml_node_has_n_uses(cgraph, i, 1)) {
            s.ids = node;
            return s;
        }
        if (node->op == GGML_OP_TOP_K && node->src[0] == s.logits && node->ne[0] <= MAX_K && ggml_node_has_n_uses(cgraph, i, 2)) {
            s.ids = node;
        } else if (node->op == GGML_OP_RESHAPE && node->src[0] == s.logits && node->ne[0] == 1 && node->ne[1] == s.logits->ne[0] && node->ne[2] == s.logits->ne[1] &&
                   ggml_node_get_use_count(cgraph, j) == 1 && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            rows = node;
        } else if (node->op == GGML_OP_GET_ROWS && s.ids != nullptr && node->src[0] == rows && node->src[1] == s.ids && node->type == GGML_TYPE_F32) {
            s.scores = node;
            return s;
        } else {
            return {};
        }
    }
    return {};
}

// makes the sketch of the output matrix once
static bool make_sketch(ggml_backend_sycl_context & ctx, ggml_tensor * logits) {
    const ggml_tensor * w     = logits->src[0];
    auto *              extra = static_cast<ggml_tensor_extra_gpu *>(w->extra);
    sycl::queue &       q     = *ctx.stream();
    if (extra == nullptr || extra->sketch != nullptr) {
        return extra != nullptr;
    }
    if (q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) {
        return false;
    }
    ggml_sycl_opt_for_reorder_dmmv(ctx, w, logits->src[1], logits);
    if (!extra->optimized_feature.reorder) {
        return false;
    }

    constexpr int N_PARTS = 1024;
    const int     n_rows  = w->ne[1];
    void *        memory  = ggml_sycl_malloc_device(sketch::bytes(n_rows), q);
    auto *        temp    = static_cast<float *>(ggml_sycl_malloc_device(std::max(N_PARTS * INPUTS, n_rows) * sizeof(float), q));
    if (memory == nullptr || temp == nullptr) {
        GGML_LOG_WARN("%s: no memory for the sketch of %s, the output search is off\n", __func__, w->name);
        ggml_sycl_free_device(memory, q);
        ggml_sycl_free_device(temp, q);
        g_ggml_sycl_output_search = 0;
        return false;
    }
    const sketch      s(memory, n_rows);
    const q6_k_matrix m(w->data, n_rows);

    std::mt19937          rng;
    std::vector<uint32_t> signs(INPUTS / 32);
    std::generate(signs.begin(), signs.end(), [&] { return (uint32_t) rng(); });
    q.copy(signs.data(), s.signs, signs.size());
    launch_mean(q, m, s, temp, N_PARTS);
    launch_lengths(q, m, s, temp);

    std::vector<float> lengths(n_rows);
    q.copy(temp, lengths.data(), n_rows).wait();
    const float longest = *std::max_element(lengths.begin(), lengths.end());
    const float unit    = longest > 0.0f ? (MIDDLE - 1) / longest : 0.0f;
    q.copy(&unit, s.unit, 1);
    launch_sketch(q, m, s);
    q.wait();
    ggml_sycl_free_device(temp, q);
    extra->sketch = memory;
    return true;
}

int ggml_sycl_match_output_search(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    return match_search(ctx, cgraph, i).n_nodes;
}

void ggml_sycl_prepare_output_search(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (const output_search s = match_search(ctx, cgraph, i); s.n_nodes > 0) {
        make_sketch(ctx, s.logits);
    }
}

int ggml_sycl_try_fuse_output_search(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    const output_search s = match_search(ctx, cgraph, i);
    if (s.n_nodes == 0) {
        return 0;
    }
    const ggml_tensor * w = s.logits->src[0];
    const ggml_tensor * x = s.logits->src[1];
    if (!ggml_sycl_spans_disjoint(x, s.ids) || !ggml_sycl_spans_disjoint(x, s.scores) || !ggml_sycl_spans_disjoint(s.ids, s.scores) || !make_sketch(ctx, s.logits)) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, s.logits, /*num_src=*/2);

    sycl::queue &     q = *ctx.stream();
    const int         k = s.k(), n_rows = w->ne[1], n_tokens = x->ne[1];
    const sketch      of_rows(static_cast<const ggml_tensor_extra_gpu *>(w->extra)->sketch, n_rows);
    const q6_k_matrix m(w->data, n_rows);

    ggml_sycl_pool_alloc<uint8_t> memory(ctx.pool(), workspace::bytes(n_rows, std::min(n_tokens, TOKENS)));
    for (int t = 0; t < n_tokens; t += TOKENS) {
        const token_inputs inputs{ static_cast<const float *>(x->data) + t * (x->nb[1] / sizeof(float)), x->nb[1] / sizeof(float), std::min(n_tokens - t, TOKENS) };
        const workspace    space(memory.get(), n_rows, inputs.n_tokens);
        launch_rotate(q, of_rows, inputs, space);
        launch_scan(q, of_rows, space, inputs.n_tokens, sigmas_of(k));
        launch_select(q, m, inputs, space, k);
        launch_score(q, m, inputs, space, k);
        launch_sort(q, inputs.n_tokens, space, k, static_cast<int32_t *>(s.ids->data) + t * k, s.scores ? static_cast<float *>(s.scores->data) + t * k : nullptr);
    }
    return s.n_nodes;
}

#else

int ggml_sycl_match_output_search(const ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

void ggml_sycl_prepare_output_search(ggml_backend_sycl_context &, const ggml_cgraph *, int) {}

int ggml_sycl_try_fuse_output_search(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
