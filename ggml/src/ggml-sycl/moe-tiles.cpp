#include "moe-tiles.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "fused-gemm.hpp"
#include "fusion.hpp"
#include "ggml-backend-impl.h"
#include "moe-tiles-kernels.hpp"

using namespace ggml_sycl_tiles;

// f(tag) with the tile type of a weight type
template <typename F> static void with_tile_type(ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_K:
            return f(tile_of<block_q4_K>{});
        case GGML_TYPE_Q5_K:
            return f(tile_of<block_q5_K>{});
        case GGML_TYPE_Q6_K:
            return f(tile_of<block_q6_K>{});
        default:
            GGML_ABORT("%s has no tiles", ggml_type_name(type));
    }
}

static bool is_expert_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

bool ggml_sycl_can_be_tiles(const ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    if (ggml_sycl_is_in_tiles(w)) {
        return true;
    }
    const auto * extra    = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    const bool   has_rest = w->type == GGML_TYPE_Q8_0 && w->ne[2] == 1 && w->ne[1] % ROWS == REST;
    return extra != nullptr && !extra->optimized_feature.reorder && w->buffer->buft == ggml_backend_sycl_buffer_type(ctx.device) && ggml_is_contiguous(w) && w->ne[0] % QK_K == 0 &&
           (w->ne[1] % ROWS == 0 || has_rest) && w->ne[3] == 1 && (uintptr_t) w->data % 8 == 0;
}

// the counters of the schedule are in the local memory
static bool can_be_expert_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    return ggml_sycl_is_in_tiles(w) || (ggml_sycl_can_be_tiles(ctx, w) && w->ne[2] <= GGML_SYCL_MMID_SCHED_MAX_EXPERTS &&
           3 * (w->ne[2] + 1) * sizeof(uint32_t) <= ctx.stream()->get_device().get_info<sycl::info::device::local_mem_size>());
}

void ggml_sycl_make_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    if (ggml_sycl_is_in_tiles(w)) {
        return;
    }
    // a recording would convert the weight again at each replay
    GGML_ASSERT(ctx.stream()->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording);
    const auto convert = [&](auto tag) {
        using block_q_t       = typename decltype(tag)::block_t;
        sycl::queue & q       = *ctx.stream();
        const size_t  n_rows  = ggml_nrows(w), n_blocks = w->nb[1] / sizeof(block_q_t);
        const size_t  n_copy  = std::min(n_rows, std::max<size_t>(1, (32 << 20) / (ROWS * w->nb[1])) * ROWS);
        block_q_t *   data    = static_cast<block_q_t *>(w->data);

        ggml_sycl_pool_alloc<block_q_t> copy(ctx.pool(), n_copy * n_blocks);
        for (size_t row = 0; row < n_rows; row += n_copy) {
            const size_t n = std::min(n_copy, n_rows - row);
            q.copy<block_q_t>(data + row * n_blocks, copy.get(), n * n_blocks);
            launch_to_tiles(q, copy.get(), data + row * n_blocks, n, n_blocks);
        }
    };
    if (w->type == GGML_TYPE_Q8_0) {
        convert(tile_of<block_q8_0>{});
    } else {
        with_tile_type(w->type, convert);
    }
    static_cast<ggml_tensor_extra_gpu *>(w->extra)->optimized_feature.tiles = true;
    ++g_ggml_sycl_layout_changes;
}

struct expert_nodes {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    const ggml_tensor * down = nullptr;
};

struct moe_block {
    expert_nodes        experts;
    const ggml_tensor * weights = nullptr;  // of the experts of a small batch, their sum belongs to the block
    expert_nodes        shared;             // the shared expert, empty if there is none. It belongs to the block of a small batch
    const ggml_tensor * scale   = nullptr;  // of the shared expert
    ggml_tensor *       dst     = nullptr;
    int                 n_nodes = 0;

    template <typename F> void for_each_weight(const F & f) const {
        for (const expert_nodes & e : { experts, shared }) {
            if (e.down != nullptr) {
                f(e.gate->src[0]);
                f(e.up->src[0]);
                f(e.down->src[0]);
            }
        }
    }
};

// {gate, up, glu, down} with the GLU silu(gate . x) * (up . x), from node i on
static bool match_expert(const ggml_cgraph * cgraph, int i, expert_nodes & e) {
    const ggml_tensor * first = cgraph->nodes[i];
    const ggml_tensor * other = cgraph->nodes[i + 1];
    const ggml_tensor * glu   = cgraph->nodes[i + 2];
    e = { glu->src[0], glu->src[1], cgraph->nodes[i + 3] };
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) /* swapped */ || e.down->src[1] != glu ||
            !((e.gate == first && e.up == other) || (e.gate == other && e.up == first)) || e.gate->src[1] != e.up->src[1]) {
        return false;
    }
    for (const ggml_tensor * node : { e.gate, e.up, e.down }) {
        if (node->type != GGML_TYPE_F32 || ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr || !ggml_sycl_src1_f16_ok(node)) {
            return false;
        }
    }
    const ggml_tensor * x = e.gate->src[1];
    return e.gate->src[0]->type == e.up->src[0]->type && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float);
}

static const ggml_tensor * without_reshape(const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE) {
        t = t->src[0];
    }
    return t;
}

static bool are_operands(const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
    return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
}

// The nodes from i on: experts_sum + shared expert * sigmoid(scale . x). Returns their number, 0 if there is no shared expert.
static int match_shared_expert(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, const ggml_tensor * experts_sum, moe_block & b) {
    constexpr int       n      = 8;
    const ggml_tensor * x      = without_reshape(b.experts.gate->src[1]);
    const ggml_tensor * w_gate = b.experts.gate->src[0];
    expert_nodes        e;
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + n - 1 }) ||
            !ggml_node_has_n_uses(cgraph, i - 1, 1) || !match_expert(cgraph, i, e) || without_reshape(e.gate->src[1]) != x) {
        return 0;
    }
    const ggml_tensor * dot     = cgraph->nodes[i + 4];
    const ggml_tensor * sigmoid = cgraph->nodes[i + 5];
    const ggml_tensor * scaled  = cgraph->nodes[i + 6];
    const ggml_tensor * sum     = cgraph->nodes[i + 7];
    const ggml_tensor * scale   = dot->src[0];
    if (without_reshape(dot->src[1]) != x || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || sigmoid->src[0] != dot || !are_operands(scaled, e.down, sigmoid) ||
            !are_operands(sum, experts_sum, scaled) || scale->type != GGML_TYPE_F32 || ggml_nelements(scale) != w_gate->ne[0] || dot->type != GGML_TYPE_F32 || !ggml_is_contiguous(sum)) {
        return 0;
    }
    for (const ggml_tensor * node : { e.gate, e.up, e.down }) {
        if (node->src[0]->type != GGML_TYPE_Q8_0 || node->src[0]->ne[2] != 1 || !ggml_sycl_can_be_tiles(ctx, node->src[0]) || node->src[0]->ne[1] % ROWS != 0) {
            return 0;
        }
    }
    // two threads for each tile of the shared expert, in whole rows of the range of the other experts
    const int64_t n_ff = w_gate->ne[1], n_shared = e.gate->src[0]->ne[1];
    if (x->ne[0] > MAX_SHARED_BLOCKS * QK_K || n_shared > MAX_SHARED_HIDDEN * QK_K || n_ff % (2 * ROWS) != 0 || 2 * n_shared % n_ff != 0) {
        return 0;
    }
    b.shared = e;
    b.scale  = scale;
    return n;
}

static moe_block match_block(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    expert_nodes e;
    if (!g_ggml_sycl_moe_tiles || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd || !ggml_sycl_xmx_enabled(ctx.device) ||
            !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, { i + 3 }) || !match_expert(cgraph, i, e)) {
        return {};
    }
    const ggml_tensor * ids = e.gate->src[2];
    for (const ggml_tensor * node : { e.gate, e.up, e.down }) {
        if (node->src[2] != ids || !is_expert_type(node->src[0]->type) || !can_be_expert_tiles(ctx, node->src[0])) {
            return {};
        }
    }
    if (e.gate->src[1]->ne[1] != 1 || ids->nb[0] != sizeof(int32_t)) {
        return {};
    }

    moe_block b;
    b.experts = e;
    b.dst     = cgraph->nodes[i + 3];
    b.n_nodes = 4;

    ggml_sycl_moe_weighted_reduction_match sum;
    if (ggml_node_has_n_uses(cgraph, i + 3, 1) && i + 4 < cgraph->n_nodes && ggml_sycl_match_moe_weighted_reduction(cgraph, i + 4, sum) && sum.experts == e.down &&
            sum.experts_add == nullptr && sum.expert_scale == nullptr) {
        // every batch moves the shared expert into tiles, or a large first batch would give it the reordered layout
        const int n_shared = match_shared_expert(ctx, cgraph, i + 4 + sum.node_count, sum.dst, b);
        if (ids->ne[1] <= MAX_TOKENS && ids->ne[0] * ids->ne[1] <= MAX_PAIRS) {
            b.weights = sum.weights;
            b.n_nodes += sum.node_count + n_shared;
            b.dst     = cgraph->nodes[i + b.n_nodes - 1];
        }
    }
    return b;
}

static expert_tiles tiles_of(const ggml_tensor * w) {
    return { static_cast<const uint8_t *>(w->data), w->nb[2], ROWS * w->nb[1], (int) w->ne[1] / ROWS, (int) w->ne[0] / QK_K };
}

static expert_ids ids_of(const ggml_tensor * ids) {
    return { static_cast<const int32_t *>(ids->data), ids->nb[1], (int) ids->ne[0], (int) ids->ne[1] };
}

static token_rows rows_of(const ggml_tensor * t) {
    return { static_cast<uint8_t *>(t->data), t->nb[1], t->nb[2], (int) t->ne[1] };
}

// the pairs of a token and an expert slot in the order of the experts, in chunks
struct moe_schedule {
    const int                                         n_chunks;
    ggml_sycl_pool_alloc<mmid_row_mapping>            pairs;
    ggml_sycl_pool_alloc<ggml_sycl_grouped_gemm_tile> chunks;
    ggml_sycl_pool_alloc<uint32_t>                    offsets;

    moe_schedule(ggml_backend_sycl_context & ctx, const expert_ids & ids, int64_t n_experts)
        : n_chunks(ggml_sycl_mmid_max_tiles(ids.n_pairs(), n_experts, MAX_CHUNK)),
          pairs(ctx.pool(), ids.n_pairs() + MAX_CHUNK), chunks(ctx.pool(), n_chunks), offsets(ctx.pool(), n_experts + 1) {
        const bool ok = ggml_sycl_build_mmid_schedule(ids.data, ids.stride, n_experts, ids.n_used, ids.n_tokens, n_chunks, MAX_CHUNK, pairs.get(), chunks.get(), offsets.get(), ctx.stream());
        GGML_ASSERT(ok);
    }

    large_batch batch(const expert_ids & ids) { return { reinterpret_cast<const int32_t *>(chunks.get()), reinterpret_cast<const int32_t *>(pairs.get()), n_chunks, ids.n_used }; }
};

template <typename batch_t> static void run_glu(sycl::queue & q, const moe_block & b, const packed_block * x, const batch_t & batch, packed_halves * hidden, const shared_expert & shared = {}) {
    with_tile_type(b.experts.gate->src[0]->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_glu<tile_t>(q, tiles_of(b.experts.gate->src[0]), tiles_of(b.experts.up->src[0]), x, batch, hidden, shared);
    });
}

static void run_down(ggml_backend_sycl_context & ctx, const packed_halves * x, int x_rows, const large_batch & batch, const ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[2];
    ggml_sycl_zero_skipped_rows({ static_cast<char *>(dst->data), nullptr, dst->ne[1], dst->nb[1], dst->nb[2] }, dst->ne[0], static_cast<const int32_t *>(ids->data), ids->nb[1], ids->ne[0], ids->ne[1], ctx.stream());
    with_tile_type(dst->src[0]->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_down<tile_t>(*ctx.stream(), tiles_of(dst->src[0]), x, x_rows, batch, (int) ids->ne[0], rows_of(dst));
    });
}

int ggml_sycl_match_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    return match_block(ctx, cgraph, i).n_nodes;
}

void ggml_sycl_prepare_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    const moe_block b = match_block(ctx, cgraph, i);
    if (b.n_nodes > 0) {
        b.for_each_weight([&](const ggml_tensor * w) { ggml_sycl_make_tiles(ctx, w); });
    }
}

static void run_small(ggml_backend_sycl_context & ctx, const moe_block & b) {
    sycl::queue &       q             = *ctx.stream();
    const ggml_tensor * x             = b.experts.gate->src[1];
    const expert_ids    ids           = ids_of(b.experts.gate->src[2]);
    const int           n_blocks      = x->ne[0] / QK_K;
    const int           hidden_blocks = b.experts.gate->ne[0] / QK_K;
    const int           shared_blocks = b.scale != nullptr ? b.shared.gate->ne[0] / QK_K : 0;

    ggml_sycl_pool_alloc<packed_block>  packed(ctx.pool(), ids.n_tokens * n_blocks);
    ggml_sycl_pool_alloc<packed_halves> hidden(ctx.pool(), ids.n_pairs() * hidden_blocks + ids.n_tokens * shared_blocks);
    ggml_sycl_pool_alloc<chunk_table>   table(ctx.pool(), 1);

    shared_expert shared;
    const float * scale = nullptr;
    if (b.scale != nullptr) {
        shared = { tiles_of(b.shared.gate->src[0]), tiles_of(b.shared.up->src[0]), tiles_of(b.shared.down->src[0]), table.get(), hidden.get() + ids.n_pairs() * hidden_blocks, ids.n_tokens };
        scale  = static_cast<const float *>(b.scale->data);
    }
    launch_pack(q, rows_of(x), n_blocks, packed.get(), ids, static_cast<const float *>(b.weights->data), scale, table.get());
    run_glu(q, b, packed.get(), small_batch(table.get(), ids), hidden.get(), shared);
    with_tile_type(b.experts.down->src[0]->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_down_sum<tile_t>(q, tiles_of(b.experts.down->src[0]), hidden.get(), table.get(), ids, static_cast<float *>(b.dst->data), shared);
    });
}

static void run_large(ggml_backend_sycl_context & ctx, const moe_block & b) {
    sycl::queue &       q             = *ctx.stream();
    const ggml_tensor * x             = b.experts.gate->src[1];
    const expert_ids    ids           = ids_of(b.experts.gate->src[2]);
    const int           n_blocks      = x->ne[0] / QK_K;
    const int           hidden_blocks = b.experts.gate->ne[0] / QK_K;

    ggml_sycl_pool_alloc<packed_block>  packed(ctx.pool(), (size_t) ids.n_tokens * n_blocks);
    ggml_sycl_pool_alloc<packed_halves> hidden(ctx.pool(), (size_t) ids.n_pairs() * hidden_blocks);
    launch_pack(q, rows_of(x), ids.n_tokens, n_blocks, packed.get());
    moe_schedule schedule(ctx, ids, b.experts.gate->src[0]->ne[2]);
    run_glu(q, b, packed.get(), schedule.batch(ids), hidden.get());
    run_down(ctx, hidden.get(), ids.n_used, schedule.batch(ids), b.experts.down);
}

// The first launches read the inputs of the block and the last one writes its output, so the output may share memory with an input.
int ggml_sycl_try_fuse_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    const moe_block b = match_block(ctx, cgraph, i);
    if (b.n_nodes == 0) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, b.dst, /*num_src=*/2);
    b.for_each_weight([&](const ggml_tensor * w) { ggml_sycl_make_tiles(ctx, w); });
    if (b.weights != nullptr) {
        run_small(ctx, b);
    } else {
        run_large(ctx, b);
    }
    return b.n_nodes;
}

void ggml_sycl_mul_mat_id_tiles(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[1];
    const expert_ids    ids      = ids_of(dst->src[2]);
    const int           n_blocks = x->ne[0] / QK_K;

    ggml_sycl_pool_alloc<packed_halves> packed(ctx.pool(), (size_t) ids.n_tokens * x->ne[1] * n_blocks);
    launch_pack(*ctx.stream(), rows_of(x), ids.n_tokens, n_blocks, packed.get());
    moe_schedule schedule(ctx, ids, dst->src[0]->ne[2]);
    run_down(ctx, packed.get(), (int) x->ne[1], schedule.batch(ids), dst);
}

void ggml_sycl_mul_mat_tiles(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w        = dst->src[0];
    const ggml_tensor * x        = dst->src[1];
    const int           n_tokens = ggml_nrows(x), n_blocks = x->ne[0] / QK_K;
    GGML_ASSERT(w->type == GGML_TYPE_Q8_0 && x->type == GGML_TYPE_F32 && x->ne[1] == n_tokens);

    const auto rows = [](const ggml_tensor * t) { return token_rows{ static_cast<uint8_t *>(t->data), 0, t->nb[1], 1 }; };

    ggml_sycl_pool_alloc<packed_block> packed(ctx.pool(), (size_t) n_tokens * n_blocks);
    launch_pack(*ctx.stream(), rows(x), n_tokens, n_blocks, packed.get());
    launch_mul_mat(*ctx.stream(), tiles_of(w), w->ne[1] % ROWS != 0, packed.get(), n_tokens, rows(dst));
}

#else

bool ggml_sycl_can_be_tiles(const ggml_backend_sycl_context &, const ggml_tensor *) {
    return false;
}

void ggml_sycl_make_tiles(ggml_backend_sycl_context &, const ggml_tensor *) {
    GGML_ABORT("built without XMX");
}

int ggml_sycl_match_moe_tiles(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

void ggml_sycl_prepare_moe_tiles(ggml_backend_sycl_context &, const ggml_cgraph *, int) {}

int ggml_sycl_try_fuse_moe_tiles(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

void ggml_sycl_mul_mat_id_tiles(ggml_backend_sycl_context &, ggml_tensor *) {
    GGML_ABORT("built without XMX");
}

void ggml_sycl_mul_mat_tiles(ggml_backend_sycl_context &, ggml_tensor *) {
    GGML_ABORT("built without XMX");
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
