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

static bool can_be_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    if (ggml_sycl_is_in_tiles(w)) {
        return true;
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    if (extra == nullptr || extra->optimized_feature.reorder || w->buffer->buft != ggml_backend_sycl_buffer_type(ctx.device)) {
        return false;
    }
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K) || !ggml_is_contiguous(w) || w->ne[1] % ROWS != 0 || w->ne[3] != 1 ||
            w->ne[2] > GGML_SYCL_MMID_SCHED_MAX_EXPERTS || (uintptr_t) w->data % 8 != 0) {
        return false;
    }
    // a tile on its way into the new layout, and the counters of the schedule
    const size_t local_mem = ctx.stream()->get_device().get_info<sycl::info::device::local_mem_size>();
    return ROWS * w->nb[1] <= local_mem && 3 * (w->ne[2] + 1) * sizeof(uint32_t) <= local_mem;
}

static void make_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    if (ggml_sycl_is_in_tiles(w)) {
        return;
    }
    with_tile_type(w->type, [&](auto tag) {
        using block_q_t = typename decltype(tag)::block_t;
        launch_to_tiles(*ctx.stream(), static_cast<block_q_t *>(w->data), ggml_nrows(w) / ROWS, w->ne[0] / QK_K);
    });
    static_cast<ggml_tensor_extra_gpu *>(w->extra)->optimized_feature.tiles = true;
}

struct moe_block {
    const ggml_tensor * gate    = nullptr;
    const ggml_tensor * up      = nullptr;
    const ggml_tensor * down    = nullptr;
    const ggml_tensor * weights = nullptr;  // of the experts, if the block ends with their sum
    ggml_tensor *       dst     = nullptr;
    int                 n_nodes = 0;
};

static moe_block match_block(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_moe_tiles || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd || !ggml_sycl_xmx_enabled(ctx.device) ||
            !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, { i + 3 })) {
        return {};
    }
    const ggml_tensor * first = cgraph->nodes[i];
    const ggml_tensor * glu   = cgraph->nodes[i + 2];
    ggml_tensor *       down  = cgraph->nodes[i + 3];
    const ggml_tensor * gate  = glu->src[0];
    const ggml_tensor * up    = glu->src[1];
    const ggml_tensor * other = cgraph->nodes[i + 1];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) /* swapped */ || down->src[1] != glu ||
            !((gate == first && up == other) || (gate == other && up == first))) {
        return {};
    }
    const ggml_tensor * x   = first->src[1];
    const ggml_tensor * ids = first->src[2];
    for (const ggml_tensor * node : { gate, up, (const ggml_tensor *) down }) {
        if (node->src[1] != (node == down ? glu : x) || node->src[2] != ids || node->type != GGML_TYPE_F32 || ggml_get_src_scale(node, 0) != nullptr ||
                ggml_get_src_scale(node, 1) != nullptr || !ggml_sycl_src1_f16_ok(node) || !can_be_tiles(ctx, node->src[0])) {
            return {};
        }
    }
    if (gate->src[0]->type != up->src[0]->type || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[1] != 1 || ids->nb[0] != sizeof(int32_t)) {
        return {};
    }

    moe_block b;
    b.gate    = gate;
    b.up      = up;
    b.down    = down;
    b.dst     = down;
    b.n_nodes = 4;

    ggml_sycl_moe_weighted_reduction_match sum;
    if (ids->ne[1] <= MAX_TOKENS && ids->ne[0] * ids->ne[1] <= MAX_PAIRS && ggml_node_has_n_uses(cgraph, i + 3, 1) && i + 4 < cgraph->n_nodes &&
            ggml_sycl_match_moe_weighted_reduction(cgraph, i + 4, sum) && sum.experts == down && sum.experts_add == nullptr && sum.expert_scale == nullptr) {
        b.weights = sum.weights;
        b.dst     = sum.dst;
        b.n_nodes += sum.node_count;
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

template <typename batch_t> static void run_glu(sycl::queue & q, const moe_block & b, const packed_block * x, const batch_t & batch, packed_halves * hidden) {
    with_tile_type(b.gate->src[0]->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_glu<tile_t>(q, tiles_of(b.gate->src[0]), tiles_of(b.up->src[0]), x, batch, hidden);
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
        for (const ggml_tensor * node : { b.gate, b.up, b.down }) {
            make_tiles(ctx, node->src[0]);
        }
    }
}

// The first launches read the inputs of the block and the last one writes its output, so the output may share memory with an input.
int ggml_sycl_try_fuse_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    const moe_block b = match_block(ctx, cgraph, i);
    if (b.n_nodes == 0) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, b.dst, /*num_src=*/2);
    for (const ggml_tensor * node : { b.gate, b.up, b.down }) {
        make_tiles(ctx, node->src[0]);
    }

    sycl::queue &       q             = *ctx.stream();
    const ggml_tensor * x             = b.gate->src[1];
    const expert_ids    ids           = ids_of(b.gate->src[2]);
    const int           n_blocks      = x->ne[0] / QK_K;
    const int           hidden_blocks = b.gate->ne[0] / QK_K;

    ggml_sycl_pool_alloc<packed_block>  packed(ctx.pool(), (size_t) ids.n_tokens * n_blocks);
    ggml_sycl_pool_alloc<packed_halves> hidden(ctx.pool(), (size_t) ids.n_pairs() * hidden_blocks);
    if (b.weights != nullptr) {
        ggml_sycl_pool_alloc<chunk_table> table(ctx.pool(), 1);
        launch_pack(q, rows_of(x), n_blocks, packed.get(), ids, static_cast<const float *>(b.weights->data), table.get());
        run_glu(q, b, packed.get(), small_batch(table.get(), ids), hidden.get());
        with_tile_type(b.down->src[0]->type, [&](auto tag) {
            using tile_t = typename decltype(tag)::type;
            launch_down_sum<tile_t>(q, tiles_of(b.down->src[0]), hidden.get(), table.get(), ids, static_cast<float *>(b.dst->data));
        });
    } else {
        launch_pack(q, rows_of(x), n_blocks, packed.get(), ids);
        moe_schedule schedule(ctx, ids, b.gate->src[0]->ne[2]);
        run_glu(q, b, packed.get(), schedule.batch(ids), hidden.get());
        run_down(ctx, hidden.get(), ids.n_used, schedule.batch(ids), b.down);
    }
    return b.n_nodes;
}

void ggml_sycl_mul_mat_id_tiles(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[1];
    const expert_ids    ids      = ids_of(dst->src[2]);
    const int           n_blocks = x->ne[0] / QK_K;

    ggml_sycl_pool_alloc<packed_halves> packed(ctx.pool(), (size_t) ids.n_tokens * x->ne[1] * n_blocks);
    launch_pack(*ctx.stream(), rows_of(x), n_blocks, packed.get(), ids);
    moe_schedule schedule(ctx, ids, dst->src[0]->ne[2]);
    run_down(ctx, packed.get(), (int) x->ne[1], schedule.batch(ids), dst);
}

#else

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

#endif  // GGML_SYCL_MMVQ_HAS_XMX
