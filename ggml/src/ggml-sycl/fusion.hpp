#ifndef GGML_SYCL_FUSION_HPP
#define GGML_SYCL_FUSION_HPP

#include <initializer_list>
#include <vector>

#include "common.hpp"

// Backend-side fusability test. `ops` names a candidate op sequence starting at cgraph node
// `node_idx`, and `unary_ops` the GGML_UNARY_OP each GGML_OP_UNARY in `ops` must carry, in
// order; the result is true only if ggml considers that subgraph fusable *and* the SYCL
// kernel which would service it accepts the tensors involved (types, shapes, contiguity).
//
// Lives in its own translation unit because it grows a branch per supported op sequence.
bool ggml_sycl_can_fuse(const ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                        std::initializer_list<enum ggml_unary_op> unary_ops);

// A fused kernel reads its inputs later than the first node of the sequence. ggml_backend_sycl_graph_optimize() adds allocation dependencies that keep the inputs in memory, but not every caller runs it (e.g. the meta backend), so each fusion also checks that its outputs and the nodes in between do not overwrite an input.
// Tensors without memory count as disjoint: graph_optimize runs before the allocation.
bool ggml_sycl_spans_disjoint(const ggml_tensor * a, const ggml_tensor * b);

// for kernels that can work in place
bool ggml_sycl_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b);

// true if a product has a factor that the kernel must apply (ggml_mul_mat_ext)
bool ggml_sycl_has_scale(const ggml_tensor * mul_mat);

template <typename T> T * ggml_sycl_data_of(const ggml_tensor * t) {
    return static_cast<T *>(t->data);
}

// the tensor that owns the memory of t
const ggml_tensor * ggml_sycl_view_root(const ggml_tensor * t);

// true if the backend has nothing to do for the node
bool ggml_sycl_is_idle(const ggml_tensor * node);

struct ggml_backend_graph_optimize_params;

// source i of the node, or the owner of its memory if it is a view. Null if this tensor is not the result of `op`.
const ggml_tensor * ggml_sycl_source(const ggml_tensor * node, int i, ggml_op op);
const ggml_tensor * ggml_sycl_source(const ggml_tensor * node, int i, ggml_unary_op op);

// true if t has all values of the result `of`, in the same order and without gaps
bool ggml_sycl_is_whole(const ggml_tensor * t, const ggml_tensor * of);

// A launch can compute nodes that are not neighbors. graph_optimize moves them into one run, with the views of their results, and the launch is found again at the first node of the run.
// `nodes` has all nodes that the launch computes, the last one in the graph is the last one here. The rest of the graph reads only `outputs`, a part of them, and what the nodes store into other tensors.
//
// ggml_sycl_gather_run() returns the index of the last node of the run, -1 if the nodes cannot be moved.
// ggml_sycl_match_run() returns the number of nodes in the run that starts at node i, 0 if these are not the nodes or an output overlaps an input or another output. Only the memory of `updated` may be an input and an output.
// The launch can use the memory of `scratch` for other data. These are results that only the run reads.
int ggml_sycl_gather_run(ggml_cgraph * cgraph, const std::vector<const ggml_tensor *> & nodes, const std::vector<const ggml_tensor *> & outputs, ggml_backend_graph_optimize_params * params);
int ggml_sycl_match_run(const ggml_cgraph * cgraph, int i, const std::vector<const ggml_tensor *> & nodes, const std::vector<const ggml_tensor *> & outputs, const ggml_tensor * updated = nullptr, const std::vector<const ggml_tensor *> & scratch = {});

struct ggml_sycl_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * experts_add  = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;

    // needed by a kernel that writes the sum of a token while it still reads the other tokens
    bool is_dst_disjoint() const;
};

bool ggml_sycl_match_moe_weighted_reduction(const ggml_cgraph * cgraph, int node_idx,
                                            ggml_sycl_moe_weighted_reduction_match & match);

int  ggml_sycl_match_shexp_gate_add(const ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_shexp_gate_add(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

struct ggml_sycl_hc_post_rms_mul_args;
bool ggml_sycl_match_hc_post_rms_mul(const ggml_cgraph * cgraph, int sig, ggml_sycl_hc_post_rms_mul_args & args);
int  ggml_sycl_match_shexp_hc_post(const ggml_cgraph * cgraph, int i, ggml_sycl_hc_post_rms_mul_args & args);
int  ggml_sycl_match_moe_hc_post(const ggml_cgraph * cgraph, int i, ggml_sycl_hc_post_rms_mul_args & args);
int  ggml_sycl_try_fuse_hc_post_rms_mul(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_shexp_hc_post(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_moe_hc_post(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

// moves the weighted sum of the experts right in front of the hc_post at post_idx, unless it is before node `first`
void ggml_sycl_gather_moe_hc_post(ggml_cgraph * cgraph, int first, int post_idx, ggml_backend_graph_optimize_params * params);
struct ggml_sycl_gated_delta_net_fused_cache;
int  ggml_sycl_try_gdn_cache_fusion(const ggml_cgraph * cgraph, int node_idx,
                                    ggml_sycl_gated_delta_net_fused_cache & fused_state_cpy);
int  ggml_sycl_try_fuse_gdn_prologue(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
void ggml_sycl_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params);

int  ggml_sycl_match_scale_silu(const ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_scale_silu(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

int  ggml_sycl_match_rms_norm_mul_gate(const ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_rms_norm_mul_gate(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
void ggml_sycl_gather_rms_norm_mul_gate(ggml_cgraph * cgraph, int mul_idx, ggml_backend_graph_optimize_params * params);

// The new keys of the blocks of a k-pool indexer: the mean of the raw keys of the cells of a block, then norm and rope, stored in the table of the block keys
struct ggml_sycl_kpool_nodes {
    const ggml_tensor * raw;      // the keys of all cells
    const ggml_tensor * members;  // the cells of the new blocks
    const ggml_tensor * scale;
    const ggml_tensor * norm;
    const ggml_tensor * gamma;    // the weights of the norm
    const ggml_tensor * rope;
    const ggml_tensor * store;
};

// returns the index of the store, or -1
int  ggml_sycl_match_kpool_rope_set_rows(const ggml_cgraph * cgraph, int i, ggml_sycl_kpool_nodes & nodes);
int  ggml_sycl_try_fuse_kpool_rope_set_rows(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

int  ggml_sycl_match_rms_norm_mul_rope(const ggml_cgraph * cgraph, int i, int & idx_sr_out);
int  ggml_sycl_try_fuse_rms_norm_mul_rope(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
int  ggml_sycl_match_rope_set_rows(const ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_rope_set_rows(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
void ggml_sycl_gather_rope_set_rows(ggml_cgraph * cgraph, int sr_idx, ggml_backend_graph_optimize_params * params);

int  ggml_sycl_match_fwht_set_rows(const ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_fwht_set_rows(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
void ggml_sycl_gather_fwht_set_rows(ggml_cgraph * cgraph, int sr_idx, ggml_backend_graph_optimize_params * params);

int  ggml_sycl_match_scale_silu_hc_pre(const ggml_cgraph * cgraph, int i);
int  ggml_sycl_match_hc_pre_gate_mm(const ggml_cgraph * cgraph, int i);
int  ggml_sycl_try_fuse_hc_pre_gate_mm(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
void ggml_sycl_opt_for_reorder_dmmv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                    const ggml_tensor * src1, ggml_tensor * dst);
int  ggml_sycl_try_fuse_top_k_rows_pair(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

void ggml_sycl_gather_get_rows_lightning_indexer(ggml_cgraph * cgraph, int li_idx,
                                                 ggml_backend_graph_optimize_params * params);
int  ggml_sycl_try_fuse_get_rows_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_FUSION_HPP
