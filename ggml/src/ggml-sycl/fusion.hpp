#ifndef GGML_SYCL_FUSION_HPP
#define GGML_SYCL_FUSION_HPP

#include <initializer_list>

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

// true if a product has a factor that the kernel must apply (ggml_mul_mat_ext)
bool ggml_sycl_has_scale(const ggml_tensor * mul_mat);

// the tensor that owns the memory of t
const ggml_tensor * ggml_sycl_view_root(const ggml_tensor * t);

// true if the backend has nothing to do for the node
bool ggml_sycl_is_idle(const ggml_tensor * node);

void ggml_sycl_opt_for_reorder_dmmv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                    const ggml_tensor * src1, ggml_tensor * dst);

#endif  // GGML_SYCL_FUSION_HPP
