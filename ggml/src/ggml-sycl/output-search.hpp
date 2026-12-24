#ifndef GGML_SYCL_OUTPUT_SEARCH_HPP
#define GGML_SYCL_OUTPUT_SEARCH_HPP

#include "common.hpp"

// The best tokens without the logits of the whole vocabulary (output-search-kernels.hpp). A search takes the place of {MUL_MAT, ARGMAX}, or of {MUL_MAT, TOP_K, RESHAPE, GET_ROWS}, if nothing else reads the logits.

// the number of nodes of the search that starts at node i, 0 if there is none
int ggml_sycl_match_output_search(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// makes the sketch of the output matrix for the search that starts at node i, before a graph is recorded
void ggml_sycl_prepare_output_search(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// runs the search that starts at node i, returns the number of its nodes
int ggml_sycl_try_fuse_output_search(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_OUTPUT_SEARCH_HPP
