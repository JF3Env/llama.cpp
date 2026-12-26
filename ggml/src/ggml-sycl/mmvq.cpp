#include "mmvq.hpp"

#include "ggml.h"
#include "common.hpp"
#include "element_wise.hpp"
#include "quants.hpp"
#include "vecdotq.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX
#    include "esimd.hpp"
#endif // GGML_SYCL_MMVQ_HAS_XMX

// vec_dot_q_sycl_t adapters for the IQ vec_dots that take their codebook tables as extra
// arguments: bind the constant tables here (as vec_dot_iq2_s_q8_1 / vec_dot_iq1_m_q8_1 already do
// internally) so they can be used as template arguments of mul_mat_vec_q_moe.
static __dpct_inline__ float vec_dot_iq2_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq2_xxs_q8_1(vbq, bq8_1, iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
}

static __dpct_inline__ float vec_dot_iq2_xs_q8_1_moe(const void * __restrict__ vbq,
                                                     const block_q8_1 * __restrict__ bq8_1,
                                                     const int & iqs) {
    return vec_dot_iq2_xs_q8_1(vbq, bq8_1, iqs, iq2xs_grid);
}

static __dpct_inline__ float vec_dot_iq3_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq3_xxs_q8_1(vbq, bq8_1, iqs, iq3xxs_grid);
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

static __dpct_inline__ float vec_dot_iq1_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq1_s_q8_1(vbq, bq8_1, iqs, iq1s_grid_gpu);
}

// Minimum weight-row count at which the Q4_K multi-column MMVQ kernel handles two output rows per
// subgroup (rows_per_sg == 2) instead of one, when ncols_dst == 2.
//
// Pairing rows lets a subgroup load each activation block once and apply it to two rows, at the cost
// of halving the number of subgroups in the launch. With only two destination columns there is too
// little work per row to hide that loss of parallelism, so pairing only pays off once there are
// enough rows to keep the device occupied. This is a measured performance crossover, not a
// correctness or hardware limit - both variants compute the same result for any nrows.
//
// Derived on Intel Arc Pro B70 with `test-backend-ops perf -o MUL_MAT` (Q4_K, ncols_dst == 2),
// sweeping nrows over 5120..6912 at ncols 17408 and 19968: one row per subgroup was up to 9% faster
// below the crossover, two rows per subgroup 8-15% faster above it, and the crossover fell inside
// (6144, 6272] for both ncols with no measurable ncols dependence. A later 32-row granularity sweep
// narrowed it to (6144, 6176], so 6272 is a conservative gate rather than the exact crossover.
// ncols_dst >= 3 amortizes the activation loads over more columns and is faster with two rows at
// every row count, so it does not consult this threshold.
static constexpr int Q4_K_MMVQ_ROW_PAIR_MIN_NROWS = 6272;

template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_reorder(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                                  const int ncols, const int nrows, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row          = workgroup_id * sg_range + sg_id;

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int ibx = row * blocks_per_row + i;  // x block index

        const auto         bx_offset      = block_type::get_block_offset(ibx, nblocks);
        const auto         d_offset       = block_type::get_d_offset(nrows, ncols, ibx);
        // Y block index that aligns with ibx
        const int iby = i * block_type::block_to_q8_1_ratio();
        const int8_t* q8_1_quant_ptr = (const int8_t*)vy + iby * QK8_1;
        const sycl::half2* q8_1_ds_ptr = (const sycl::half2*)((const char*)vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            // x block quant index when casting the quants to int
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
        }
    }

    auto sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum, std::plus<>());

    if (sg.leader()) {
        dst[row] = sum;
    }
}

// With has_fusion, `vgate` is a second weight matrix sharing vx's shape, stride and reorder
// layout: one pass computes both row dot products and the epilogue writes glu(gate, up).
template <typename reorder_vec_dot_q_sycl, int ncols_dst, bool has_fusion = false, int rows_per_sg = 1,
          bool shared_weights = reorder_vec_dot_shared_weights<reorder_vec_dot_q_sycl::gtype>::value>
static void mul_mat_vec_q_reorder_ncols(const void * __restrict__ vx, const void * __restrict__ vgate,
                                        const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                                        const int nrows, const int stride_col_y_bytes, const int stride_col_dst,
                                        const ggml_glu_op glu_op, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row0         = (workgroup_id * sg_range + sg_id) * rows_per_sg;

    // row is sub-group uniform, so this retires whole sub-groups and the collectives below
    // stay convergent
    if (row0 >= nrows) {
        return;
    }

    static_assert(rows_per_sg == 1 ||
                  reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value);

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum[ncols_dst][rows_per_sg] = {};
    // sized 1 rather than 0 when unused: zero-length arrays are not standard C++, and the
    // array is dead and eliminated in that case
    [[maybe_unused]] float partial_gate[has_fusion ? ncols_dst : 1][has_fusion ? rows_per_sg : 1] = {};
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int  iby       = i * block_type::block_to_q8_1_ratio();

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            if constexpr (rows_per_sg > 1) {
                typename reorder_vec_dot_q_sycl::weights wx[rows_per_sg];
                [[maybe_unused]] typename reorder_vec_dot_q_sycl::weights wg[rows_per_sg];
#pragma unroll
                for (int r = 0; r < rows_per_sg; ++r) {
                    const int row = sycl::min(row0 + r, nrows - 1);
                    const int ibx = row * blocks_per_row + i;
                    const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                    const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                    wx[r] = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                    if constexpr (has_fusion) {
                        wg[r] = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));
                    const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);
#pragma unroll
                    for (int r = 0; r < rows_per_sg; ++r) {
                        partial_sum[j][r] += reorder_vec_dot_q_sycl::apply(wx[r], a);
                        if constexpr (has_fusion) {
                            partial_gate[j][r] += reorder_vec_dot_q_sycl::apply(wg[r], a);
                        }
                    }
                }
            } else if constexpr (shared_weights) {
                const int ibx = row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                const auto wx = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                if constexpr (has_fusion) {
                    const auto wg = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        // up and gate share the activation, so load it once and apply it twice
                        const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::apply(wx, a);
                        partial_gate[j][0] += reorder_vec_dot_q_sycl::apply(wg, a);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::dot(wx, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            } else {
                const int ibx = row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                    partial_sum[j][0] +=
                        reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                    if constexpr (has_fusion) {
                        partial_gate[j][0] +=
                            reorder_vec_dot_q_sycl()(vgate, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        float row_out[rows_per_sg];
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            float sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum[j][r], std::plus<>());

            if constexpr (has_fusion) {
                const float gate = sycl::reduce_over_group(nd_item.get_sub_group(), partial_gate[j][r], std::plus<>());

                // uniform across the launch; the launcher only instantiates SWIGLU and GEGLU
                sum *= glu_op == GGML_GLU_OP_SWIGLU ? op_silu(gate) : op_gelu(gate);
            }
            row_out[r] = sum;
        }
        if (sg.leader()) {
            float * out_ptr = dst + j * stride_col_dst + row0;
            if constexpr (rows_per_sg == 2) {
                if (row0 + 1 < nrows && ((((uintptr_t) out_ptr) & 7u) == 0)) {
                    *reinterpret_cast<sycl::float2 *>(out_ptr) = sycl::float2(row_out[0], row_out[1]);
                    continue;
                }
            }
#pragma unroll
            for (int r = 0; r < rows_per_sg; ++r) {
                if (row0 + r < nrows) {
                    out_ptr[r] = row_out[r];
                }
            }
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                          const int ncols, const int nrows, const sycl::nd_item<3> & item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;  // Ensuring blocks_per_warp > 0

    assert(blocks_per_warp > 0);

    // partial sum for each thread
    float tmp = 0.0f;

    const block_q_t *  x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row * blocks_per_row + i;  // x block index

        const int iby = i * (qk / QK8_1);          // y block index that aligns with ibx

        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) %
                                          (qi / vdr));  // x block quant index when casting the quants to int

            tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
        }
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_sycl_t vec_dot_q_sycl, int ncols_dst>
static void mul_mat_vec_q_ncols(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int stride_col_y,
        const int stride_col_dst,
        const sycl::nd_item<3> & item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1)
                  + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    // partial sums: one per output column
    float tmp[ncols_dst] = {0.0f};

    const block_q_t  * x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr);
         i < blocks_per_row;
         i += blocks_per_warp) {

        const int ibx = row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);

        // read weight block once, dot against all columns
        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmp[j] += vec_dot_q_sycl(&x[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }

    // reduce within subgroup
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmp[j] += dpct::permute_sub_group_by_xor(
                item_ct1.get_sub_group(), tmp[j], mask);
        }
    }

    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[j * stride_col_dst + row] = tmp[j];
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl, int assert_qk>
static void launch_mul_mat_vec_q(const void * vx, const void * vy, float * dst,
                                 const int ncols, const int nrows, const int ncols_dst,
                                 const int stride_col_y, const int stride_col_dst,
                                 dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % assert_qk == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    const auto launch = [&](auto ncols_tag) {
        constexpr int N = decltype(ncols_tag)::value;
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 if constexpr (N == 1) {
                                     mul_mat_vec_q<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                                         vx, vy, dst, ncols, nrows, item_ct1);
                                 } else {
                                     mul_mat_vec_q_ncols<qk, qi, block_q_t, vdr, vec_dot_q_sycl, N>(
                                         vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                                 }
                             });
        });
    };

    switch (ncols_dst) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("unsupported ncols_dst=%d", ncols_dst);
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);

// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xxs_q8_1(&x[ibx], &y[iby], iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xs_q8_1(&x[ibx], &y[iby], iqs, iq2xs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_s_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_xxs_q8_1(&x[ibx], &y[iby], iqs, iq3xxs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_adapter(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_s_q8_1(&x[ibx], &y[iby], iqs, iq3s_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_s_q8_1(&x[ibx], &y[iby], iqs, iq1s_grid_gpu);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_m_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_m_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_nl_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_nl_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}


template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_xs_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_0 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for MXFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for NVFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q8_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (g_ggml_sycl_mmvq_wide) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q_reorder<reorder_vec_dot_q8_0_wide>(vx, vy, dst, ncols, nrows, nd_item);
                             });
        });
        return;
    }

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst, int rows_per_sg = 1>
static void reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    const size_t num_subgroups = (nrows <= 128) ? 1 : (nrows <= 512 ? 4 : WARP_SIZE);
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>, ncols_dst,
                                                         /*has_fusion=*/ false, rows_per_sg>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q8_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2:
            if (nrows >= 512) {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<2, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<2, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 3:
            if (nrows >= 512) {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<3, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<3, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 4:
            if (nrows >= 512) {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<4, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<4, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 5:
            if (nrows >= 512) {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<5, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<5, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 6:
            if (nrows >= 512) {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<6, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<6, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 7:
            if (nrows >= 512) {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<7, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<7, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 8:
            if (nrows >= 512) {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<8, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<8, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q8_0 reorder multi-col MMVQ", ncols_dst);
    }
}

// MXFP4 reorder GEMV. Only MoE expert slices are reordered (opt_for_reorder_id); these dense entry
// points serve per-expert ggml_sycl_mul_mat calls from multi-token MUL_MAT_ID after that reorder.
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(vx, vy, dst, ncols, nrows,
                                                                                            nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_mxfp4_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for MXFP4 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q8_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q8_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q1_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q2_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q2_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q2_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q2_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q2_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void reorder_mul_mat_vec_q3_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q3_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q3_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q3_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_q4_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q4_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(vx, vy, dst, ncols,
                                                                                            nrows, nd_item);
                            });
    });
}

template <int ncols_dst, int rows_per_sg>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>, ncols_dst,
                                                        /*has_fusion=*/ false, rows_per_sg>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    constexpr int rows_per_sg = ncols_dst >= 3 && ncols_dst <= 8 ? 2 : 1;
    reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<ncols_dst, rows_per_sg>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
}

static void reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2:
            if (nrows >= Q4_K_MMVQ_ROW_PAIR_MIN_NROWS) {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<2, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<2, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 3: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q5_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q5_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(vx, vy, dst, ncols,
                                                                                            nrows, nd_item);
                            });
    });
}

template <int ncols_dst, int rows_per_sg, bool shared_weights>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>, ncols_dst,
                                                        /*has_fusion=*/ false, rows_per_sg, shared_weights>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ggml_sycl_q5_k_mmvq_reuse(ggml_sycl_get_device())) {
        constexpr int rows_per_sg = ncols_dst >= 3 ? 2 : 1;
        reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl<ncols_dst, rows_per_sg, true>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    } else {
        reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl<ncols_dst, 1, false>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    }
}

static void reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q5_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q5_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);


    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst, int rows_per_sg = 1>
static void reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>, ncols_dst,
                                                         /*has_fusion=*/ false, rows_per_sg>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q6_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3:
            if (nrows >= 2048) {
                reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<3, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<3, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 4:
            if (nrows >= 2048) {
                reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<4, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<4, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 5: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q6_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q6_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q6_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_iq2_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xxs_q8_1<QK_K, QI2_XXS/2, block_iq2_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_xs_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xs_q8_1<QK_K, QI2_XS/2, block_iq2_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_s_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_s_q8_1<QK_K, QI2_S/2, block_iq2_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq3_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_xxs_q8_1<QK_K, QI3_XXS/2, block_iq3_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                             const int nrows, dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                  type == GGML_TYPE_IQ2_S);
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<type>>(
                                 vx, vy, dst, ncols, nrows, nd_item);
                         });
    });
}

template <ggml_type type, int ncols_dst>
static void reorder_mul_mat_vec_iq_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                  type == GGML_TYPE_IQ2_S);
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<type>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_iq_q8_1_sycl<type>(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for reordered IQ multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq3_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_s_q8_1<QK_K, QI3_S/2, block_iq3_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq3_s_q8_1_sycl_ncols(const void *    vx,
                                              const void *    vy,
                                              float *         dst,
                                              const int       ncols,
                                              const int       nrows,
                                              const int       stride_col_y,
                                              const int       stride_col_dst,
                                              dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_ncols<QK_K, QI3_S / 2, block_iq3_s, 1, vec_dot_iq3_s_q8_1_moe, ncols_dst>(
                                 vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                         });
    });
}

static void mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols(const void *    vx,
                                                     const void *    vy,
                                                     float *         dst,
                                                     const int       ncols,
                                                     const int       nrows,
                                                     const int       ncols_dst,
                                                     const int       stride_col_y,
                                                     const int       stride_col_dst,
                                                     dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1:
            mul_mat_vec_iq3_s_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);
            break;
        case 2:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 3:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 4:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 5:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 6:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 7:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 8:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("unsupported ncols_dst=%d for IQ3_S multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq1_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_s_q8_1<QK_K, QI1_S, block_iq1_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq1_m_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_m_q8_1<QK_K, QI1_S, block_iq1_m, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq4_nl_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_NL == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_nl_q8_1<QK4_NL, QI4_NL, block_iq4_nl, 2>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq4_xs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_xs_q8_1<QK_K, QI4_XS/4, block_iq4_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq4_xs_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_q_ncols<QK_K, QI4_XS/4, block_iq4_xs,
                                        1,
                                        vec_dot_iq4_xs_q8_1,
                                        ncols_dst>(
                        vx, vy, dst, ncols, nrows,
                        stride_col_y, stride_col_dst, item_ct1);
                });
    });
}

static void mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: mul_mat_vec_iq4_xs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 3: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 4: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 5: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 6: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 7: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 8: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for IQ4_XS multi-col MMVQ", ncols_dst);
    }
}

#ifdef GGML_SYCL_MMVQ_HAS_XMX
// vgate is the gate weight of the fused gate and up kernel, nullptr for a plain mat-vec
template <template <bool> class Traits>
static void ggml_sycl_mul_mat_vec_q_xmx_run(bool            short_rows,
                                            const void *    vx,
                                            const void *    vgate,
                                            const char *    vy,
                                            float *         dst,
                                            int             ne00,
                                            int64_t         nrows,
                                            int64_t         ncols_dst,
                                            int             stride_y_bytes,
                                            int             ldd,
                                            int             glu_op,
                                            dpct::queue_ptr stream) {
    namespace esimd = ggml_sycl_esimd;
    if (vgate) {
        if (short_rows) {
            esimd::xmx_mul_mat_ncols<Traits<true>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                         ldd, glu_op, stream);
        } else {
            esimd::xmx_mul_mat_ncols<Traits<false>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                          ldd, glu_op, stream);
        }
    } else if (short_rows) {
        esimd::xmx_mul_mat_ncols<Traits<true>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0,
                                               stream);
    } else {
        esimd::xmx_mul_mat_ncols<Traits<false>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0,
                                                stream);
    }
}

static bool ggml_sycl_mul_mat_vec_q_xmx_type(ggml_type       type,
                                             bool            short_rows,
                                             const void *    vx,
                                             const void *    vgate,
                                             const char *    vy,
                                             float *         dst,
                                             int             ne00,
                                             int64_t         nrows,
                                             int64_t         ncols_dst,
                                             int             stride_y_bytes,
                                             int             ldd,
                                             int             glu_op,
                                             dpct::queue_ptr stream) {
#    define XMX_RUN(TRAITS)                                                                                       \
        ggml_sycl_mul_mat_vec_q_xmx_run<ggml_sycl_esimd::TRAITS>(short_rows, vx, vgate, vy, dst, ne00, nrows,     \
                                                                 ncols_dst, stride_y_bytes, ldd, glu_op, stream); \
        return true
    switch (type) {
        case GGML_TYPE_Q2_K:
            XMX_RUN(xmx_traits_q2_k);
        case GGML_TYPE_Q3_K:
            XMX_RUN(xmx_traits_q3_k);
        case GGML_TYPE_Q4_K:
            XMX_RUN(xmx_traits_q4_k);
        case GGML_TYPE_Q5_K:
            XMX_RUN(xmx_traits_q5_k);
        case GGML_TYPE_Q6_K:
            XMX_RUN(xmx_traits_q6_k);
        case GGML_TYPE_Q8_0:
            XMX_RUN(xmx_traits_q8_0);
        default:
            return false;
    }
#    undef XMX_RUN
}

// multi-column XMX path for reordered weights, returns false when it does not apply
static bool ggml_sycl_mul_mat_vec_q_xmx(int                 device,
                                        const ggml_tensor * src0,
                                        const ggml_tensor * dst,
                                        const char *        src0_dd_i,
                                        const char *        src1_ddq_i,
                                        float *             dst_dd_i,
                                        int64_t             row_diff,
                                        int64_t             src1_ncols,
                                        int64_t             src1_padded_col_size,
                                        dpct::queue_ptr     stream) {
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (!ggml_sycl_xmx_enabled(device) || !ggml_sycl_xmx_supports_type(src0->type) || !extra ||
        !extra->optimized_feature.reorder) {
        return false;
    }
    if ((src1_ncols <= 4 && row_diff < 512) || row_diff < 256) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q8_0 && src1_ncols <= 4 && src0->ne[0] < 4 * QK_K) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q6_K && src1_ncols <= 4 && row_diff >= 32768) {
        return false;
    }
    if (src1_ncols < ggml_sycl_xmx_min_cols(src0->type) || src1_ncols > g_ggml_sycl_xmx_max_cols) {
        return false;
    }

    const int ne00 = src0->ne[0];
    const int ldd  = dst->ne[0];
    if (!ggml_sycl_esimd::xmx_supported(src0_dd_i, ne00)) {
        return false;
    }

    // rows under 64 bytes use the variant without 2D block loads, it is not built for the wide tile (32/64)
    const bool short_rows = ne00 < 4 * QK_K;
    if (short_rows && src1_ncols > 16) {
        return false;
    }

    const int stride_y_bytes = src1_padded_col_size * sizeof(block_q8_1) / QK8_1;
    // the 2D block loads of the activations need a 64 byte aligned base and a pitch of 16 bytes
    if ((uintptr_t) src1_ddq_i % 64 != 0 || stride_y_bytes % 16 != 0) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0->type, short_rows, src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, ne00,
                                            row_diff, src1_ncols, stride_y_bytes, ldd, 0, stream);
}
#endif // GGML_SYCL_MMVQ_HAS_XMX

bool ggml_sycl_mul_mat_vec_q_glu_xmx(int              device,
                                     enum ggml_type   src0_type,
                                     enum ggml_glu_op glu_op,
                                     const void *     vx,
                                     const void *     vgate,
                                     const void *     vy,
                                     float *          dst,
                                     int              ncols,
                                     int              nrows,
                                     int              ncols_dst,
                                     int              stride_col_y_bytes,
                                     int              stride_col_dst,
                                     dpct::queue_ptr  stream) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (!ggml_sycl_xmx_enabled(device) || !ggml_sycl_xmx_supports_type(src0_type)) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols_dst < ggml_sycl_xmx_min_cols(src0_type) || ncols_dst > g_ggml_sycl_xmx_glu_max_cols) {
        return false;
    }
    if (!ggml_sycl_esimd::xmx_supported(vx, ncols) || !ggml_sycl_esimd::xmx_supported(vgate, ncols) ||
        (uintptr_t) vy % 64 != 0 || stride_col_y_bytes % 16 != 0) {
        return false;
    }
    // rows under 64 bytes use the variant without 2D block loads, it is not built for the wide tiles (32/64)
    const bool short_rows = ncols < 4 * QK_K;
    if (short_rows && ncols_dst > 16) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0_type, short_rows, vx, vgate, (const char *) vy, dst, ncols, nrows,
                                            ncols_dst, stride_col_y_bytes, stride_col_dst, (int) glu_op, stream);
#else
    GGML_UNUSED_VARS(device, src0_type, glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes,
                     stride_col_dst, stream);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
                                const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low,
                                const int64_t row_high, const int64_t src1_ncols, const int64_t src1_padded_col_size,
                                const dpct::queue_ptr & stream) {
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne00     = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (ggml_sycl_mul_mat_vec_q_xmx(ctx.device, src0, dst, src0_dd_i, src1_ddq_i, dst_dd_i, row_diff, src1_ncols,
                                    src1_padded_col_size, stream)) {
        return;
    }
#endif // GGML_SYCL_MMVQ_HAS_XMX

    int id;
    SYCL_CHECK(CHECK_TRY_ERROR(id = get_current_device_id()));
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;
    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into

    const auto * src0_extra = static_cast<const ggml_tensor_extra_gpu *>(dst->src[0]->extra);
    const bool   reordered  = src0_extra && src0_extra->optimized_feature.reorder;

    for (int i = 0; i < src1_ncols; i++) {
        const size_t src1_ddq_i_offset = i * src1_padded_col_size * q8_1_ts / q8_1_bs;
        const char * src1_ddq_i_bs     = src1_ddq_i + src1_ddq_i_offset;
        float *      dst_dd_i_bs       = dst_dd_i + i * dst->ne[0];
        // a reordered iq2 weight (MoE experts): true when it did every column at once
        auto reorder_iq = [&](auto tc) {
            constexpr ggml_type type = decltype(tc)::value;
            if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<type>(src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                                                                     src1_ncols, stride_col_y_bytes, dst->ne[0], stream);
                return true;
            }
            reorder_mul_mat_vec_iq_q8_1_sycl<type>(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
            return false;
        };
        switch (src0->type) {
            case GGML_TYPE_Q4_0:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl\n");
                    mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q4_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q8_0:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl\n");
                    mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q1_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl\n");
                    mul_mat_vec_q1_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl\n");
                    mul_mat_vec_q2_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q2_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl\n");
                    mul_mat_vec_q2_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q3_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q3_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl\n");
                    mul_mat_vec_q3_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl\n");
                    mul_mat_vec_q4_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q5_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl\n");
                    mul_mat_vec_q5_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q6_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q6_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_k_q8_1_sycl\n");
                    mul_mat_vec_q6_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ1_S:
                mul_mat_vec_iq1_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ1_M:
                mul_mat_vec_iq1_m_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_XXS:
                if (reordered) {
                    if (reorder_iq(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{})) {
                        return;
                    }
                } else {
                    mul_mat_vec_iq2_xxs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ2_XS:
                if (reordered) {
                    if (reorder_iq(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{})) {
                        return;
                    }
                } else {
                    mul_mat_vec_iq2_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ2_S:
                if (reordered) {
                    if (reorder_iq(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{})) {
                        return;
                    }
                } else {
                    mul_mat_vec_iq2_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ3_XXS:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    mul_mat_vec_iq3_xxs_q8_1_sycl(
                        src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ3_S:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ3_S multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ3_S>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ3_S MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ3_S>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols ncols=%d\n", (int) src1_ncols);
                    mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_iq3_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ4_NL:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ4_NL multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_NL>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ4_NL MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_NL>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    mul_mat_vec_iq4_nl_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ4_XS:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ4_XS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ4_XS MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_iq4_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_MXFP4:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl\n");
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_NVFP4:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_nvfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            default:
                GGML_ABORT("fatal error: unsupport src0 data type %s\n", ggml_type_name(src0->type));
        }
    }
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddf_i);
    GGML_UNUSED(ctx);
}

// src1_row_stride: 0 for shared src1 (gate/up proj), else per-expert stride (down proj).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q_moe(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const size_t ids_token_stride,
    const sycl::nd_item<3> & item_ct1) {

    const int token_idx  = item_ct1.get_local_id(0);
    const int expert_idx = item_ct1.get_group(1);
    const int32_t * ids_tok = (const int32_t *) ((const char *) ids_dev + (size_t) token_idx * ids_token_stride);
    const int i02        = ids_tok[expert_idx];

    const char * vy = (const char *) vy_base + (size_t) token_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) token_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    if (i02 == -1) { // skipped slot
        if (item_ct1.get_local_id(2) == 0) {
            dst[row] = 0.0f;
        }
        return;
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;

    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    float tmp = 0.0f;

    const block_q_t *  x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);

        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
            tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
        }
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used, const int n_tokens,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride, const size_t ids_token_stride,
    dpct::queue_ptr stream) {
    const int            mmv_y       = (n_tokens <= 2) ? 4 : 2;
    const int            block_num_y = (nrows + mmv_y - 1) / mmv_y;
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims((unsigned) n_tokens, (unsigned) mmv_y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, ids_token_stride, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    int                n_tokens,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             dst_token_stride,
    size_t             src1_row_stride,
    size_t             src1_token_stride,
    size_t             ids_token_stride,
    dpct::queue_ptr    stream) {
    if (!ggml_sycl_mul_mat_vec_q_id_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
            launch_mul_mat_vec_q_moe<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q4_1:
            launch_mul_mat_vec_q_moe<QK4_1, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q5_0:
            launch_mul_mat_vec_q_moe<QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q5_1:
            launch_mul_mat_vec_q_moe<QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q2_0:
            launch_mul_mat_vec_q_moe<QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_moe<QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe<QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_NVFP4:
            launch_mul_mat_vec_q_moe<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_moe<QK_K, QI2_S/2, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe<QK_K, QI3_XXS/2, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe<QK_K, QI3_S/2, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1_adapter>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ1_S:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ1_M:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_vec_q_moe<QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI4_XS/4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        default:
            return false;
    }
}

// Reorder (SoA) MoE expert GEMV: MoE expert/row/lane indexing (from mul_mat_vec_q_moe) with the
// dense-reorder per-block reads (from mul_mat_vec_q_reorder). Each expert slice in vx_base is a
// self-contained SoA, so nblocks = nrows*(ncols/qk) per expert and the constant expert stride holds.
template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_moe_reorder(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const size_t ids_token_stride,
    const sycl::nd_item<3> & item_ct1) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const int token_idx  = item_ct1.get_local_id(0);
    const int expert_idx = item_ct1.get_group(1);
    const int32_t * ids_tok = (const int32_t *) ((const char *) ids_dev + (size_t) token_idx * ids_token_stride);
    const int i02        = ids_tok[expert_idx];

    const char * vy  = (const char *) vy_base + (size_t) token_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) token_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 == -1) { // skipped slot
        if (sg.leader()) {
            dst[row] = 0.0f;
        }
        return;
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;

    constexpr int vdr_mmvq = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0 ?
                            VDR_Q8_0_Q8_1_MMVQ : block_traits::vdr_mmvq;
    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int ibx = row * blocks_per_row + i;

        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);

        const int           iby            = i * block_type::block_to_q8_1_ratio();
        const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
        const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
            } else {
                partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
            }
        }
    }

    float sum = partial_sum;
    if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
        // Keep the accumulation order of the non-reordered MoE kernel.
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            sum += dpct::permute_sub_group_by_xor(sg, sum, mask);
        }
    } else {
        sum = sycl::reduce_over_group(sg, partial_sum, std::plus<>());
    }
    if (sg.leader()) {
        dst[row] = sum;
    }
}

template <int rows_per_sg>
static void mul_mat_vec_q_moe_reorder_q4_k(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const size_t ids_token_stride,
    const sycl::nd_item<3> & item_ct1) {
    using block_type = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const int token_idx  = item_ct1.get_local_id(0);
    const int expert_idx = item_ct1.get_group(1);
    const int32_t * ids_tok = (const int32_t *) ((const char *) ids_dev + (size_t) token_idx * ids_token_stride);
    const int i02        = ids_tok[expert_idx];

    const char * vy  = (const char *) vy_base + (size_t) token_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) token_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);

    const int row0 = (item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1)) * rows_per_sg;
    if (row0 >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 == -1) {
        if (sg.leader()) {
            if constexpr (rows_per_sg == 4) {
                if (row0 + 3 < nrows && (((uintptr_t) (dst + row0) & 15u) == 0)) {
                    *reinterpret_cast<sycl::float4 *>(dst + row0) = sycl::float4(0.0f);
                    return;
                }
            }
            for (int r = 0; r < rows_per_sg; ++r) {
                if (row0 + r < nrows) {
                    dst[row0 + r] = 0.0f;
                }
            }
        }
        return;
    }

    const uint8_t * base           = reinterpret_cast<const uint8_t *>(vx_base) + (size_t) i02 * expert_weight_stride;
    const int       lane           = sg.get_local_linear_id();
    const int       c              = lane >> 2;
    const int       off            = lane & 3;
    const uint32_t  shift16        = (uint32_t) (c & 1) * 16u;
    const int       blocks_per_row = ncols / QK_K;
    const int       nblocks        = nrows * blocks_per_row;

    float partial[rows_per_sg] = {};

    for (int i = 0; i < blocks_per_row; ++i) {
        const int           iby            = i * (QK_K / QK8_1);
        const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
        const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));

        const sycl::int2   u_lo  = reinterpret_cast<const sycl::int2 *>(q8_1_quant_ptr + (2 * c + 0) * QK8_1)[off];
        const sycl::int2   u_hi  = reinterpret_cast<const sycl::int2 *>(q8_1_quant_ptr + (2 * c + 1) * QK8_1)[off];
        const sycl::float2 ds8_e = q8_1_ds_ptr[2 * c + 0].convert<float, sycl::rounding_mode::automatic>();
        const sycl::float2 ds8_o = q8_1_ds_ptr[2 * c + 1].convert<float, sycl::rounding_mode::automatic>();
        const float        d8_e  = ds8_e.x();
        const float        s8_e  = ds8_e.y();
        const float        d8_o  = ds8_o.x();
        const float        s8_o  = ds8_o.y();

        sycl::int2   v_arr[rows_per_sg];
        uint32_t     sc_arr[rows_per_sg];
        sycl::float2 dmf_arr[rows_per_sg];
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            const int row = row0 + r;
            if (row < nrows) {
                const int  ibx       = row * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                v_arr[r]             = reinterpret_cast<const sycl::int2 *>(base + bx_offset.first)[lane];
                const uint32_t * scs = reinterpret_cast<const uint32_t *>(base + d_offset.first);
                sc_arr[r]            = (lane < 3) ? scs[lane] : 0u;
                dmf_arr[r]           = (*reinterpret_cast<const sycl::half2 *>(base + d_offset.second))
                                           .convert<float, sycl::rounding_mode::automatic>();
            }
        }

#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            const int row = row0 + r;
            if (row >= nrows) {
                continue;
            }
            const sycl::int2 v       = v_arr[r];
            const uint32_t   sc_word = sc_arr[r];
            const uint32_t   w0      = sycl::select_from_group(sg, sc_word, 0);
            const uint32_t   w1      = sycl::select_from_group(sg, sc_word, 1);
            const uint32_t   w2      = sycl::select_from_group(sg, sc_word, 2);

            const uint32_t w0h  = w0 >> shift16;
            const uint32_t w1h  = w1 >> shift16;
            const uint32_t w2h  = w2 >> shift16;
            const uint32_t sc16 = (c < 2) ? (w0h & 0x3f3fu) : ((w2h & 0x0f0fu) | ((w0h & 0xc0c0u) >> 2));
            const uint32_t m16  = (c < 2) ? (w1h & 0x3f3fu) : (((w2h >> 4) & 0x0f0fu) | ((w1h & 0xc0c0u) >> 2));

            const float sc_e = (float) (uint8_t) (sc16 & 0xFFu);
            const float sc_o = (float) (uint8_t) (sc16 >> 8);
            const float m_e  = (float) (uint8_t) (m16 & 0xFFu);
            const float m_o  = (float) (uint8_t) (m16 >> 8);

            const sycl::float2 dmf = dmf_arr[r];

            const int dot_lo = dpct::dp4a((v.y() >> 0) & 0x0F0F0F0F, u_lo.y(),
                                          dpct::dp4a((v.x() >> 0) & 0x0F0F0F0F, u_lo.x(), 0));
            const int dot_hi = dpct::dp4a((v.y() >> 4) & 0x0F0F0F0F, u_hi.y(),
                                          dpct::dp4a((v.x() >> 4) & 0x0F0F0F0F, u_hi.x(), 0));

            partial[r] += dmf.x() * (d8_e * ((float) dot_lo * sc_e) + d8_o * ((float) dot_hi * sc_o)) -
                          dmf.y() * 0.25f * (s8_e * m_e + s8_o * m_o);
        }
    }

    float sums[rows_per_sg];
#pragma unroll
    for (int r = 0; r < rows_per_sg; ++r) {
        sums[r] = sycl::reduce_over_group(sg, partial[r], std::plus<>());
    }
    if (sg.leader()) {
        if constexpr (rows_per_sg == 4) {
            if (row0 + 3 < nrows && (((uintptr_t) (dst + row0) & 15u) == 0)) {
                *reinterpret_cast<sycl::float4 *>(dst + row0) = sycl::float4(sums[0], sums[1], sums[2], sums[3]);
                return;
            }
        }
        for (int r = 0; r < rows_per_sg; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = sums[r];
            }
        }
    }
}

void ggml_sycl_build_moe_dedup(
    const int32_t * ids_dev, ggml_sycl_moe_dedup_slot * table,
    int n_experts_used, int n_tokens, size_t ids_token_stride, dpct::queue_ptr stream) {
    const int total = n_experts_used * n_tokens;
    GGML_ASSERT(total > 0 && total <= 64);
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> ids_slm(sycl::range<1>(64), cgh);
        cgh.parallel_for(sycl::nd_range<1>(64, 64), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int tid = (int) item.get_local_id(0);
            int32_t my_id = -1;
            if (tid < total) {
                const int tok  = tid / n_experts_used;
                const int slot = tid % n_experts_used;
                my_id = reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids_dev) + (size_t) tok * ids_token_stride)[slot];
            }
            ids_slm[tid] = my_id;
            sycl::group_barrier(item.get_group());

            uint32_t rank = 0;
            bool is_head = false;
            if (tid < total) {
                if (my_id == -1) {
                    is_head = true;
                } else {
                    for (int j = 0; j < tid; ++j) {
                        if (ids_slm[j] == my_id) {
                            ++rank;
                        }
                    }
                    is_head = (rank & 3u) == 0u;
                }
            }
            const uint32_t out_idx = sycl::exclusive_scan_over_group(item.get_group(), is_head ? 1u : 0u, sycl::plus<uint32_t>());

            if (tid < total) {
                table[tid].expert_id = -1;
                table[tid].count     = 0;
            }
            sycl::group_barrier(item.get_group());

            if (is_head) {
                ggml_sycl_moe_dedup_slot rec = {};
                rec.expert_id = my_id;
                if (my_id == -1) {
                    rec.count   = 1;
                    rec.tok[0]  = (uint8_t) (tid / n_experts_used);
                    rec.slot[0] = (uint8_t) (tid % n_experts_used);
                } else {
                    uint8_t cnt = 0;
                    for (int j = tid; j < total && cnt < 4; ++j) {
                        if (ids_slm[j] == my_id) {
                            rec.tok[cnt]  = (uint8_t) (j / n_experts_used);
                            rec.slot[cnt] = (uint8_t) (j % n_experts_used);
                            ++cnt;
                        }
                    }
                    rec.count = cnt;
                }
                table[out_idx] = rec;
            }
        });
    });
}

template <int rows_per_sg, int M>
__dpct_inline__ static void mul_mat_vec_q_moe_reorder_q4_k_dedup_m(
    const char * __restrict__ base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const ggml_sycl_moe_dedup_slot & slot,
    const int ncols, const int nrows, const int row0,
    const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride,
    const sycl::sub_group & sg) {
    using block_type = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const int      blocks_per_row = ncols / QK_K;
    const int      nblocks        = nrows * blocks_per_row;
    const int      lane           = (int) sg.get_local_linear_id();
    const int      c              = lane >> 2;
    const int      off            = lane & 3;
    const uint32_t shift16        = (uint32_t) (c & 1) * 16u;

    float partial[M][rows_per_sg] = {};

    for (int i = 0; i < blocks_per_row; ++i) {
        const int iby = i * (QK_K / QK8_1);

        sycl::int2   v_arr[rows_per_sg];
        sycl::float2 dmf_arr[rows_per_sg];
        float        sc_e[rows_per_sg], sc_o[rows_per_sg], m_e[rows_per_sg], m_o[rows_per_sg];
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            const int row = row0 + r;
            uint32_t sc_word = 0u;
            if (row < nrows) {
                const int  ibx       = row * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                v_arr[r]             = reinterpret_cast<const sycl::int2 *>(base + bx_offset.first)[lane];
                const uint32_t * scs = reinterpret_cast<const uint32_t *>(base + d_offset.first);
                sc_word              = (lane < 3) ? scs[lane] : 0u;
                dmf_arr[r]           = (*reinterpret_cast<const sycl::half2 *>(base + d_offset.second))
                                           .convert<float, sycl::rounding_mode::automatic>();
            }
            const uint32_t w0   = sycl::select_from_group(sg, sc_word, 0);
            const uint32_t w1   = sycl::select_from_group(sg, sc_word, 1);
            const uint32_t w2   = sycl::select_from_group(sg, sc_word, 2);
            const uint32_t w0h  = w0 >> shift16;
            const uint32_t w1h  = w1 >> shift16;
            const uint32_t w2h  = w2 >> shift16;
            const uint32_t sc16 = (c < 2) ? (w0h & 0x3f3fu) : ((w2h & 0x0f0fu) | ((w0h & 0xc0c0u) >> 2));
            const uint32_t m16  = (c < 2) ? (w1h & 0x3f3fu) : (((w2h >> 4) & 0x0f0fu) | ((w1h & 0xc0c0u) >> 2));
            sc_e[r]             = (float) (uint8_t) (sc16 & 0xFFu);
            sc_o[r]             = (float) (uint8_t) (sc16 >> 8);
            m_e[r]              = (float) (uint8_t) (m16 & 0xFFu);
            m_o[r]              = (float) (uint8_t) (m16 >> 8);
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const char *        vy             = (const char *) vy_base + (size_t) slot.tok[m] * src1_token_stride + (size_t) slot.slot[m] * src1_row_stride;
            const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
            const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));
            const sycl::int2    u_lo           = reinterpret_cast<const sycl::int2 *>(q8_1_quant_ptr + (2 * c + 0) * QK8_1)[off];
            const sycl::int2    u_hi           = reinterpret_cast<const sycl::int2 *>(q8_1_quant_ptr + (2 * c + 1) * QK8_1)[off];
            const sycl::float2  ds8_e          = q8_1_ds_ptr[2 * c + 0].convert<float, sycl::rounding_mode::automatic>();
            const sycl::float2  ds8_o          = q8_1_ds_ptr[2 * c + 1].convert<float, sycl::rounding_mode::automatic>();

#pragma unroll
            for (int r = 0; r < rows_per_sg; ++r) {
                const int row = row0 + r;
                if (row >= nrows) {
                    continue;
                }
                const sycl::int2   v      = v_arr[r];
                const sycl::float2 dmf    = dmf_arr[r];
                const int          dot_lo = dpct::dp4a((v.y() >> 0) & 0x0F0F0F0F, u_lo.y(),
                                                       dpct::dp4a((v.x() >> 0) & 0x0F0F0F0F, u_lo.x(), 0));
                const int          dot_hi = dpct::dp4a((v.y() >> 4) & 0x0F0F0F0F, u_hi.y(),
                                                       dpct::dp4a((v.x() >> 4) & 0x0F0F0F0F, u_hi.x(), 0));

                partial[m][r] += dmf.x() * (ds8_e.x() * ((float) dot_lo * sc_e[r]) + ds8_o.x() * ((float) dot_hi * sc_o[r])) -
                                 dmf.y() * 0.25f * (ds8_e.y() * m_e[r] + ds8_o.y() * m_o[r]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float sums[rows_per_sg];
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            sums[r] = sycl::reduce_over_group(sg, partial[m][r], std::plus<>());
        }
        if (sg.leader()) {
            float * dst = (float *) ((char *) dst_base + (size_t) slot.tok[m] * dst_token_stride + (size_t) slot.slot[m] * dst_row_stride);
            if constexpr (rows_per_sg == 4) {
                if (row0 + 3 < nrows && (((uintptr_t) (dst + row0) & 15u) == 0)) {
                    *reinterpret_cast<sycl::float4 *>(dst + row0) = sycl::float4(sums[0], sums[1], sums[2], sums[3]);
                    continue;
                }
            }
            for (int r = 0; r < rows_per_sg; ++r) {
                if (row0 + r < nrows) {
                    dst[row0 + r] = sums[r];
                }
            }
        }
    }
}

template <int rows_per_sg>
static void mul_mat_vec_q_moe_reorder_q4_k_dedup(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const ggml_sycl_moe_dedup_slot * __restrict__ dedup,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride,
    const sycl::nd_item<3> & item_ct1) {
    const ggml_sycl_moe_dedup_slot slot = dedup[item_ct1.get_group(1)];
    if (slot.count == 0) {
        return;
    }

    const int row0 = (item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1)) * rows_per_sg;
    if (row0 >= nrows) {
        return;
    }
    const auto sg = item_ct1.get_sub_group();

    if (slot.expert_id == -1) {
        if (sg.leader()) {
            for (int m = 0; m < slot.count; ++m) {
                float * dst = (float *) ((char *) dst_base + (size_t) slot.tok[m] * dst_token_stride + (size_t) slot.slot[m] * dst_row_stride);
                for (int r = 0; r < rows_per_sg; ++r) {
                    if (row0 + r < nrows) {
                        dst[row0 + r] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const char * base = (const char *) vx_base + (size_t) slot.expert_id * expert_weight_stride;
    switch (slot.count) {
        case 1:
            mul_mat_vec_q_moe_reorder_q4_k_dedup_m<rows_per_sg, 1>(
                base, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            break;
        case 2:
            mul_mat_vec_q_moe_reorder_q4_k_dedup_m<rows_per_sg, 2>(
                base, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            break;
        case 3:
            if constexpr (rows_per_sg > 2) {
                for (int r = 0; r < rows_per_sg; r += 2) {
                    mul_mat_vec_q_moe_reorder_q4_k_dedup_m<2, 3>(
                        base, vy_base, dst_base, slot, ncols, nrows, row0 + r,
                        dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
                }
            } else {
                mul_mat_vec_q_moe_reorder_q4_k_dedup_m<rows_per_sg, 3>(
                    base, vy_base, dst_base, slot, ncols, nrows, row0,
                    dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            }
            break;
        default:
            if constexpr (rows_per_sg > 2) {
                for (int r = 0; r < rows_per_sg; r += 2) {
                    mul_mat_vec_q_moe_reorder_q4_k_dedup_m<2, 4>(
                        base, vy_base, dst_base, slot, ncols, nrows, row0 + r,
                        dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
                }
            } else {
                mul_mat_vec_q_moe_reorder_q4_k_dedup_m<rows_per_sg, 4>(
                    base, vy_base, dst_base, slot, ncols, nrows, row0,
                    dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            }
            break;
    }
}

template <int rows_per_sg>
static void launch_mul_mat_vec_q_moe_reorder_q4_k(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used, const int n_tokens,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride, const size_t ids_token_stride,
    dpct::queue_ptr stream, const ggml_sycl_moe_dedup_slot * dedup = nullptr) {
    if (dedup != nullptr && n_tokens >= 2 && n_tokens <= MMVQ_MAX_BATCH_SIZE) {
        constexpr int        mmv_y       = 4;
        const int            block_num_y = ceil_div(nrows, mmv_y * rows_per_sg);
        const sycl::range<3> block_nums(1, (unsigned) (n_tokens * n_experts_used), (unsigned) block_num_y);
        const sycl::range<3> block_dims(1, mmv_y, WARP_SIZE);
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_q_moe_reorder_q4_k_dedup<rows_per_sg>(
                        vx_base, vy, dst_base, dedup, ncols, nrows,
                        expert_weight_stride, dst_row_stride, dst_token_stride,
                        src1_row_stride, src1_token_stride, item);
                });
        });
        return;
    }
    const int            mmv_y       = (n_tokens <= 2) ? 4 : (n_tokens <= 16 ? 2 : 1);
    const int            block_num_y = ceil_div(nrows, mmv_y * rows_per_sg);
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims((unsigned) n_tokens, (unsigned) mmv_y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_reorder_q4_k<rows_per_sg>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, ids_token_stride, item);
            });
    });
}

template <typename reorder_vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_reorder(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used, const int n_tokens,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride, const size_t ids_token_stride,
    dpct::queue_ptr stream) {
    const int            mmv_y       = (n_tokens <= 2) ? 4 : 2;
    const int            block_num_y = (nrows + mmv_y - 1) / mmv_y;
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims((unsigned) n_tokens, (unsigned) mmv_y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, ids_token_stride, item);
            });
    });
}

template <int rows_per_sg, int M>
__dpct_inline__ static void mul_mat_vec_q_moe_reorder_iq4_xs_dedup_m(
    const char * __restrict__ base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const ggml_sycl_moe_dedup_slot & slot,
    const int ncols, const int nrows, const int row0,
    const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride,
    const sycl::sub_group & sg) {
    using block_type   = ggml_sycl_reordered::block_q_t<GGML_TYPE_IQ4_XS>;
    using block_traits = typename block_type::traits;

    const int     blocks_per_row              = ncols / QK_K;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * blocks_per_row;
    const int     lane                        = (int) sg.get_local_linear_id();
    const int     iqs                         = block_traits::vdr_mmvq * (lane % block_elements_per_subgroup);
    const int     ib32                        = iqs / 4;
    const int     sg_base_lane                = lane & ~7;

    float partial[M][rows_per_sg] = {};

    for (int i0 = 0; i0 < blocks_per_row; i0 += blocks_per_subgroup) {
        const int  i     = i0 + lane / block_elements_per_subgroup;
        const bool valid = i < blocks_per_row;
        const int  iby   = valid ? (i * block_type::block_to_q8_1_ratio()) : 0;

        float       d8_m[M];
        const int * u0_m[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (valid) {
                const char *        vy             = (const char *) vy_base + (size_t) slot.tok[m] * src1_token_stride + (size_t) slot.slot[m] * src1_row_stride;
                const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
                const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));
                u0_m[m] = reinterpret_cast<const int *>(q8_1_quant_ptr + ib32 * QK8_1);
                d8_m[m] = (float) q8_1_ds_ptr[ib32][0];
            } else {
                u0_m[m] = nullptr;
                d8_m[m] = 0.0f;
            }
        }

#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            const int row = row0 + r;
            const bool row_ok = valid && (row < nrows);
            const int  ibx       = row_ok ? (row * blocks_per_row + i) : 0;
            const auto bx_offset = row_ok ? block_type::get_block_offset(ibx, nblocks) : std::pair<int, int>{ 0, 0 };
            const auto d_offset  = row_ok ? block_type::get_d_offset(nrows, ncols, ibx) : std::pair<int, int>{ 0, 0 };

            uint32_t m0_r = 0, m1_r = 0;
            if (row_ok && (lane & 7) == 0) {
                const uint32_t * meta_u32 = reinterpret_cast<const uint32_t *>(base + d_offset.first);
                m0_r = meta_u32[0];
                m1_r = meta_u32[1];
            }
            const uint32_t m0 = sycl::select_from_group(sg, m0_r, sg_base_lane);
            const uint32_t m1 = sycl::select_from_group(sg, m1_r, sg_base_lane);
            if (!row_ok) {
                continue;
            }
            const int      ls = (int) (((m1 >> (4 * ib32)) & 0xFu) | (((m0 >> (16 + 2 * ib32)) & 3u) << 4));
            const float    d  = (float) sycl::bit_cast<ggml_half>((uint16_t) (m0 & 0xFFFFu)) * (ls - 32);

            const sycl::uint4 q4      = *reinterpret_cast<const sycl::uint4 *>(base + bx_offset.first + sizeof(int) * iqs);
            const uint32_t    q_ar[4] = { q4.x(), q4.y(), q4.z(), q4.w() };

            int acc[M] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v1, v2;
                iq4nl_codes_to_int8_pair(q_ar[j], v1, v2);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const int u_lo = u0_m[m][j];
                    const int u_hi = u0_m[m][j + 4];
                    acc[m] = dpct::dp4a(v2, u_hi, dpct::dp4a(v1, u_lo, acc[m]));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                partial[m][r] += d * d8_m[m] * (float) acc[m];
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float sums[rows_per_sg];
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            sums[r] = sycl::reduce_over_group(sg, partial[m][r], std::plus<>());
        }
        if (sg.leader()) {
            float * dst = (float *) ((char *) dst_base + (size_t) slot.tok[m] * dst_token_stride + (size_t) slot.slot[m] * dst_row_stride);
            if constexpr (rows_per_sg == 2) {
                if (row0 + 1 < nrows && (((uintptr_t) (dst + row0) & 7u) == 0)) {
                    *reinterpret_cast<sycl::float2 *>(dst + row0) = sycl::float2(sums[0], sums[1]);
                    continue;
                }
            }
            for (int r = 0; r < rows_per_sg; ++r) {
                if (row0 + r < nrows) {
                    dst[row0 + r] = sums[r];
                }
            }
        }
    }
}

template <int rows_per_sg>
static void mul_mat_vec_q_moe_reorder_iq4_xs_dedup(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const ggml_sycl_moe_dedup_slot * __restrict__ dedup,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride,
    const sycl::nd_item<3> & item_ct1) {
    const ggml_sycl_moe_dedup_slot slot = dedup[item_ct1.get_group(1)];
    if (slot.count == 0) {
        return;
    }

    const int row0 = (item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1)) * rows_per_sg;
    if (row0 >= nrows) {
        return;
    }
    const auto sg = item_ct1.get_sub_group();

    if (slot.expert_id == -1) {
        if (sg.leader()) {
            for (int m = 0; m < slot.count; ++m) {
                float * dst = (float *) ((char *) dst_base + (size_t) slot.tok[m] * dst_token_stride + (size_t) slot.slot[m] * dst_row_stride);
                for (int r = 0; r < rows_per_sg; ++r) {
                    if (row0 + r < nrows) {
                        dst[row0 + r] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const char * base = (const char *) vx_base + (size_t) slot.expert_id * expert_weight_stride;
    switch (slot.count) {
        case 1:
            mul_mat_vec_q_moe_reorder_iq4_xs_dedup_m<rows_per_sg, 1>(
                base, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            break;
        case 2:
            mul_mat_vec_q_moe_reorder_iq4_xs_dedup_m<rows_per_sg, 2>(
                base, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            break;
        case 3:
            mul_mat_vec_q_moe_reorder_iq4_xs_dedup_m<rows_per_sg, 3>(
                base, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            break;
        default:
            mul_mat_vec_q_moe_reorder_iq4_xs_dedup_m<rows_per_sg, 4>(
                base, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, sg);
            break;
    }
}

bool ggml_sycl_mul_mat_vec_q_id_reorder(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    int                n_tokens,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             dst_token_stride,
    size_t             src1_row_stride,
    size_t             src1_token_stride,
    size_t             ids_token_stride,
    dpct::queue_ptr    stream,
    const ggml_sycl_moe_dedup_slot * dedup) {
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_XXS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_S>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XXS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_S>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            if (dedup != nullptr && n_tokens >= 2 && n_tokens <= MMVQ_MAX_BATCH_SIZE &&
                (((uintptr_t) vx_base | expert_weight_stride) & 15u) == 0) {
                constexpr int        rows_per_sg = 2;
                constexpr int        mmv_y       = 4;
                const int            block_num_y = ceil_div(nrows, mmv_y * rows_per_sg);
                const sycl::range<3> block_nums(1, (unsigned) (n_tokens * n_experts_used), (unsigned) block_num_y);
                const sycl::range<3> block_dims(1, mmv_y, WARP_SIZE);
                stream->submit([&](sycl::handler & cgh) {
                    cgh.parallel_for(
                        sycl::nd_range<3>(block_nums * block_dims, block_dims),
                        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                            mul_mat_vec_q_moe_reorder_iq4_xs_dedup<rows_per_sg>(
                                vx_base, vy, dst_base, dedup, ncols, nrows,
                                expert_weight_stride, dst_row_stride, dst_token_stride,
                                src1_row_stride, src1_token_stride, item);
                        });
                });
                return true;
            }
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_XS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q4_K:
            if ((((uintptr_t) vx_base) & 3u) == 0 && (expert_weight_stride & 3u) == 0) {
                if (n_tokens == 1) {
                    launch_mul_mat_vec_q_moe_reorder_q4_k<2>(
                        vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                        expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream, dedup);
                } else {
                    launch_mul_mat_vec_q_moe_reorder_q4_k<4>(
                        vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                        expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream, dedup);
                }
            } else {
                launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(
                    vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                    expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            }
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        default:
            return false;
    }
}

template <typename reorder_vec_dot_q_sycl, int rows_per_sg = 1>
static void mul_mat_vec_q_id_glu_reorder(
    const void * __restrict__ vx_gate_base, const void * __restrict__ vx_up_base,
    const void * __restrict__ vy_base, float * __restrict__ dst_base,
    const int32_t * __restrict__ ids_dev, const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const size_t ids_token_stride,
    const ggml_glu_op glu_op, const sycl::nd_item<3> & item_ct1) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const int token_idx  = item_ct1.get_local_id(0);
    const int expert_idx = item_ct1.get_group(1);
    const int32_t * ids_tok = (const int32_t *) ((const char *) ids_dev + (size_t) token_idx * ids_token_stride);
    const int i02        = ids_tok[expert_idx];

    const char * vy  = (const char *) vy_base + (size_t) token_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) token_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);

    const int row0 = (item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1)) * rows_per_sg;
    if (row0 >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 == -1) {
        if (sg.leader()) {
            if constexpr (rows_per_sg == 2) {
                if (row0 + 1 < nrows && (((uintptr_t) (dst + row0) & 7u) == 0)) {
                    *reinterpret_cast<sycl::float2 *>(dst + row0) = sycl::float2(0.0f);
                    return;
                }
            }
            for (int r = 0; r < rows_per_sg; ++r) {
                if (row0 + r < nrows) {
                    dst[row0 + r] = 0.0f;
                }
            }
        }
        return;
    }

    const char * vx_g = (const char *) vx_gate_base + (size_t) i02 * expert_weight_stride;
    const char * vx_u = (const char *) vx_up_base   + (size_t) i02 * expert_weight_stride;

    constexpr int vdr_mmvq = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0 ?
                            VDR_Q8_0_Q8_1_MMVQ : block_traits::vdr_mmvq;
    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum_g[rows_per_sg] = {};
    float partial_sum_u[rows_per_sg] = {};
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int           iby            = i * block_type::block_to_q8_1_ratio();
        const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
        const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_IQ4_XS && rows_per_sg > 1) {
                const int        lane         = (int) sg.get_local_linear_id();
                const int        sg_base_lane = lane & ~7;
                const int        ib32         = iqs / 4;
                const sycl::int4 u0           = reinterpret_cast<const sycl::int4 *>(q8_1_quant_ptr + ib32 * QK8_1)[0];
                const sycl::int4 u1           = reinterpret_cast<const sycl::int4 *>(q8_1_quant_ptr + ib32 * QK8_1)[1];
                const float      d8           = (float) q8_1_ds_ptr[ib32][0];
#pragma unroll
                for (int r = 0; r < rows_per_sg; ++r) {
                    const int row = row0 + r;
                    if (row < nrows) {
                        const int  ibx       = row * blocks_per_row + i;
                        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);

                        uint32_t m0_r = 0, m1_r = 0;
                        if ((lane & 7) == 0) {
                            const uint32_t * meta_u32 = reinterpret_cast<const uint32_t *>(vx_g + d_offset.first);
                            m0_r = meta_u32[0];
                            m1_r = meta_u32[1];
                        }
                        const uint32_t m0g = sycl::select_from_group(sg, m0_r, sg_base_lane);
                        const uint32_t m1g = sycl::select_from_group(sg, m1_r, sg_base_lane);
                        const int      lsg = (int) (((m1g >> (4 * ib32)) & 0xFu) | (((m0g >> (16 + 2 * ib32)) & 3u) << 4));
                        const float    dg  = (float) sycl::bit_cast<ggml_half>((uint16_t) (m0g & 0xFFFFu)) * (lsg - 32);

                        const sycl::uint4 qg4 = *reinterpret_cast<const sycl::uint4 *>(vx_g + bx_offset.first + sizeof(int) * iqs);
                        const uint32_t qg_arr[4] = { qg4.x(), qg4.y(), qg4.z(), qg4.w() };
                        int sg_acc = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int vg1, vg2;
                            iq4nl_codes_to_int8_pair(qg_arr[j], vg1, vg2);
                            sg_acc = dpct::dp4a(vg2, u1[j], dpct::dp4a(vg1, u0[j], sg_acc));
                        }
                        partial_sum_g[r] += dg * d8 * sg_acc;

                        if ((lane & 7) == 0) {
                            const uint32_t * meta_u32 = reinterpret_cast<const uint32_t *>(vx_u + d_offset.first);
                            m0_r = meta_u32[0];
                            m1_r = meta_u32[1];
                        }
                        const uint32_t m0u = sycl::select_from_group(sg, m0_r, sg_base_lane);
                        const uint32_t m1u = sycl::select_from_group(sg, m1_r, sg_base_lane);
                        const int      lsu = (int) (((m1u >> (4 * ib32)) & 0xFu) | (((m0u >> (16 + 2 * ib32)) & 3u) << 4));
                        const float    du  = (float) sycl::bit_cast<ggml_half>((uint16_t) (m0u & 0xFFFFu)) * (lsu - 32);

                        const sycl::uint4 qu4 = *reinterpret_cast<const sycl::uint4 *>(vx_u + bx_offset.first + sizeof(int) * iqs);
                        const uint32_t qu_arr[4] = { qu4.x(), qu4.y(), qu4.z(), qu4.w() };
                        int su_acc = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int vu1, vu2;
                            iq4nl_codes_to_int8_pair(qu_arr[j], vu1, vu2);
                            su_acc = dpct::dp4a(vu2, u1[j], dpct::dp4a(vu1, u0[j], su_acc));
                        }
                        partial_sum_u[r] += du * d8 * su_acc;
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < rows_per_sg; ++r) {
                    const int row = row0 + r;
                    if (row < nrows) {
                        const int  ibx       = row * blocks_per_row + i;
                        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                        if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                            partial_sum_g[r] += reorder_vec_dot_q_sycl()(vx_g, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                            partial_sum_u[r] += reorder_vec_dot_q_sycl()(vx_u, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                        } else {
                            partial_sum_g[r] += reorder_vec_dot_q_sycl()(vx_g, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                            partial_sum_u[r] += reorder_vec_dot_q_sycl()(vx_u, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                        }
                    }
                }
            }
        }
    }

    float act_out[rows_per_sg];
#pragma unroll
    for (int r = 0; r < rows_per_sg; ++r) {
        float sum_g = partial_sum_g[r];
        float sum_u = partial_sum_u[r];
        if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
            for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
                sum_g += dpct::permute_sub_group_by_xor(sg, sum_g, mask);
                sum_u += dpct::permute_sub_group_by_xor(sg, sum_u, mask);
            }
        } else {
            sum_g = sycl::reduce_over_group(sg, partial_sum_g[r], std::plus<>());
            sum_u = sycl::reduce_over_group(sg, partial_sum_u[r], std::plus<>());
        }
        const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(sum_g) : op_gelu(sum_g);
        act_out[r]       = gate * sum_u;
    }
    if (sg.leader()) {
        if constexpr (rows_per_sg == 2) {
            if (row0 + 1 < nrows && (((uintptr_t) (dst + row0) & 7u) == 0)) {
                *reinterpret_cast<sycl::float2 *>(dst + row0) = sycl::float2(act_out[0], act_out[1]);
                return;
            }
        }
        for (int r = 0; r < rows_per_sg; ++r) {
            if (row0 + r < nrows) {
                dst[row0 + r] = act_out[r];
            }
        }
    }
}

template <int rows_per_sg, int M>
__dpct_inline__ static void mul_mat_vec_q_id_glu_reorder_iq4xs_dedup_m(
    const char * __restrict__ vx_g, const char * __restrict__ vx_u,
    const void * __restrict__ vy_base, float * __restrict__ dst_base,
    const ggml_sycl_moe_dedup_slot & slot, const int ncols, const int nrows, const int row0,
    const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride,
    const ggml_glu_op glu_op, const sycl::sub_group & sg) {
    using block_type   = ggml_sycl_reordered::block_q_t<GGML_TYPE_IQ4_XS>;
    using block_traits = typename block_type::traits;

    constexpr int SG                          = 16;
    const int     blocks_per_row              = ncols / QK_K;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * SG, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * blocks_per_row;
    const int     lane                        = (int) sg.get_local_linear_id();
    const int     iqs                         = block_traits::vdr_mmvq * (lane % block_elements_per_subgroup);
    const int     ib32                        = iqs / 4;
    const int     sg_base_lane                = lane & ~7;

    float partial_sum_g[M][rows_per_sg] = {};
    float partial_sum_u[M][rows_per_sg] = {};

    for (int i0 = 0; i0 < blocks_per_row; i0 += blocks_per_subgroup) {
        const int  i     = i0 + lane / block_elements_per_subgroup;
        const bool valid = i < blocks_per_row;
        const int  iby   = valid ? (i * block_type::block_to_q8_1_ratio()) : 0;

        float      d8_m[M];
        sycl::int4 u0_m[M];
        sycl::int4 u1_m[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (valid) {
                const char *        vy             = (const char *) vy_base + (size_t) slot.tok[m] * src1_token_stride + (size_t) slot.slot[m] * src1_row_stride;
                const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
                const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));
                const sycl::int4 *  u_ptr          = reinterpret_cast<const sycl::int4 *>(q8_1_quant_ptr + ib32 * QK8_1);
                u0_m[m] = u_ptr[0];
                u1_m[m] = u_ptr[1];
                d8_m[m] = (float) q8_1_ds_ptr[ib32][0];
            } else {
                u0_m[m] = sycl::int4(0);
                u1_m[m] = sycl::int4(0);
                d8_m[m] = 0.0f;
            }
        }

#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            const int row = row0 + r;
            const bool row_ok = valid && (row < nrows);
            const int  ibx       = row_ok ? (row * blocks_per_row + i) : 0;
            const auto bx_offset = row_ok ? block_type::get_block_offset(ibx, nblocks) : std::pair<int, int>{ 0, 0 };
            const auto d_offset  = row_ok ? block_type::get_d_offset(nrows, ncols, ibx) : std::pair<int, int>{ 0, 0 };

            uint64_t mg_r = 0;
            if (row_ok && (lane & 7) == 0) {
                mg_r = *reinterpret_cast<const uint64_t *>(vx_g + d_offset.first);
            }
            const uint64_t mg = sycl::select_from_group(sg, mg_r, sg_base_lane);

            uint64_t mu_r = 0;
            if (row_ok && (lane & 7) == 0) {
                mu_r = *reinterpret_cast<const uint64_t *>(vx_u + d_offset.first);
            }
            const uint64_t mu = sycl::select_from_group(sg, mu_r, sg_base_lane);

            if (!row_ok) {
                continue;
            }

            {
                const int      lsg = (int) (((mg >> (32 + 4 * ib32)) & 0xFu) | (((mg >> (16 + 2 * ib32)) & 3u) << 4));
                const float    dg  = (float) sycl::bit_cast<ggml_half>((uint16_t) (mg & 0xFFFFu)) * (lsg - 32);

                const sycl::uint4 qg4      = *reinterpret_cast<const sycl::uint4 *>(vx_g + bx_offset.first + sizeof(int) * iqs);
                const uint32_t    qg[4]    = { qg4.x(), qg4.y(), qg4.z(), qg4.w() };
                int               sg_acc[M] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int vg1, vg2;
                    iq4nl_codes_to_int8_pair(qg[j], vg1, vg2);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        sg_acc[m] = dpct::dp4a(vg2, u1_m[m][j], dpct::dp4a(vg1, u0_m[m][j], sg_acc[m]));
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    partial_sum_g[m][r] += dg * d8_m[m] * (float) sg_acc[m];
                }
            }

            {
                const int      lsu = (int) (((mu >> (32 + 4 * ib32)) & 0xFu) | (((mu >> (16 + 2 * ib32)) & 3u) << 4));
                const float    du  = (float) sycl::bit_cast<ggml_half>((uint16_t) (mu & 0xFFFFu)) * (lsu - 32);

                const sycl::uint4 qu4      = *reinterpret_cast<const sycl::uint4 *>(vx_u + bx_offset.first + sizeof(int) * iqs);
                const uint32_t    qu[4]    = { qu4.x(), qu4.y(), qu4.z(), qu4.w() };
                int               su_acc[M] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int vu1, vu2;
                    iq4nl_codes_to_int8_pair(qu[j], vu1, vu2);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        su_acc[m] = dpct::dp4a(vu2, u1_m[m][j], dpct::dp4a(vu1, u0_m[m][j], su_acc[m]));
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    partial_sum_u[m][r] += du * d8_m[m] * (float) su_acc[m];
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float act_out[rows_per_sg];
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            const float sum_g = sycl::reduce_over_group(sg, partial_sum_g[m][r], std::plus<>());
            const float sum_u = sycl::reduce_over_group(sg, partial_sum_u[m][r], std::plus<>());
            const float gate  = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(sum_g) : op_gelu(sum_g);
            act_out[r]        = gate * sum_u;
        }
        if (sg.leader()) {
            float * dst = (float *) ((char *) dst_base + (size_t) slot.tok[m] * dst_token_stride + (size_t) slot.slot[m] * dst_row_stride);
            if constexpr (rows_per_sg == 2) {
                if (row0 + 1 < nrows && (((uintptr_t) (dst + row0) & 7u) == 0)) {
                    *reinterpret_cast<sycl::float2 *>(dst + row0) = sycl::float2(act_out[0], act_out[1]);
                    continue;
                }
            }
            for (int r = 0; r < rows_per_sg; ++r) {
                if (row0 + r < nrows) {
                    dst[row0 + r] = act_out[r];
                }
            }
        }
    }
}

template <int rows_per_sg>
static void mul_mat_vec_q_id_glu_reorder_iq4xs_dedup(
    const void * __restrict__ vx_gate_base, const void * __restrict__ vx_up_base,
    const void * __restrict__ vy_base, float * __restrict__ dst_base,
    const ggml_sycl_moe_dedup_slot * __restrict__ dedup, const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const ggml_glu_op glu_op,
    const sycl::nd_item<3> & item_ct1) {
    const ggml_sycl_moe_dedup_slot slot = dedup[item_ct1.get_group(1)];
    if (slot.count == 0) {
        return;
    }

    const int row0 = (item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1)) * rows_per_sg;
    if (row0 >= nrows) {
        return;
    }
    const auto sg = item_ct1.get_sub_group();

    if (slot.expert_id == -1) {
        if (sg.leader()) {
            for (int m = 0; m < slot.count; ++m) {
                float * dst = (float *) ((char *) dst_base + (size_t) slot.tok[m] * dst_token_stride + (size_t) slot.slot[m] * dst_row_stride);
                if constexpr (rows_per_sg == 2) {
                    if (row0 + 1 < nrows && (((uintptr_t) (dst + row0) & 7u) == 0)) {
                        *reinterpret_cast<sycl::float2 *>(dst + row0) = sycl::float2(0.0f);
                        continue;
                    }
                }
                for (int r = 0; r < rows_per_sg; ++r) {
                    if (row0 + r < nrows) {
                        dst[row0 + r] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const char * vx_g = (const char *) vx_gate_base + (size_t) slot.expert_id * expert_weight_stride;
    const char * vx_u = (const char *) vx_up_base   + (size_t) slot.expert_id * expert_weight_stride;
    switch (slot.count) {
        case 1:
            mul_mat_vec_q_id_glu_reorder_iq4xs_dedup_m<rows_per_sg, 1>(
                vx_g, vx_u, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, glu_op, sg);
            break;
        case 2:
            mul_mat_vec_q_id_glu_reorder_iq4xs_dedup_m<rows_per_sg, 2>(
                vx_g, vx_u, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, glu_op, sg);
            break;
        case 3:
            mul_mat_vec_q_id_glu_reorder_iq4xs_dedup_m<rows_per_sg, 3>(
                vx_g, vx_u, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, glu_op, sg);
            break;
        default:
            mul_mat_vec_q_id_glu_reorder_iq4xs_dedup_m<rows_per_sg, 4>(
                vx_g, vx_u, vy_base, dst_base, slot, ncols, nrows, row0,
                dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, glu_op, sg);
            break;
    }
}

template <typename reorder_vec_dot_q_sycl, int rows_per_sg = 1>
static void launch_mul_mat_vec_q_id_glu_reorder(
    const void * vx_gate, const void * vx_up, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used, const int n_tokens,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride, const size_t ids_token_stride,
    const ggml_glu_op glu_op, dpct::queue_ptr stream, const ggml_sycl_moe_dedup_slot * dedup = nullptr) {
    if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_IQ4_XS && rows_per_sg == 2) {
        if (dedup != nullptr && n_tokens >= 2 && n_tokens <= MMVQ_MAX_BATCH_SIZE &&
            n_tokens * n_experts_used <= 64) {
            constexpr int        SG          = 16;
            constexpr int        mmv_y       = 4;
            const int            block_num_y = ceil_div(nrows, mmv_y * rows_per_sg);
            const sycl::range<3> block_nums(1, (unsigned) (n_tokens * n_experts_used), (unsigned) block_num_y);
            const sycl::range<3> block_dims(1, mmv_y, SG);
            stream->submit([&](sycl::handler & cgh) {
                cgh.parallel_for(
                    sycl::nd_range<3>(block_nums * block_dims, block_dims),
                    [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(SG)]] {
                        mul_mat_vec_q_id_glu_reorder_iq4xs_dedup<rows_per_sg>(
                            vx_gate, vx_up, vy, dst_base, dedup, ncols, nrows,
                            expert_weight_stride, dst_row_stride, dst_token_stride,
                            src1_row_stride, src1_token_stride, glu_op, item);
                    });
            });
            return;
        }
    }
    const int            mmv_y       = (n_tokens <= 2) ? 4 : (n_tokens <= 16 ? 2 : 1);
    const int            block_num_y = ceil_div(nrows, mmv_y * rows_per_sg);
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims((unsigned) n_tokens, (unsigned) mmv_y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl, rows_per_sg>(
                    vx_gate, vx_up, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, ids_token_stride, glu_op, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_glu_reorder(
    enum ggml_type     src0_type,
    enum ggml_glu_op   glu_op,
    const void *       vx_gate,
    const void *       vx_up,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    int                n_tokens,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             dst_token_stride,
    size_t             src1_row_stride,
    size_t             src1_token_stride,
    size_t             ids_token_stride,
    dpct::queue_ptr    stream,
    const ggml_sycl_moe_dedup_slot * dedup) {
    if ((glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) ||
        !ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_XXS>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_S>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XXS>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XS>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_S>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_XS>, 2>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream, dedup);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_id_glu_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(
                vx_gate, vx_up, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, glu_op, stream);
            return true;
        default:
            return false;
    }
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst, int rows_per_sg>
static void launch_mul_mat_vec_q_reorder_glu_impl(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;

    const int            block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl, ncols_dst, /*has_fusion=*/ true,
                                                        rows_per_sg>(
                                 vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op,
                                 nd_item);
                         });
    });
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst>
static void launch_mul_mat_vec_q_reorder_glu(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    // q4_K pairs rows for 3..4 columns, q5_K for 3..5
    constexpr int row_pair_max = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q5_K ? 5 : 4;
    constexpr int rows_per_sg =
        reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value && ncols_dst >= 3 &&
                ncols_dst <= row_pair_max
            ? 2
            : 1;
    launch_mul_mat_vec_q_reorder_glu_impl<reorder_vec_dot_q_sycl, ncols_dst, rows_per_sg>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
}

// ---------------------------------------------------------------------------
// Fused dense-FFN GEMV + GLU over the standard (non-reorder) weight layout.
//
// Unlike the reorder variant below, the two weights may carry different block
// types (e.g. an unsloth UD mix with an iq4_xs gate and a q5_K up), as long as
// both quantize in QK_K-sized super-blocks so that one q8_1 activation
// quantization serves both dots. Per-operand accumulation order matches
// mul_mat_vec_q exactly, so results are bit-identical to running the three
// nodes separately.
// ---------------------------------------------------------------------------
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int ncols_dst>
static void mul_mat_vec_q_glu(const void * __restrict__ vxg, const void * __restrict__ vxu,
                              const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                              const int nrows, const int stride_col_y, const int stride_col_dst,
                              const ggml_glu_op glu_op, const sycl::nd_item<3> & item_ct1) {
    static_assert(QK_K % QK8_1 == 0);
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }
    const int     blocks_per_row  = ncols / QK_K;
    constexpr int blocks_per_warp_g = (vdr_g * WARP_SIZE + qi_g - 1) / qi_g;
    constexpr int blocks_per_warp_u = (vdr_u * WARP_SIZE + qi_u - 1) / qi_u;
    // one partial sum per output column, per operand
    float tmpg[ncols_dst] = {0.0f};
    float tmpu[ncols_dst] = {0.0f};
    const block_g_t  * xg = (const block_g_t *) vxg;
    const block_u_t  * xu = (const block_u_t *) vxu;
    const block_q8_1 * y  = (const block_q8_1 *) vy;
    for (int i = item_ct1.get_local_id(2) / (qi_g / vdr_g); i < blocks_per_row; i += blocks_per_warp_g) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (QK_K / QK8_1);
        for (size_t elem = 0; elem < qi_g / vdr_g; elem += WARP_SIZE) {
            const int iqs = elem + vdr_g * (item_ct1.get_local_id(2) % (qi_g / vdr_g));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmpg[j] += vec_dot_g(&xg[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }
    for (int i = item_ct1.get_local_id(2) / (qi_u / vdr_u); i < blocks_per_row; i += blocks_per_warp_u) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (QK_K / QK8_1);
        for (size_t elem = 0; elem < qi_u / vdr_u; elem += WARP_SIZE) {
            const int iqs = elem + vdr_u * (item_ct1.get_local_id(2) % (qi_u / vdr_u));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmpu[j] += vec_dot_u(&xu[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }
    // sum up partial sums and write back the activated product
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmpg[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpg[j], mask);
            tmpu[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpu[j], mask);
        }
    }
    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            // uniform across the launch; the dispatcher only accepts SWIGLU and GEGLU
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(tmpg[j]) : op_gelu(tmpg[j]);
            dst[j * stride_col_dst + row] = gate * tmpu[j];
        }
    }
}

template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int ncols_dst>
static void launch_mul_mat_vec_q_glu(const void * vxg, const void * vxu, const void * vy, float * dst,
                                     const int ncols, const int nrows, const int stride_col_y,
                                     const int stride_col_dst, const ggml_glu_op glu_op,
                                     dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                               qi_u, block_u_t, vdr_u, vec_dot_u, ncols_dst>(
                                 vxg, vxu, vy, dst, ncols, nrows, stride_col_y, stride_col_dst,
                                 glu_op, nd_item);
                         });
    });
}

// Dispatch the plain-layout fused GLU GEMV over the activation batch: ncols_dst
// selects the kernel's per-column template parameter. Returns false when the
// batch exceeds the instantiated range; the caller falls back to unfused nodes.
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u>
static bool dispatch_mul_mat_vec_q_glu_plain(const void * vgate, const void * vup, const void * vy,
                                             float * dst, const int ncols, const int nrows,
                                             const int stride_col_y, const int stride_col_dst,
                                             const ggml_glu_op glu_op, dpct::queue_ptr stream,
                                             const int ncols_dst) {
    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 1>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 2:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 2>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 3:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 3>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 4:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 4>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 5:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 5>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 6:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 6>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 7:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 7>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 8:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 8>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        default:
            return false;
    }
}

// Fused dense-FFN GEMV + GLU for weight pairs the reorder kernel does not cover.
// vgate/vup must be in the standard block layout; vy must be quantized with plain
// quantize_q8_1 (padded rows). stride_col_y is in block_q8_1 units.
// Returns false if the type pair or batch is unhandled; caller should fall back.
bool ggml_sycl_mul_mat_vec_q_glu_plain(enum ggml_type gate_type, enum ggml_type up_type,
                                       enum ggml_glu_op glu_op, const void * vgate, const void * vup,
                                       const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                       int stride_col_y, int stride_col_dst, dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols % QK_K != 0) {
        return false;
    }
    if (gate_type == GGML_TYPE_Q5_K && up_type == GGML_TYPE_Q5_K) {
        return dispatch_mul_mat_vec_q_glu_plain<QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1,
                                                QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_IQ4_XS && up_type == GGML_TYPE_IQ4_XS) {
        return dispatch_mul_mat_vec_q_glu_plain<QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1,
                                                QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_IQ4_XS && up_type == GGML_TYPE_Q5_K) {
        return dispatch_mul_mat_vec_q_glu_plain<QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1,
                                                QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_Q5_K && up_type == GGML_TYPE_IQ4_XS) {
        return dispatch_mul_mat_vec_q_glu_plain<QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1,
                                                QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    return false;
}

template <ggml_type type, int... Ns>
static bool mul_mat_vec_q_glu_reorder_ncols(enum ggml_glu_op glu_op, const void * vx, const void * vgate,
                                            const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                            int stride_col_y_bytes, int stride_col_dst, dpct::queue_ptr stream) {
    using vec_dot = reorder_vec_dot_q_sycl<type>;

    auto launch = [&](auto I) -> bool {
        constexpr int n = decltype(I)::value;
        if (ncols_dst != n) {
            return false;
        }
        if constexpr (type == GGML_TYPE_Q4_K && n == 2) {
            if (nrows >= Q4_K_MMVQ_ROW_PAIR_MIN_NROWS) {
                launch_mul_mat_vec_q_reorder_glu_impl<vec_dot, 2, 2>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
                return true;
            }
        }
        launch_mul_mat_vec_q_reorder_glu<vec_dot, n>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                     stride_col_dst, glu_op, stream);
        return true;
    };

    // unary fold over launch
    return (launch(std::integral_constant<int, Ns>{}) || ...);
}

bool ggml_sycl_mul_mat_vec_q_glu_reorder(enum ggml_type src0_type, enum ggml_glu_op glu_op, const void * vx,
                                         const void * vgate, const void * vy, float * dst, int ncols, int nrows,
                                         int ncols_dst, int stride_col_y_bytes, int stride_col_dst,
                                         dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    switch (src0_type) {
        case GGML_TYPE_Q4_K:
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q4_K, 1, 2, 3, 4, 5, 6, 7, 8>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        case GGML_TYPE_Q5_K:
            // fusion declines q5_K past 5 columns
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q5_K, 1, 2, 3, 4, 5>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        default:
            return false;
    }
}
