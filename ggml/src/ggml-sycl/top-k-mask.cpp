#include "top-k-mask.hpp"
#include "ggml-impl.h"

#include <algorithm>
#include <type_traits>
#include <cmath>
#include <cstdint>

static constexpr int SYCL_TOP_K_MASK_BLOCK_SIZE = 512;

// one work-group per row: fill row with -inf, then copy mask cells for live picks and extra cells
template <typename T>
static void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec,
        const sycl::nd_item<1> & item) {
    const int64_t ir         = item.get_group(0);
    const int64_t tid        = item.get_local_id(0);
    const int64_t block_size = item.get_local_range(0);

    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1 * ne2);

    const T       * mask_row  = mask  + (i1 % m1) * sm1 + (i2 % m2) * sm2 + (i3 % m3) * sm3;
    T             * dst_row   = dst   + i1 * sd1 + i2 * sd2 + i3 * sd3;
    const int32_t * top_k_row = top_k + i1 * sk1 + i2 * sk2 + i3 * sk3;

    const T ninf = static_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = 16 / sizeof(T);
        using vec_t = sycl::vec<T, nv>;
        const vec_t fill_vec(ninf);
        vec_t * dst_row_vec = reinterpret_cast<vec_t *>(dst_row);
        for (int64_t i = tid; i < n_kv / nv; i += block_size) {
            dst_row_vec[i] = fill_vec;
        }
    } else {
        for (int64_t i = tid; i < n_kv; i += block_size) {
            dst_row[i] = ninf;
        }
    }

    sycl::group_barrier(item.get_group());

    // one work-item per pick or extra cell; cells kept twice get the same value
    for (int64_t i = tid; i < n_top + n_extra; i += block_size) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv   = mask->ne[0];
    const int64_t n_rows = ggml_nrows(dst);
    if (n_rows == 0) {
        return;
    }

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores require every dst row to be aligned
    const bool vec = (n_kv * sizeof(T)) % 16 == 0 &&
        dst->nb[1] % 16 == 0 && dst->nb[2] % 16 == 0 && dst->nb[3] % 16 == 0 &&
        reinterpret_cast<uintptr_t>(dst->data) % 16 == 0;

    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const T       * mask_d   = static_cast<const T *>(mask->data);
    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);

    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t m1  = mask->ne[1];
    const int64_t m2  = mask->ne[2];
    const int64_t m3  = mask->ne[3];

    const int64_t sm1 = mask->nb[1] / sizeof(T);
    const int64_t sm2 = mask->nb[2] / sizeof(T);
    const int64_t sm3 = mask->nb[3] / sizeof(T);
    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score ? score->nb[0] / sf : 0;
    const int64_t ss1 = score ? score->nb[1] / sf : 0;
    const int64_t ss2 = score ? score->nb[2] / sf : 0;
    const int64_t ss3 = score ? score->nb[3] / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra ? extra->nb[0] / si : 0;
    const int64_t se1 = extra ? extra->nb[1] / si : 0;
    const int64_t se2 = extra ? extra->nb[2] / si : 0;
    const int64_t se3 = extra ? extra->nb[3] / si : 0;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_rows) * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            top_k_mask_kernel<T>(
                mask_d, top_k_d, score_d, blocks_d, extra_d, dst_d,
                n_kv, ne1, ne2,
                m1, m2, m3,
                n_top, n_pick, n_blk, n_extra,
                sm1, sm2, sm3,
                sd1, sd2, sd3,
                sk0, sk1, sk2, sk3,
                ss0, ss1, ss2, ss3,
                sb0, sb1,
                se0, se1, se2, se3,
                vec, item);
        });
}

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/5);
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

bool ggml_sycl_internal_top_k_rows_supported(const ggml_tensor * op) {
    if (op->src[0] == nullptr || op->src[0]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[1] != nullptr && op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[2] != nullptr && op->src[2]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[3] != nullptr && op->src[3]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
        return false;
    }
    const int n_group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    const int n_blk   = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 2);
    return n_group >= 1 && n_group <= 32 && n_blk >= 1 && (op->src[2] == nullptr || op->src[2]->ne[0] == n_blk);
}

template <typename T, bool DUAL, bool USE_SLM>
static void top_k_rows_grouped_sycl_launch(
        dpct::queue_ptr stream,
        uint32_t * rows_of_all,
        const int32_t * top_k_d, const float * score_d, const int32_t * blocks_d, const int32_t * extra_d,
        T * dst_d, int32_t * dst_i_d,
        int32_t n_kv, int n_group, int64_t n_res, int64_t dst_ne1, int64_t ne1, int64_t ne2,
        int64_t n_pick, int64_t n_grp1, int64_t n_groups,
        int64_t n_top, int64_t n_blk, int64_t n_extra,
        int64_t sd1, int64_t sd2, int64_t sd3,
        int64_t si1, int64_t si2, int64_t si3,
        int64_t sk0, int64_t sk1, int64_t sk2, int64_t sk3,
        int64_t ss0, int64_t ss1, int64_t ss2, int64_t ss3,
        int64_t sb0, int64_t sb1,
        int64_t se0, int64_t se1, int64_t se2, int64_t se3,
        size_t block_size) {
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> rows_slm(
            sycl::range<1>(USE_SLM ? static_cast<size_t>(std::max<int64_t>(1, n_pick)) : 1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_groups) * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t ig  = item.get_group(0);
                const int64_t g   = ig % n_grp1;
                const int64_t i2  = (ig / n_grp1) % ne2;
                const int64_t i3  = ig / (n_grp1 * ne2);
                const int64_t tid = item.get_local_id(0);
                const int64_t wg  = item.get_local_range(0);
                auto          grp = item.get_group();

                uint32_t * rows_of = USE_SLM
                    ? rows_slm.get_multi_ptr<sycl::access::decorated::no>().get()
                    : (rows_of_all + ig * n_pick);

                auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
                    if (e >= n_res) {
                        return;
                    }
                    c = (c >= 0 && c < n_kv) ? c : -1;
                    if constexpr (DUAL) {
                        dst_i_d[g * si1 + i2 * si2 + i3 * si3 + e] = c;
                        for (int j = 0; j < n_group; ++j) {
                            const int64_t row = g * n_group + j;
                            if (row < dst_ne1) {
                                dst_d[row * sd1 + i2 * sd2 + i3 * sd3 + e] =
                                    static_cast<T>((c >= 0 && ((rows >> j) & 1u) != 0) ? 0.0f : -INFINITY);
                            }
                        }
                    } else if constexpr (std::is_same_v<T, int32_t>) {
                        dst_d[g * sd1 + i2 * sd2 + i3 * sd3 + e] = c;
                    } else {
                        for (int j = 0; j < n_group; ++j) {
                            const int64_t row = g * n_group + j;
                            if (row < dst_ne1) {
                                dst_d[row * sd1 + i2 * sd2 + i3 * sd3 + e] =
                                    static_cast<T>((c >= 0 && ((rows >> j) & 1u) != 0) ? 0.0f : -INFINITY);
                            }
                        }
                    }
                };

                for (int64_t p = tid; p < n_pick; p += wg) {
                    rows_of[p] = 0;
                }
                sycl::group_barrier(grp);

                for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_top; k += wg) {
                    const int     j  = static_cast<int>(k / n_top);
                    const int64_t i1 = g * n_group + j;
                    if (i1 >= ne1) {
                        break;
                    }
                    const int32_t p = top_k_d[(k % n_top) * sk0 + i1 * sk1 + i2 * sk2 + i3 * sk3];
                    if (p < 0 || p >= n_pick) {
                        continue;
                    }
                    if (score_d && !(score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
                        continue;
                    }
                    constexpr auto atomic_space = USE_SLM
                        ? sycl::access::address_space::local_space
                        : sycl::access::address_space::global_space;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     atomic_space>(rows_of[p])
                        .fetch_or(1u << j);
                }
                sycl::group_barrier(grp);

                int64_t n_listed = 0;
                for (int64_t p0 = 0; p0 < n_pick; p0 += wg) {
                    const int64_t  p    = p0 + tid;
                    const uint32_t rows = p < n_pick ? rows_of[p] : 0;
                    const int      flag = rows != 0 ? 1 : 0;

                    const int rank  = sycl::exclusive_scan_over_group(grp, flag, sycl::plus<int>());
                    const int total = sycl::group_broadcast(grp, rank + flag, static_cast<size_t>(wg - 1));

                    if (rows != 0) {
                        const int64_t e0 = (n_listed + rank) * n_blk;
                        for (int64_t i = 0; i < n_blk; ++i) {
                            emit(e0 + i, blocks_d ? blocks_d[i * sb0 + p * sb1] : static_cast<int32_t>(p * n_blk + i), rows);
                        }
                    }
                    n_listed += total;
                }

                const int64_t e_extra = n_listed * n_blk;
                for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_extra; k += wg) {
                    const int     j  = static_cast<int>(k / n_extra);
                    const int64_t i1 = g * n_group + j;
                    emit(e_extra + k,
                         i1 < ne1 ? extra_d[(k % n_extra) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1,
                         1u << j);
                }
                for (int64_t e = e_extra + static_cast<int64_t>(n_group) * n_extra + tid; e < n_res; e += wg) {
                    emit(e, -1, 0);
                }
            });
    });
}

template <typename T, bool DUAL>
static void top_k_rows_grouped_compact_sycl_launch(
        dpct::queue_ptr stream,
        uint32_t * rows_of_all,
        const int32_t * top_k_d, const float * score_d, const int32_t * blocks_d, const int32_t * extra_d,
        T * dst_d, int32_t * dst_i_d,
        int32_t n_kv, int n_group, int64_t n_res, int64_t dst_ne1, int64_t ne1, int64_t ne2,
        int64_t n_pick, int64_t n_grp1, int64_t n_groups,
        int64_t n_top, int64_t n_blk, int64_t n_extra,
        int64_t sd1, int64_t sd2, int64_t sd3,
        int64_t si1, int64_t si2, int64_t si3,
        int64_t sk0, int64_t sk1, int64_t sk2, int64_t sk3,
        int64_t ss0, int64_t ss1, int64_t ss2, int64_t ss3,
        int64_t sb0, int64_t sb1,
        int64_t se0, int64_t se1, int64_t se2, int64_t se3,
        size_t block_size) {
    const int64_t max_picks = std::max<int64_t>(1, static_cast<int64_t>(n_group) * n_top);
    size_t slm_cap = 1;
    while (slm_cap < static_cast<size_t>(max_picks)) {
        slm_cap <<= 1;
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> uniq_slm(sycl::range<1>(slm_cap), cgh);
        sycl::local_accessor<uint32_t, 1> n_uniq_slm(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_groups) * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t ig  = item.get_group(0);
                const int64_t g   = ig % n_grp1;
                const int64_t i2  = (ig / n_grp1) % ne2;
                const int64_t i3  = ig / (n_grp1 * ne2);
                const int64_t tid = item.get_local_id(0);
                const int64_t wg  = item.get_local_range(0);
                auto          grp = item.get_group();

                uint32_t * rows_of = rows_of_all + ig * n_pick;
                uint32_t * s_uniq  = uniq_slm.get_multi_ptr<sycl::access::decorated::no>().get();
                uint32_t * s_count = n_uniq_slm.get_multi_ptr<sycl::access::decorated::no>().get();

                auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
                    if (e >= n_res) {
                        return;
                    }
                    c = (c >= 0 && c < n_kv) ? c : -1;
                    if constexpr (DUAL) {
                        dst_i_d[g * si1 + i2 * si2 + i3 * si3 + e] = c;
                        for (int j = 0; j < n_group; ++j) {
                            const int64_t row = g * n_group + j;
                            if (row < dst_ne1) {
                                dst_d[row * sd1 + i2 * sd2 + i3 * sd3 + e] =
                                    static_cast<T>((c >= 0 && ((rows >> j) & 1u) != 0) ? 0.0f : -INFINITY);
                            }
                        }
                    } else if constexpr (std::is_same_v<T, int32_t>) {
                        dst_d[g * sd1 + i2 * sd2 + i3 * sd3 + e] = c;
                    } else {
                        for (int j = 0; j < n_group; ++j) {
                            const int64_t row = g * n_group + j;
                            if (row < dst_ne1) {
                                dst_d[row * sd1 + i2 * sd2 + i3 * sd3 + e] =
                                    static_cast<T>((c >= 0 && ((rows >> j) & 1u) != 0) ? 0.0f : -INFINITY);
                            }
                        }
                    }
                };

                if (tid == 0) {
                    *s_count = 0u;
                }
                sycl::group_barrier(grp);

                for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_top; k += wg) {
                    const int     j  = static_cast<int>(k / n_top);
                    const int64_t i1 = g * n_group + j;
                    if (i1 >= ne1) {
                        break;
                    }
                    const int32_t p = top_k_d[(k % n_top) * sk0 + i1 * sk1 + i2 * sk2 + i3 * sk3];
                    if (p < 0 || p >= n_pick) {
                        continue;
                    }
                    if (score_d && !(score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
                        continue;
                    }
                    const uint32_t old = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                          sycl::memory_scope::work_group,
                                                          sycl::access::address_space::global_space>(rows_of[p])
                                             .fetch_or(1u << j);
                    if (old == 0u) {
                        const uint32_t slot = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                               sycl::memory_scope::work_group,
                                                               sycl::access::address_space::local_space>(*s_count)
                                                  .fetch_add(1u);
                        s_uniq[slot] = static_cast<uint32_t>(p);
                    }
                }
                sycl::group_barrier(grp);

                const uint32_t n_uniq = *s_count;
                uint32_t m_pad = 1u;
                while (m_pad < n_uniq) {
                    m_pad <<= 1;
                }
                for (uint32_t idx = n_uniq + static_cast<uint32_t>(tid); idx < m_pad; idx += static_cast<uint32_t>(wg)) {
                    s_uniq[idx] = 0xFFFFFFFFu;
                }
                sycl::group_barrier(grp);

                for (uint32_t k_s = 2u; k_s <= m_pad; k_s <<= 1) {
                    for (uint32_t j_s = k_s >> 1; j_s > 0u; j_s >>= 1) {
                        for (uint32_t idx = static_cast<uint32_t>(tid); idx < m_pad; idx += static_cast<uint32_t>(wg)) {
                            const uint32_t ixj = idx ^ j_s;
                            if (ixj > idx) {
                                const uint32_t a   = s_uniq[idx];
                                const uint32_t b   = s_uniq[ixj];
                                const bool     asc = (idx & k_s) == 0u;
                                if ((a > b) == asc) {
                                    s_uniq[idx] = b;
                                    s_uniq[ixj] = a;
                                }
                            }
                        }
                        sycl::group_barrier(grp);
                    }
                }

                for (uint32_t idx = static_cast<uint32_t>(tid); idx < n_uniq; idx += static_cast<uint32_t>(wg)) {
                    const int64_t  p    = static_cast<int64_t>(s_uniq[idx]);
                    const uint32_t rows = rows_of[p];
                    // Clear in place so the persistent bitset stays clean for subsequent graph runs.
                    rows_of[p] = 0u;
                    const int64_t e0 = static_cast<int64_t>(idx) * n_blk;
                    for (int64_t i = 0; i < n_blk; ++i) {
                        emit(e0 + i, blocks_d ? blocks_d[i * sb0 + p * sb1] : static_cast<int32_t>(p * n_blk + i), rows);
                    }
                }

                const int64_t e_extra = static_cast<int64_t>(n_uniq) * n_blk;
                for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_extra; k += wg) {
                    const int     j  = static_cast<int>(k / n_extra);
                    const int64_t i1 = g * n_group + j;
                    emit(e_extra + k,
                         i1 < ne1 ? extra_d[(k % n_extra) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1,
                         1u << j);
                }
                for (int64_t e = e_extra + static_cast<int64_t>(n_group) * n_extra + tid; e < n_res; e += wg) {
                    emit(e, -1, 0);
                }
            });
    });
}

template <typename T, bool DUAL = false>
static void top_k_rows_grouped_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * dst_i32 = nullptr) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv     = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res    = dst->ne[0];
    const int64_t dst_ne1  = dst->ne[1];
    const int64_t ne1      = top_k->ne[1];
    const int64_t ne2      = top_k->ne[2];
    const int64_t n_pick   = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1   = (ne1 + n_group - 1) / n_group;
    const int64_t n_groups = n_grp1 * ne2 * top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0);
    if constexpr (DUAL) {
        GGML_ASSERT(dst_i32 != nullptr && dst_i32->nb[0] == sizeof(int32_t));
    }
    if (n_groups == 0 || n_res == 0) {
        return;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const int64_t slm_limit   = n_groups == 1 ? 16384 : 8192;
    const bool    use_slm     = n_pick <= slm_limit;
    const bool    use_compact = !use_slm && (n_group * top_k->ne[0] <= 4096) && (n_pick > 4096);

    ggml_sycl_pool_alloc<uint32_t> rows_of_alloc(ctx.pool());
    uint32_t * zeroed_rows = nullptr;
    if (use_compact) {
        zeroed_rows = ctx.ensure_top_k_rows_buf(stream, static_cast<size_t>(n_groups * n_pick));
    }
    uint32_t * rows_of_all = zeroed_rows;
    if (!use_slm && rows_of_all == nullptr) {
        rows_of_alloc.alloc(std::max<int64_t>(1, n_groups * n_pick));
        rows_of_all = rows_of_alloc.get();
    }

    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);
    int32_t       * dst_i_d  = DUAL ? static_cast<int32_t *>(dst_i32->data) : nullptr;

    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t si1 = DUAL ? dst_i32->nb[1] / si : 0;
    const int64_t si2 = DUAL ? dst_i32->nb[2] / si : 0;
    const int64_t si3 = DUAL ? dst_i32->nb[3] / si : 0;

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    if (use_slm) {
        top_k_rows_grouped_sycl_launch<T, DUAL, true>(
            stream, rows_of_all,
            top_k_d, score_d, blocks_d, extra_d, dst_d, dst_i_d,
            n_kv, n_group, n_res, dst_ne1, ne1, ne2,
            n_pick, n_grp1, n_groups, n_top, n_blk, n_extra,
            sd1, sd2, sd3, si1, si2, si3,
            sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3,
            sb0, sb1, se0, se1, se2, se3, block_size);
    } else if (zeroed_rows != nullptr) {
        top_k_rows_grouped_compact_sycl_launch<T, DUAL>(
            stream, rows_of_all,
            top_k_d, score_d, blocks_d, extra_d, dst_d, dst_i_d,
            n_kv, n_group, n_res, dst_ne1, ne1, ne2,
            n_pick, n_grp1, n_groups, n_top, n_blk, n_extra,
            sd1, sd2, sd3, si1, si2, si3,
            sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3,
            sb0, sb1, se0, se1, se2, se3, block_size);
    } else {
        top_k_rows_grouped_sycl_launch<T, DUAL, false>(
            stream, rows_of_all,
            top_k_d, score_d, blocks_d, extra_d, dst_d, dst_i_d,
            n_kv, n_group, n_res, dst_ne1, ne1, ne2,
            n_pick, n_grp1, n_groups, n_top, n_blk, n_extra,
            sd1, sd2, sd3, si1, si2, si3,
            sk0, sk1, sk2, sk3, ss0, ss1, ss2, ss3,
            sb0, sb1, se0, se1, se2, se3, block_size);
    }
}

template <typename T, bool DUAL = false>
static void top_k_rows_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * dst_i32 = nullptr) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_sycl<T, DUAL>(ctx, dst, dst_i32);
        return;
    }

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res   = dst->ne[0];
    const int64_t nrows   = ggml_nrows(dst);
    const int64_t ne1     = top_k->ne[1];
    const int64_t ne2     = top_k->ne[2];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_blk   = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0);
    if constexpr (DUAL) {
        GGML_ASSERT(dst_i32 != nullptr && dst_i32->nb[0] == sizeof(int32_t) && dst_i32->ne[0] == n_res);
    }
    if (nrows == 0 || n_res == 0) {
        return;
    }

    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);
    int32_t       * dst_i_d  = DUAL ? static_cast<int32_t *>(dst_i32->data) : nullptr;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t si1 = DUAL ? dst_i32->nb[1] / si : 0;
    const int64_t si2 = DUAL ? dst_i32->nb[2] / si : 0;
    const int64_t si3 = DUAL ? dst_i32->nb[3] / si : 0;

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    // Fast 1-WG path for n_top <= 512 when picks fit bitset (n_pick <= 16384) or single-WG suffices.
    if (n_top <= 512 && ((n_pick > 0 && n_pick <= 16384) || nrows > 16 || n_top < 256)) {
        constexpr int WG_TOPK    = 256;
        constexpr int NSG        = WG_TOPK / WARP_SIZE;
        constexpr int BATCH      = 4;
        const bool    can_bitset = n_pick > 0 && n_pick <= 16384;
        const int     n_words    = can_bitset ? (int) ((n_pick + 31) / 32) : 1;
        const size_t  slm_len    = static_cast<size_t>(std::max<int64_t>(1, n_top));

        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<int32_t, 1>  picks(sycl::range<1>(slm_len), cgh);
            sycl::local_accessor<uint32_t, 1> bitset(sycl::range<1>((size_t) n_words), cgh);
            sycl::local_accessor<int32_t, 1>  sg_totals(sycl::range<1>(NSG), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nrows) * WG_TOPK), sycl::range<1>(WG_TOPK)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    const int64_t ir   = item.get_group(0);
                    const int     tid  = (int) item.get_local_id(0);
                    const auto    sg   = item.get_sub_group();
                    const int     sg_id = (int) sg.get_group_linear_id();
                    const int     lane  = (int) sg.get_local_linear_id();

                    const int64_t i1 = ir % ne1;
                    const int64_t i2 = (ir / ne1) % ne2;
                    const int64_t i3 = ir / (ne1 * ne2);

                    T             * dst_row   = dst_d   + i1 * sd1 + i2 * sd2 + i3 * sd3;
                    int32_t       * dst_i_row = DUAL ? (dst_i_d + i1 * si1 + i2 * si2 + i3 * si3) : nullptr;
                    const int32_t * top_k_row = top_k_d + i1 * sk1 + i2 * sk2 + i3 * sk3;

                    for (int64_t j = tid; j < n_top; j += WG_TOPK) {
                        picks[j] = top_k_row[j * sk0];
                    }
                    sycl::group_barrier(item.get_group());

                    bool local_sorted = true;
                    for (int64_t j = tid + 1; j < n_top; j += WG_TOPK) {
                        if (picks[j - 1] >= picks[j]) {
                            local_sorted = false;
                        }
                    }
                    bool use_sorted_emit = sycl::all_of_group(item.get_group(), local_sorted);

                    if (!use_sorted_emit && can_bitset) {
                        for (int w = tid; w < n_words; w += WG_TOPK) {
                            bitset[w] = 0u;
                        }
                        sycl::group_barrier(item.get_group());

                        bool local_unique_valid = true;
                        for (int64_t j = tid; j < n_top; j += WG_TOPK) {
                            const int32_t p = picks[j];
                            if (p >= 0 && p < n_pick) {
                                const uint32_t bit = 1u << (p & 31);
                                const uint32_t old = sycl::atomic_ref<
                                    uint32_t,
                                    sycl::memory_order::relaxed,
                                    sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space>(bitset[p >> 5]).fetch_or(bit);
                                if (old & bit) {
                                    local_unique_valid = false;
                                }
                            } else {
                                local_unique_valid = false;
                            }
                        }
                        if (sycl::all_of_group(item.get_group(), local_unique_valid)) {
                            sycl::group_barrier(item.get_group());
                            uint32_t m0 = (tid < n_words) ? bitset[tid] : 0u;
                            uint32_t m1 = (tid + WG_TOPK < n_words) ? bitset[tid + WG_TOPK] : 0u;
                            const int c0 = sycl::popcount(m0);
                            const int c1 = sycl::popcount(m1);
                            const int c_both = c0 + c1;
                            const int sg_ex = sycl::exclusive_scan_over_group(sg, c_both, sycl::plus<int>());
                            if (lane == WARP_SIZE - 1) {
                                sg_totals[sg_id] = sg_ex + c_both;
                            }
                            sycl::group_barrier(item.get_group());
                            int wg_base = 0;
                            for (int s = 0; s < sg_id; ++s) {
                                wg_base += sg_totals[s];
                            }
                            int b0 = wg_base + sg_ex;
                            int b1 = b0 + c0;
                            while (m0 != 0u) {
                                const int bit = sycl::ctz(m0);
                                m0 &= m0 - 1u;
                                picks[b0++] = (tid << 5) | bit;
                            }
                            while (m1 != 0u) {
                                const int bit = sycl::ctz(m1);
                                m1 &= m1 - 1u;
                                picks[b1++] = ((tid + WG_TOPK) << 5) | bit;
                            }
                            sycl::group_barrier(item.get_group());
                            use_sorted_emit = true;
                        }
                    }

                    auto write_cell = [&](const int64_t idx, const int32_t c) {
                        if constexpr (DUAL) {
                            dst_i_row[idx] = c;
                            dst_row[idx]   = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                        } else if constexpr (std::is_same_v<T, int32_t>) {
                            dst_row[idx] = c;
                        } else {
                            dst_row[idx] = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                        }
                    };

                    if (use_sorted_emit) {
                        if constexpr (DUAL && std::is_same_v<T, sycl::half>) {
                            if (n_blk == 4 && blocks_d != nullptr && sb0 == 1 &&
                                n_top * 4 <= n_res && (((uintptr_t) dst_i_row & 15u) == 0) &&
                                (((uintptr_t) dst_row & 7u) == 0) && (((uintptr_t) blocks_d & 15u) == 0)) {
                                sycl::int4 *                  dst_i4 = reinterpret_cast<sycl::int4 *>(dst_i_row);
                                sycl::vec<sycl::half, 4> *    dst_h4 = reinterpret_cast<sycl::vec<sycl::half, 4> *>(dst_row);
                                const sycl::half              neg_inf = static_cast<sycl::half>(-INFINITY);
                                const sycl::half              zero_h  = static_cast<sycl::half>(0.0f);
                                for (int64_t r = tid; r < n_top; r += WG_TOPK) {
                                    const int32_t p = picks[r];
                                    bool live = (p >= 0 && p < n_pick);
                                    if (live && score_d) {
                                        live = score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY;
                                    }
                                    sycl::int4 blk(-1, -1, -1, -1);
                                    if (live) {
                                        blk = *reinterpret_cast<const sycl::int4 *>(blocks_d + (int64_t) p * sb1);
                                    }
                                    const int32_t c0 = (blk.x() >= 0 && blk.x() < n_kv) ? blk.x() : -1;
                                    const int32_t c1 = (blk.y() >= 0 && blk.y() < n_kv) ? blk.y() : -1;
                                    const int32_t c2 = (blk.z() >= 0 && blk.z() < n_kv) ? blk.z() : -1;
                                    const int32_t c3 = (blk.w() >= 0 && blk.w() < n_kv) ? blk.w() : -1;
                                    dst_i4[r] = sycl::int4(c0, c1, c2, c3);
                                    dst_h4[r] = sycl::vec<sycl::half, 4>(
                                        c0 >= 0 ? zero_h : neg_inf,
                                        c1 >= 0 ? zero_h : neg_inf,
                                        c2 >= 0 ? zero_h : neg_inf,
                                        c3 >= 0 ? zero_h : neg_inf);
                                }
                                const int64_t e0 = n_top * n_blk;
                                for (int64_t e = e0 + tid; e < n_res; e += WG_TOPK) {
                                    int32_t c = (e < e0 + n_extra) ? extra_d[(e - e0) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1;
                                    if (c < 0 || c >= n_kv) {
                                        c = -1;
                                    }
                                    write_cell(e, c);
                                }
                                return;
                            }
                        }
                        for (int64_t idx = tid; idx < n_top * n_blk; idx += WG_TOPK) {
                            const int64_t r = idx / n_blk;
                            const int64_t b = idx % n_blk;
                            const int32_t p = picks[r];
                            bool live = (p >= 0 && p < n_pick);
                            if (live && score_d) {
                                live = score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY;
                            }
                            int32_t c = live ? (blocks_d ? blocks_d[b * sb0 + p * sb1] : (int32_t) (p * n_blk + b)) : -1;
                            if (c < 0 || c >= n_kv) {
                                c = -1;
                            }
                            write_cell(idx, c);
                        }
                    } else {
                        for (int64_t k_base = (int64_t) sg_id * BATCH; k_base < n_top; k_base += (int64_t) NSG * BATCH) {
                            int32_t p_arr[BATCH];
                            int32_t r_arr[BATCH];
#pragma unroll
                            for (int m = 0; m < BATCH; ++m) {
                                const int64_t k = k_base + m;
                                p_arr[m] = (k < n_top) ? picks[k] : 0;
                                r_arr[m] = 0;
                            }

                            for (int64_t j0 = 0; j0 < n_top; j0 += WARP_SIZE) {
                                const int64_t j = j0 + lane;
                                if (j < n_top) {
                                    const int32_t pj = picks[j];
#pragma unroll
                                    for (int m = 0; m < BATCH; ++m) {
                                        const int64_t k = k_base + m;
                                        r_arr[m] += (k < n_top && (pj < p_arr[m] || (pj == p_arr[m] && j < k))) ? 1 : 0;
                                    }
                                }
                            }

#pragma unroll
                            for (int m = 0; m < BATCH; ++m) {
                                const int64_t k = k_base + m;
                                if (k < n_top) {
                                    const int32_t r = sycl::reduce_over_group(sg, r_arr[m], sycl::plus<int32_t>());
                                    const int32_t p = p_arr[m];
                                    bool live = (p >= 0 && p < n_pick);
                                    if (live && score_d) {
                                        live = score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY;
                                    }
                                    const int64_t d0 = (int64_t) r * n_blk;
                                    for (int64_t b = lane; b < n_blk; b += WARP_SIZE) {
                                        const int64_t d = d0 + b;
                                        if (d < n_res) {
                                            int32_t c = live ? (blocks_d ? blocks_d[b * sb0 + p * sb1] : (int32_t) (p * n_blk + b)) : -1;
                                            if (c < 0 || c >= n_kv) {
                                                c = -1;
                                            }
                                            write_cell(d, c);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    const int64_t e0 = n_top * n_blk;
                    for (int64_t e = e0 + tid; e < n_res; e += WG_TOPK) {
                        int32_t c = (e < e0 + n_extra) ? extra_d[(e - e0) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1;
                        if (c < 0 || c >= n_kv) {
                            c = -1;
                        }
                        write_cell(e, c);
                    }
                });
        });
        return;
    }

    // Rank each top-k pick across multiple WGs per row when picks fit in SLM.
    if (n_top <= 2048) {
        constexpr int WG_TOPK = 256;
        constexpr int NSG     = WG_TOPK / WARP_SIZE;
        constexpr int BATCH   = 8;
        const int     n_wg_row = (nrows <= 4 && n_top >= 512) ? 32 : (nrows <= 16 && n_top >= 256) ? 16 : 1;
        const int     total_sg = n_wg_row * NSG;
        const size_t  slm_len  = static_cast<size_t>(std::max<int64_t>(1, n_top));

        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<int32_t, 1> picks(sycl::range<1>(slm_len), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nrows) * n_wg_row * WG_TOPK),
                                  sycl::range<1>(WG_TOPK)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    const int64_t grp_id    = item.get_group(0);
                    const int64_t ir        = grp_id / n_wg_row;
                    const int     wg_in_row = (int) (grp_id % n_wg_row);
                    const int     tid       = (int) item.get_local_id(0);
                    const auto    sg        = item.get_sub_group();
                    const int     sg_id     = (int) sg.get_group_linear_id();
                    const int     g_sg      = wg_in_row * NSG + sg_id;
                    const int     lane      = (int) sg.get_local_linear_id();

                    const int64_t i1 = ir % ne1;
                    const int64_t i2 = (ir / ne1) % ne2;
                    const int64_t i3 = ir / (ne1 * ne2);

                    T             * dst_row   = dst_d   + i1 * sd1 + i2 * sd2 + i3 * sd3;
                    int32_t       * dst_i_row = DUAL ? (dst_i_d + i1 * si1 + i2 * si2 + i3 * si3) : nullptr;
                    const int32_t * top_k_row = top_k_d + i1 * sk1 + i2 * sk2 + i3 * sk3;

                    for (int64_t j = tid; j < n_top; j += WG_TOPK) {
                        picks[j] = top_k_row[j * sk0];
                    }
                    sycl::group_barrier(item.get_group());

                    auto write_cell = [&](const int64_t idx, const int32_t c) {
                        if constexpr (DUAL) {
                            dst_i_row[idx] = c;
                            dst_row[idx]   = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                        } else if constexpr (std::is_same_v<T, int32_t>) {
                            dst_row[idx] = c;
                        } else {
                            dst_row[idx] = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                        }
                    };

                    for (int64_t k_base = (int64_t) g_sg * BATCH; k_base < n_top; k_base += (int64_t) total_sg * BATCH) {
                        int32_t p_arr[BATCH];
                        int32_t r_arr[BATCH];
#pragma unroll
                        for (int m = 0; m < BATCH; ++m) {
                            const int64_t k = k_base + m;
                            p_arr[m] = (k < n_top) ? picks[k] : 0;
                            r_arr[m] = 0;
                        }

                        for (int64_t j0 = 0; j0 < n_top; j0 += WARP_SIZE) {
                            const int64_t j = j0 + lane;
                            if (j < n_top) {
                                const int32_t pj = picks[j];
#pragma unroll
                                for (int m = 0; m < BATCH; ++m) {
                                    const int64_t k = k_base + m;
                                    r_arr[m] += (k < n_top && (pj < p_arr[m] || (pj == p_arr[m] && j < k))) ? 1 : 0;
                                }
                            }
                        }

#pragma unroll
                        for (int m = 0; m < BATCH; ++m) {
                            const int64_t k = k_base + m;
                            if (k < n_top) {
                                const int32_t r = sycl::reduce_over_group(sg, r_arr[m], sycl::plus<int32_t>());
                                const int32_t p = p_arr[m];

                                bool live = (p >= 0 && p < n_pick);
                                if (live && score_d) {
                                    live = score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY;
                                }

                                const int64_t d0 = (int64_t) r * n_blk;
                                for (int64_t b = lane; b < n_blk; b += WARP_SIZE) {
                                    const int64_t d = d0 + b;
                                    if (d < n_res) {
                                        int32_t c = live ? (blocks_d ? blocks_d[b * sb0 + p * sb1] : (int32_t) (p * n_blk + b)) : -1;
                                        if (c < 0 || c >= n_kv) {
                                            c = -1;
                                        }
                                        write_cell(d, c);
                                    }
                                }
                            }
                        }
                    }

                    if (wg_in_row == 0) {
                        const int64_t e0 = n_top * n_blk;
                        for (int64_t e = e0 + tid; e < n_res; e += WG_TOPK) {
                            int32_t c = (e < e0 + n_extra) ? extra_d[(e - e0) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1;
                            if (c < 0 || c >= n_kv) {
                                c = -1;
                            }
                            write_cell(e, c);
                        }
                    }
                });
        });
        return;
    }

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    const size_t n_blocks_y = static_cast<size_t>((n_res + static_cast<int64_t>(block_size) - 1) / static_cast<int64_t>(block_size));
    const bool   use_slm    = n_top <= 4096;
    const size_t slm_elems  = use_slm ? static_cast<size_t>(std::max<int64_t>(1, n_top)) : 1;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> picks(sycl::range<1>(slm_elems), cgh);
        sycl::local_accessor<int32_t, 1> ranks(sycl::range<1>(slm_elems), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nrows), n_blocks_y * block_size),
                              sycl::range<2>(1, block_size)),
            [=](sycl::nd_item<2> item) {
                const int64_t ir  = item.get_group(0);
                const int64_t by  = item.get_group(1);
                const int64_t tid = item.get_local_id(1);
                const int64_t wg  = item.get_local_range(1);
                const int64_t i1  = ir % ne1;
                const int64_t i2  = (ir / ne1) % ne2;
                const int64_t i3  = ir / (ne1 * ne2);

                T             * dst_row   = dst_d   + i1 * sd1 + i2 * sd2 + i3 * sd3;
                int32_t       * dst_i_row = DUAL ? (dst_i_d + i1 * si1 + i2 * si2 + i3 * si3) : nullptr;
                const int32_t * top_k_row = top_k_d + i1 * sk1 + i2 * sk2 + i3 * sk3;

                if (use_slm) {
                    for (int64_t j = tid; j < n_top; j += wg) {
                        picks[j] = top_k_row[j * sk0];
                    }
                    sycl::group_barrier(item.get_group());
                    for (int64_t k = tid; k < n_top; k += wg) {
                        const int32_t p = picks[k];
                        int32_t r = 0;
                        for (int64_t j = 0; j < n_top; ++j) {
                            const int32_t pj = picks[j];
                            r += (pj < p || (pj == p && j < k)) ? 1 : 0;
                        }
                        ranks[k] = r;
                    }
                    sycl::group_barrier(item.get_group());
                }

                const int64_t e = by * wg + tid;
                if (e < n_res) {
                    int32_t c = -1;
                    int64_t d = e;
                    if (e < n_top * n_blk) {
                        const int64_t k = e / n_blk;
                        const int32_t p = use_slm ? picks[k] : top_k_row[k * sk0];
                        int64_t r = 0;
                        if (use_slm) {
                            r = ranks[k];
                        } else {
                            for (int64_t j = 0; j < n_top; ++j) {
                                const int32_t pj = top_k_row[j * sk0];
                                r += (pj < p || (pj == p && j < k)) ? 1 : 0;
                            }
                        }
                        d = r * n_blk + (e % n_blk);
                        bool live = (p >= 0 && p < n_pick);
                        if (live && score_d) {
                            live = score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY;
                        }
                        if (live) {
                            c = blocks_d ? blocks_d[(e % n_blk) * sb0 + p * sb1] : (int32_t) (p * n_blk + e % n_blk);
                        }
                    } else if (e < n_top * n_blk + n_extra) {
                        c = extra_d[(e - n_top * n_blk) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
                    }
                    if (c < 0 || c >= n_kv) {
                        c = -1;
                    }

                    if constexpr (DUAL) {
                        dst_i_row[d] = c;
                        dst_row[d]   = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                    } else if constexpr (std::is_same_v<T, int32_t>) {
                        dst_row[d] = c;
                    } else {
                        dst_row[d] = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                    }
                }
            });
    });
}

void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_sycl<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

void ggml_sycl_op_top_k_rows_dual(ggml_backend_sycl_context & ctx, ggml_tensor * dst_mask, ggml_tensor * dst_i32) {
    scope_op_debug_print scope_dbg_print(__func__, dst_mask, /*num_src=*/4);
    switch (dst_mask->type) {
        case GGML_TYPE_F16:
            top_k_rows_sycl<sycl::half, true>(ctx, dst_mask, dst_i32);
            break;
        case GGML_TYPE_F32:
            top_k_rows_sycl<float, true>(ctx, dst_mask, dst_i32);
            break;
        default:
            GGML_ABORT("unsupported mask type");
    }
}

bool ggml_sycl_internal_dflash2_conv_supported(const ggml_tensor * op) {
    if (!op || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * hidden  = op->src[0];
    const ggml_tensor * dynamic = op->src[1];
    const ggml_tensor * base    = op->src[2];
    if (!hidden || !dynamic || !base ||
            hidden->type != GGML_TYPE_F32 || dynamic->type != GGML_TYPE_F32 || base->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(hidden) || !ggml_is_contiguous(dynamic) || !ggml_is_contiguous(base)) {
        return false;
    }
    const int32_t * params = (const int32_t *) (&op->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int64_t block_size  = params[0];
    const int64_t kernel_size = params[1];
    const int64_t group_size  = params[2];
    const int64_t side        = params[3];
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    if (block_size <= 0 || kernel_size <= 0 || group_size <= 0 || side < 0 || side > 1 ||
            hidden_size <= 0 || n_tokens <= 0 || (n_tokens % block_size) != 0 || (hidden_size % group_size) != 0) {
        return false;
    }
    const int64_t n_groups = hidden_size / group_size;
    return dynamic->ne[0] == n_groups * kernel_size * 2 && dynamic->ne[1] == n_tokens &&
           base->ne[0] == hidden_size && base->ne[1] == kernel_size && base->ne[2] == 2 &&
           op->ne[0] == hidden_size && op->ne[1] == n_tokens;
}

void ggml_sycl_op_dflash2_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int32_t * params = (const int32_t *) (&dst->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int64_t block_size  = params[0];
    const int64_t kernel_size = params[1];
    const int64_t group_size  = params[2];
    const int64_t side        = params[3];

    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;
    const int64_t n_taps      = std::min(kernel_size, block_size);
    const int64_t s_base2     = (int64_t) (base->nb[2] / sizeof(float));

    const float * hidden_p = (const float *) hidden->data;
    const float * dyn_p    = (const float *) dynamic->data;
    const float * base_p   = (const float *) base->data;
    float *       dst_p    = (float *) dst->data;

    dpct::queue_ptr stream = ctx.stream();
    constexpr size_t wg_size = 256;

    if ((hidden_size & 3) == 0 && (group_size & 3) == 0 &&
            (((uintptr_t) hidden_p & 15u) == 0) &&
            (((uintptr_t) base_p & 15u) == 0) &&
            (((uintptr_t) dst_p & 15u) == 0) &&
            ((s_base2 & 3) == 0)) {
        const int64_t n_vec = hidden_size / 4;
        const int64_t group_vec = group_size / 4;
        const size_t  gx = ((size_t) n_vec + wg_size - 1) / wg_size * wg_size;
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, gx), sycl::range<2>(1, wg_size)),
            [=](sycl::nd_item<2> it) {
                const int64_t tok = (int64_t) it.get_group(0);
                const int64_t c4  = (int64_t) it.get_global_id(1);
                if (c4 >= n_vec) {
                    return;
                }
                const int64_t t = tok % block_size;
                const int64_t active_taps = t + 1 < n_taps ? t + 1 : n_taps;
                const int64_t g = c4 / group_vec;
                const sycl::float4 * base_4   = (const sycl::float4 *) (base_p + side * s_base2) + c4;
                const sycl::float4 * hidden_4 = (const sycl::float4 *) hidden_p + c4;
                const float *        dyn_tok  = dyn_p + ((tok * 2 + side) * kernel_size) * n_groups + g;
                sycl::float4 acc(0.0f);
                for (int64_t tap = 0; tap < active_taps; ++tap) {
                    const sycl::float4 b = base_4[tap * n_vec];
                    const float        d = dyn_tok[tap * n_groups];
                    const sycl::float4 h = hidden_4[(tok - tap) * n_vec];
                    acc += (b + sycl::float4(d)) * h;
                }
                ((sycl::float4 *) dst_p)[tok * n_vec + c4] = acc;
            });
    } else {
        const size_t gx = ((size_t) hidden_size + wg_size - 1) / wg_size * wg_size;
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, gx), sycl::range<2>(1, wg_size)),
            [=](sycl::nd_item<2> it) {
                const int64_t tok = (int64_t) it.get_group(0);
                const int64_t c   = (int64_t) it.get_global_id(1);
                if (c >= hidden_size) {
                    return;
                }
                const int64_t t = tok % block_size;
                const int64_t active_taps = t + 1 < n_taps ? t + 1 : n_taps;
                const int64_t g = c / group_size;
                float acc = 0.0f;
                for (int64_t tap = 0; tap < active_taps; ++tap) {
                    const float w = base_p[side * s_base2 + tap * hidden_size + c] +
                                    dyn_p[((tok * 2 + side) * kernel_size + tap) * n_groups + g];
                    acc += w * hidden_p[(tok - tap) * hidden_size + c];
                }
                dst_p[tok * hidden_size + c] = acc;
            });
    }
}
