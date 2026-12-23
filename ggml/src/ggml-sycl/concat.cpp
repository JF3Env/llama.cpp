//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "ggml.h"

#include "concat.hpp"

static inline size_t elem_size(ggml_type t) {
    return ggml_type_size(t) / ggml_blck_size(t);
}

template <typename T>
static void concat_T_dim0(const T *x, const T *y, T *dst,
                            const int ne0, const int ne00,
                            const sycl::nd_item<3> &item_ct1) {
  int nidx = item_ct1.get_local_id(2) +
             item_ct1.get_group(2) * item_ct1.get_local_range(2);
  if (nidx >= ne0) {
    return;
  }
  // operation
  const int64_t offset_dst = nidx + (int64_t) item_ct1.get_group(1) * ne0 +
                             (int64_t) item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
  if (nidx < ne00) { // src0
    const int64_t offset_src = nidx + (int64_t) item_ct1.get_group(1) * ne00 +
                               (int64_t) item_ct1.get_group(0) * ne00 * item_ct1.get_group_range(1);
    dst[offset_dst] = x[offset_src];
  } else {
    const int64_t offset_src =
        nidx - ne00 + (int64_t) item_ct1.get_group(1) * (ne0 - ne00) +
        (int64_t) item_ct1.get_group(0) * (ne0 - ne00) * item_ct1.get_group_range(1);
    dst[offset_dst] = y[offset_src];
  }
}

template <typename T>
static void concat_T_dim1(const T *x, const T *y, T *dst,
                            const int ne0, const int ne01,
                            const sycl::nd_item<3> &item_ct1) {
  int nidx = item_ct1.get_local_id(2) +
             item_ct1.get_group(2) * item_ct1.get_local_range(2);
  if (nidx >= ne0) {
    return;
  }
  // operation
  const int64_t offset_dst = nidx + (int64_t) item_ct1.get_group(1) * ne0 +
                             (int64_t) item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
  if (item_ct1.get_group(1) < (size_t) ne01) { // src0
    const int64_t offset_src =
        nidx + (int64_t) item_ct1.get_group(1) * ne0 + (int64_t) item_ct1.get_group(0) * ne0 * ne01;
    dst[offset_dst] = x[offset_src];
  } else {
    const int64_t offset_src =
        nidx + (int64_t) (item_ct1.get_group(1) - ne01) * ne0 +
        (int64_t) item_ct1.get_group(0) * ne0 * (item_ct1.get_group_range(1) - ne01);
    dst[offset_dst] = y[offset_src];
  }
}

template <typename T>
static void concat_T_dim2(const T *x, const T *y, T *dst,
                            const int ne0, const int ne02,
                            const sycl::nd_item<3> &item_ct1) {
  int nidx = item_ct1.get_local_id(2) +
             item_ct1.get_group(2) * item_ct1.get_local_range(2);
  if (nidx >= ne0) {
    return;
  }
  // operation
  const int64_t offset_dst = nidx + (int64_t) item_ct1.get_group(1) * ne0 +
                             (int64_t) item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
  if (item_ct1.get_group(0) < (size_t) ne02) { // src0
    const int64_t offset_src = nidx + (int64_t) item_ct1.get_group(1) * ne0 +
                               (int64_t) item_ct1.get_group(0) * ne0 * item_ct1.get_group_range(1);
    dst[offset_dst] = x[offset_src];
  } else {
    const int64_t offset_src =
        nidx + (int64_t) item_ct1.get_group(1) * ne0 +
        (int64_t) (item_ct1.get_group(0) - ne02) * ne0 * item_ct1.get_group_range(1);
    dst[offset_dst] = y[offset_src];
  }
}

template <typename T>
static void concat_T_dim0_flat(const T * x, const T * y, T * dst,
                               const int ne00, const int ne10,
                               const size_t total, const sycl::uint3 ne0_fd,
                               queue_ptr stream) {
    const size_t num_blocks = (total + SYCL_CONCAT_BLOCK_SIZE - 1) / SYCL_CONCAT_BLOCK_SIZE;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * SYCL_CONCAT_BLOCK_SIZE),
                          sycl::range<1>(SYCL_CONCAT_BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const sycl::uint2 dm  = fast_div_modulo((uint32_t) idx, ne0_fd);
            const size_t      row = dm.x();
            const int         i0  = (int) dm.y();
            dst[idx] = i0 < ne00 ? x[row * ne00 + i0] : y[row * ne10 + (i0 - ne00)];
        });
}

template <typename T>
static void concat_T_sycl(const T *x, const T *y, T *dst,
                            int ne00, int ne01, int ne02, int ne0, int ne1,
                            int ne2, int dim, queue_ptr stream) {
  const size_t total = static_cast<size_t>(ne0) * ne1 * ne2;
  if (total == 0) {
      return;
  }
  if (dim == 0 && ne0 > 0 && total <= UINT32_MAX) {
      concat_T_dim0_flat<T>(x, y, dst, ne00, ne0 - ne00, total,
                            init_fastdiv_values(static_cast<uint32_t>(ne0)), stream);
      return;
  }
  int num_blocks = (ne0 + SYCL_CONCAT_BLOCK_SIZE - 1) / SYCL_CONCAT_BLOCK_SIZE;
  sycl::range<3> gridDim(ne2, ne1, num_blocks);
  switch (dim) {
  case 0:
      stream->parallel_for(sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE),
                                          sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE)),
                        [=](sycl::nd_item<3> item_ct1) { concat_T_dim0<T>(x, y, dst, ne0, ne00, item_ct1); });
      break;
  case 1:
      stream->parallel_for(sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE),
                                          sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE)),
                        [=](sycl::nd_item<3> item_ct1) { concat_T_dim1<T>(x, y, dst, ne0, ne01, item_ct1); });
      break;
  // dim >=2 will be dispatched to the default path
  default:
      stream->parallel_for(sycl::nd_range<3>(gridDim * sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE),
                                          sycl::range<3>(1, 1, SYCL_CONCAT_BLOCK_SIZE)),
                        [=](sycl::nd_item<3> item_ct1) { concat_T_dim2<T>(x, y, dst, ne0, ne02, item_ct1); });
      break;
  }
}

// non-contiguous kernel
template<typename T>
static void concat_T_sycl_non_cont(
    queue_ptr stream, const char *src0, const char *src1, char *dst,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, uint64_t nb00,
    uint64_t nb01, uint64_t nb02, uint64_t nb03, int64_t /*ne10*/,
    int64_t /*ne11*/, int64_t /*ne12*/, int64_t /*ne13*/, uint64_t nb10,
    uint64_t nb11, uint64_t nb12, uint64_t nb13, int64_t ne0, int64_t ne1,
    int64_t ne2, int64_t ne3, uint64_t nb0, uint64_t nb1, uint64_t nb2,
    uint64_t nb3, int32_t dim) {
  if constexpr (sizeof(T) == 4) {
    if (dim == 1 && ne00 == ne0 && (ne0 & 3) == 0 && nb00 == 4 && nb10 == 4 && nb0 == 4 &&
        (nb01 & 15u) == 0 && (nb02 & 15u) == 0 && (nb03 & 15u) == 0 &&
        (nb11 & 15u) == 0 && (nb12 & 15u) == 0 && (nb13 & 15u) == 0 &&
        (nb1 & 15u) == 0 && (nb2 & 15u) == 0 && (nb3 & 15u) == 0 &&
        (((uintptr_t) src0 & 15u) == 0) && (((uintptr_t) src1 & 15u) == 0) && (((uintptr_t) dst & 15u) == 0)) {
      const int64_t ne04     = ne0 / 4;
      const int64_t wg0      = 256;
      const int64_t tiles0   = (ne04 + wg0 - 1) / wg0;
      const sycl::range<3> gridDim((size_t) ne3 * (size_t) ne2, (size_t) ne1, (size_t) tiles0);
      const sycl::range<3> blockDim(1, 1, (size_t) wg0);
      stream->parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim), [=](sycl::nd_item<3> item_ct1) {
          const int64_t i32 = (int64_t) item_ct1.get_group(0);
          const int64_t i3  = i32 / ne2;
          const int64_t i2  = i32 % ne2;
          const int64_t i1  = (int64_t) item_ct1.get_group(1);
          const int64_t i04 = (int64_t) item_ct1.get_global_id(2);
          if (i04 >= ne04) {
              return;
          }
          const sycl::uint4 * x4 = (i1 < ne01 && i2 < ne02 && i3 < ne03)
              ? reinterpret_cast<const sycl::uint4 *>(src0 + (uint64_t) i3 * nb03 + (uint64_t) i2 * nb02 + (uint64_t) i1 * nb01)
              : reinterpret_cast<const sycl::uint4 *>(src1 + (uint64_t) i3 * nb13 + (uint64_t) i2 * nb12 + (uint64_t) (i1 - ne01) * nb11);
          sycl::uint4 * y4 = reinterpret_cast<sycl::uint4 *>(dst + (uint64_t) i3 * nb3 + (uint64_t) i2 * nb2 + (uint64_t) i1 * nb1);
          y4[i04] = x4[i04];
      });
      return;
    }
  }

  const int64_t ne0_pad   = GGML_PAD(ne0, WARP_SIZE);
  const int64_t block_ne0 = ne0_pad < SYCL_CONCAT_BLOCK_SIZE ? ne0_pad : (int64_t) SYCL_CONCAT_BLOCK_SIZE;
  const int64_t tiles0    = (ne0 >= 1024 && ne1 * ne2 * ne3 < 32) ? (ne0 + block_ne0 - 1) / block_ne0 : 1;
  const sycl::range<3> gridDim((size_t) ne3 * (size_t) ne2, (size_t) ne1, (size_t) tiles0);
  const sycl::range<3> blockDim(1, 1, (size_t) block_ne0);

  stream->parallel_for(sycl::nd_range<3>(gridDim * blockDim, blockDim), [=](sycl::nd_item<3> item_ct1) {
      const int64_t i32 = (int64_t) item_ct1.get_group(0);
      const int64_t i3  = i32 / ne2;
      const int64_t i2  = i32 % ne2;
      const int64_t i1  = (int64_t) item_ct1.get_group(1);

      const int64_t o0 = dim == 0 ? ne00 : 0;
      const int64_t o1 = dim == 1 ? ne01 : 0;
      const int64_t o2 = dim == 2 ? ne02 : 0;
      const int64_t o3 = dim == 3 ? ne03 : 0;

      const int64_t i0_step  = tiles0 * block_ne0;
      const int64_t i0_start = (int64_t) item_ct1.get_global_id(2);
      const bool    in_src0_outer = (i1 < ne01 && i2 < ne02 && i3 < ne03);

      for (int64_t i0 = i0_start; i0 < ne0; i0 += i0_step) {
          const T * x = (in_src0_outer && i0 < ne00)
              ? (const T *) (src0 + (uint64_t) i3 * nb03 + (uint64_t) i2 * nb02 + (uint64_t) i1 * nb01 + (uint64_t) i0 * nb00)
              : (const T *) (src1 + (uint64_t) (i3 - o3) * nb13 + (uint64_t) (i2 - o2) * nb12 +
                                    (uint64_t) (i1 - o1) * nb11 + (uint64_t) (i0 - o0) * nb10);
          T * y = (T *) (dst + (uint64_t) i3 * nb3 + (uint64_t) i2 * nb2 + (uint64_t) i1 * nb1 + (uint64_t) i0 * nb0);
          *y = *x;
      }
  });
}

template <typename T>
void concat_impl_sycl(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor *  src0   = dst->src[0];
    const ggml_tensor *  src1   = dst->src[1];
    queue_ptr            stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const T * src0_d = (const T *) src0->data;
        const T * src1_d = (const T *) src1->data;
        T * dst_d = (T *) dst->data;
        size_t type_size = elem_size(dst->type);
        if (dim != 3) {
            for (int i3 = 0; i3 < dst->ne[3]; i3++) {
                concat_T_sycl<T>(src0_d + i3 * (src0->nb[3] / type_size), src1_d + i3 * (src1->nb[3] / type_size),
                                dst_d + i3 * (dst->nb[3] / type_size), src0->ne[0], src0->ne[1], src0->ne[2], dst->ne[0],
                                dst->ne[1], dst->ne[2], dim, stream);
            }
        } else {
            const size_t size0 = ggml_nbytes(src0);
            const size_t size1 = ggml_nbytes(src1);

            ggml_sycl_memcpy_d2d(stream, dst_d, src0_d, size0);
            ggml_sycl_memcpy_d2d(stream, dst_d + size0 / type_size, src1_d, size1);
        }
    } else {
        concat_T_sycl_non_cont<T>(stream, (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                                 src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src0->nb[0], src0->nb[1],
                                 src0->nb[2], src0->nb[3], src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                                 src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3], dst->ne[0], dst->ne[1], dst->ne[2],
                                 dst->ne[3], dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3], dim);
    }
}

template <typename block_t, int qk, ggml_type qtype>
static void concat_impl_q_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    queue_ptr           stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == qtype);
    GGML_ASSERT(src1->type == qtype);
    GGML_ASSERT(dst->type == qtype);
    GGML_ASSERT(src0->ne[0] % qk == 0);
    GGML_ASSERT(src1->ne[0] % qk == 0);
    GGML_ASSERT(dst->ne[0] % qk == 0);

    const int ne00_blk = src0->ne[0] / qk;
    const int ne0_blk  = dst->ne[0] / qk;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const block_t * src0_d = (const block_t *) src0->data;
        const block_t * src1_d = (const block_t *) src1->data;
        block_t * dst_d        = (block_t *) dst->data;
        const size_t type_size = sizeof(block_t);

        if (dim != 3) {
            for (int i3 = 0; i3 < dst->ne[3]; i3++) {
                concat_T_sycl<block_t>(
                    src0_d + i3 * (src0->nb[3] / type_size),
                    src1_d + i3 * (src1->nb[3] / type_size),
                    dst_d + i3 * (dst->nb[3] / type_size),
                    ne00_blk, src0->ne[1], src0->ne[2], ne0_blk,
                    dst->ne[1], dst->ne[2], dim, stream);
            }
        } else {
            const size_t size0 = ggml_nbytes(src0);
            const size_t size1 = ggml_nbytes(src1);

            ggml_sycl_memcpy_d2d(stream, dst_d, src0_d, size0);
            ggml_sycl_memcpy_d2d(stream, (char *) dst_d + size0, src1_d, size1);
        }
    } else {
        concat_T_sycl_non_cont<block_t>(
            stream, (const char *) src0->data, (const char *) src1->data,
            (char *) dst->data,
            ne00_blk, src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            src1->ne[0] / qk, src1->ne[1], src1->ne[2], src1->ne[3],
            src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
            ne0_blk, dst->ne[1], dst->ne[2], dst->ne[3],
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3], dim);
    }
}

void ggml_sycl_op_concat(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {

    switch (dst->type) {
    case GGML_TYPE_F32:
        concat_impl_sycl<float>(ctx, dst);
        break;
    case GGML_TYPE_F16:
        concat_impl_sycl<sycl::half>(ctx, dst);
        break;
#ifdef GGML_SYCL_HAS_BF16
    case GGML_TYPE_BF16:
        concat_impl_sycl<sycl::ext::oneapi::bfloat16>(ctx, dst);
        break;
#endif
    case GGML_TYPE_I32:
        concat_impl_sycl<int32_t>(ctx, dst);
        break;
    case GGML_TYPE_I16:
        concat_impl_sycl<int16_t>(ctx, dst);
        break;
    case GGML_TYPE_I64:
        concat_impl_sycl<int64_t>(ctx, dst);
        break;
    case GGML_TYPE_I8:
        concat_impl_sycl<int8_t>(ctx, dst);
        break;
    case GGML_TYPE_Q4_0:
        concat_impl_q_sycl<block_q4_0, QK4_0, GGML_TYPE_Q4_0>(ctx, dst);
        break;
    case GGML_TYPE_Q4_1:
        concat_impl_q_sycl<block_q4_1, QK4_1, GGML_TYPE_Q4_1>(ctx, dst);
        break;
    case GGML_TYPE_Q5_0:
        concat_impl_q_sycl<block_q5_0, QK5_0, GGML_TYPE_Q5_0>(ctx, dst);
        break;
    case GGML_TYPE_Q5_1:
        concat_impl_q_sycl<block_q5_1, QK5_1, GGML_TYPE_Q5_1>(ctx, dst);
        break;
    case GGML_TYPE_Q8_0:
        concat_impl_q_sycl<block_q8_0, QK8_0, GGML_TYPE_Q8_0>(ctx, dst);
        break;
    default:
        fprintf(stderr, "%s: unsupported types: dst: %s\n", __func__, ggml_type_name(dst->type));
        GGML_ASSERT(false);
    }
}
