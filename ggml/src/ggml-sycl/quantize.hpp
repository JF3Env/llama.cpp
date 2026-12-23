/***************************************************************************
 *
 *  Copyright (C) 2025 Codeplay Software Ltd.
 *  Copyright (C) 2025 Intel Corporation
 *
 *  MIT License
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *  quantize.hpp
 *
 *  Description:
 *     Sycl backend specific quantization functions
 **************************************************************************/

#pragma once

#include <sycl/nd_item.hpp>

#include "ggml-sycl/dpct/helper.hpp"

template <int ElementsPerWI>
__dpct_inline__ static void quantize_q8_1_impl(const float * __restrict__ x,
                                               sycl::vec<int8_t, ElementsPerWI> & quantized_values, float & d,
                                               float & sum, const int row, const int col,
                                               const int num_blocks_per_row, const sycl::nd_item<2> & it) {
    const auto sg    = it.get_sub_group();
    const auto wi_id = sg.get_local_linear_id();

    const size_t float_ptr_offset =
        ((size_t) row * (size_t) num_blocks_per_row + (size_t) col) * QK8_1 + (size_t) ElementsPerWI * wi_id;
    const sycl::vec<float, ElementsPerWI> wi_f32_vals =
        *reinterpret_cast<const sycl::vec<float, ElementsPerWI> *>(x + float_ptr_offset);

    float amax = 0.0f;

#pragma unroll(ElementsPerWI)
    for (int i = 0; i < ElementsPerWI; i++) {
        amax = sycl::fmax(amax, sycl::fabs(wi_f32_vals[i]));
    }
    amax              = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    d                 = amax * (1.0f / 127.0f);
    const float r     = sycl::native::recip(amax);
    const float inv_d = amax == 0.0f ? 0.0f : 127.0f * (r * (2.0f - amax * r));

    int sum_q = 0;
#pragma unroll(ElementsPerWI)
    for (int i = 0; i < ElementsPerWI; i++) {
        const int8_t q      = (int8_t) sycl::clamp(sycl::rint(wi_f32_vals[i] * inv_d), -127.0f, 127.0f);
        quantized_values[i] = q;
        sum_q += q;
    }
    sum = d * (float) sycl::reduce_over_group(sg, sum_q, sycl::plus<int>());
}

// No op to control codepath in ggml_sycl_op_mul_mat
template <int ElementsPerWI> struct no_quantize_q8_1 {
    void operator()(const float *, void *, int, int, int, int, const sycl::nd_item<2> &) const {}
};

template <int ElementsPerWI> struct quantize_and_reorder_q8_1_soa {
    __dpct_inline__ void operator()(const float * __restrict__ x, void * reordered_q8_tensor, const int kx,
                                    const int kx_padded, const int row, const int col,
                                    const sycl::nd_item<2> & it) const {
        const auto sg    = it.get_sub_group();
        const auto wi_id = sg.get_local_linear_id();

        const int                        num_blocks_per_row = kx / QK8_1;
        sycl::vec<int8_t, ElementsPerWI> quantized_values;
        float                            d   = 0.0f;
        float                            sum = 0.0f;
        quantize_q8_1_impl<ElementsPerWI>(x, quantized_values, d, sum, row, col, num_blocks_per_row, it);

        const size_t row_offset = (size_t) row * (size_t) (kx_padded / QK8_1) * sizeof(block_q8_1);
        const size_t col_offset = (size_t) QK8_1 * (size_t) col + (size_t) wi_id * ElementsPerWI;

        auto quant_ptr = (int8_t *) ((char *) reordered_q8_tensor + row_offset + col_offset);
        *reinterpret_cast<sycl::vec<int8_t, ElementsPerWI> *>(quant_ptr) = quantized_values;

        auto ds_ptr = (sycl::half2 *) ((char *) reordered_q8_tensor + row_offset + kx + (size_t) col * sizeof(sycl::half2));
        if (wi_id == 0) {
            *ds_ptr = sycl::half2(sycl::half(d), sycl::half(sum));
        }
    }
};

template <int ElementsPerWI> struct quantize_q8_1 {
    __dpct_inline__ void operator()(const float * __restrict__ x, void * q8_tensor, const int kx, const int kx_padded,
                                    const int row, const int col, const sycl::nd_item<2> & it) const {
        const auto sg    = it.get_sub_group();
        const auto wi_id = sg.get_local_linear_id();

        const int                        num_blocks_per_row = kx / QK8_1;
        const int                        pitch              = kx_padded / QK8_1;
        sycl::vec<int8_t, ElementsPerWI> quantized_values;
        float                            d   = 0.0f;
        float                            sum = 0.0f;
        quantize_q8_1_impl<ElementsPerWI>(x, quantized_values, d, sum, row, col, num_blocks_per_row, it);

        block_q8_1 * quant_ptr = (block_q8_1 *) q8_tensor;
        const size_t block_id  = (size_t) col + (size_t) row * (size_t) pitch;

        int8_t * qs                                               = &(quant_ptr[block_id].qs[wi_id * ElementsPerWI]);
        *reinterpret_cast<sycl::vec<int8_t, ElementsPerWI> *>(qs) = quantized_values;
        if (wi_id == 0) {
            quant_ptr[block_id].ds = sycl::half2(sycl::half(d), sycl::half(sum));
        }
    }
};

template <template <int> typename quantize_f>
void quantize_row_q8_1_sycl(const float * x, void * vy, const int kx, const int ky, const int kx_padded,
                            dpct::queue_ptr stream) {
    static_assert(QK8_1 % WARP_SIZE == 0);
    if (kx <= 0 || ky <= 0) {
        return;
    }
    const int          num_blocks_per_row = kx / QK8_1;
    const std::size_t  total_blocks       = (std::size_t) ky * (std::size_t) num_blocks_per_row;
    const std::size_t  wg_x               = (total_blocks <= 128) ? std::size_t(WARP_SIZE) * 2 : std::size_t(WARP_SIZE) * 4;
    const std::size_t  global_x           = (((std::size_t) num_blocks_per_row * WARP_SIZE + wg_x - 1) / wg_x) * wg_x;

    stream->parallel_for(sycl::nd_range<2>({ (std::size_t) ky, global_x }, { 1, wg_x }),
                         [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             const int row = (int) it.get_group(0);
                             const int col = (int) (it.get_global_id(1) / WARP_SIZE);
                             if (col < num_blocks_per_row) {
                                 quantize_f<QK8_1 / WARP_SIZE>()(x, vy, kx, kx_padded, row, col, it);
                             }
                         });
}
