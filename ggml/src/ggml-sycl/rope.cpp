#include "rope.hpp"
#include "convert.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml.h"

struct rope_corr_dims {
    float v[2];
};

struct mrope_sections {
    int v[4];
};

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / sycl::max(0.001f, high - low);
    return 1.0f - sycl::min(1.0f, sycl::max(0.0f, y));
}

template <bool forward>
static void rope_yarn(const float theta_extrap, const float freq_scale,
                      const rope_corr_dims corr_dims, const int64_t i0,
                      const float ext_factor, float mscale, float &cos_theta,
                      float &sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix =
            rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        mscale *= 1.0f + 0.1f * sycl::log(1.0f / freq_scale);
    }
    float cos_raw = 0.0f;
    const float sin_raw = sycl::sincos(theta, &cos_raw);
    cos_theta = cos_raw * mscale;
    sin_theta = sin_raw * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward>
static void rope_yarn_pos(const int32_t pos_val, const float iw_pair,
                          const float freq_factor, const float theta_scale,
                          const double theta_scale_d, const float freq_scale,
                          const rope_corr_dims corr_dims, const int64_t i0,
                          const float ext_factor, float mscale,
                          float & cos_theta, float & sin_theta) {
    if (pos_val > -16384 && pos_val < 16384) {
        const float theta_base = (float) pos_val * sycl::exp2(iw_pair * theta_scale);
        rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, i0,
                           ext_factor, mscale, cos_theta, sin_theta);
        return;
    }
    const double theta_extrap_d =
        ((double) pos_val * sycl::exp2((double) iw_pair * theta_scale_d)) / (double) freq_factor;
    double theta_d = (double) freq_scale * theta_extrap_d;
    if (ext_factor != 0.0f) {
        const double ramp_mix =
            (double) rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * (double) ext_factor;
        theta_d = theta_d * (1.0 - ramp_mix) + theta_extrap_d * ramp_mix;
        mscale *= 1.0f + 0.1f * sycl::log(1.0f / freq_scale);
    }
    constexpr double two_pi = 6.283185307179586476925286766559;
    const float theta_red = (float) (theta_d - two_pi * sycl::rint(theta_d / two_pi));
    float cos_raw = 0.0f;
    const float sin_raw = sycl::sincos(theta_red, &cos_raw);
    cos_theta = cos_raw * mscale;
    sin_theta = (forward ? sin_raw : -sin_raw) * mscale;
}

template <bool forward, bool has_ff, typename T, typename D>
static void rope_norm(const T *x, D *dst, const int ne00, const int ne01,
                      const int ne02, const int s01, const int s02,
                      const int s03, const int s1, const int s2, const int s3,
                      const int n_dims, const int n_offs, const int32_t *pos,
                      const float freq_scale, const float ext_factor,
                      const float attn_factor, const rope_corr_dims corr_dims,
                      const float theta_scale, const double theta_scale_d, const float *freq_factors,
                      const int64_t *row_indices, const int set_rows_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int64_t idst = (int64_t) i0 + (int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3;
    const int64_t ix = (int64_t) i0 + (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;

    if (set_rows_stride != 0) {
        idst = (int64_t) i1 * s1 + i0;
        idst += (int64_t) row_indices[i2] * set_rows_stride;
    }

    const auto &store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            sycl::float2 v = sycl::float2(x0, x1);
            ggml_sycl_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<sycl::half, D>) {
            sycl::half2 v = sycl::half2(x0, x1);
            ggml_sycl_memcpy_1<4>(dst + idst, &v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        store_coaelsced(x[ix + 0], x[ix + 1]);
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn_pos<forward>(pos[i2], iw * 0.5f, freq_factor, theta_scale, theta_scale_d,
                           freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + 1];

    store_coaelsced(x0 * cos_theta - x1 * sin_theta,
                    x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static void rope_neox(const T *x, D *dst, const int ne00, const int ne01,
                      const int ne02, const int s01, const int s02,
                      const int s03, const int s1, const int s2, const int s3,
                      const int n_dims, const int n_offs, const int32_t *pos,
                      const float freq_scale, const float ext_factor,
                      const float attn_factor, const rope_corr_dims corr_dims,
                      const float theta_scale, const double theta_scale_d, const float *freq_factors,
                      const int64_t *row_indices, const int set_rows_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int64_t idst = (int64_t) i0 / 2 + (int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3;
    const int64_t ix = (int64_t) i0 / 2 + (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;

    if (set_rows_stride != 0) {
        idst = (int64_t) i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        dst[idst + i0 / 2 + 0] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn_pos<forward>(pos[i2], iw * 0.5f, freq_factor, theta_scale, theta_scale_d,
                           freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs / 2 + 0];
    const float x1 = x[ix + n_offs / 2 + n_dims / 2];

    dst[idst + n_offs / 2 + 0] = ggml_sycl_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs / 2 + n_dims / 2] = ggml_sycl_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T>
static void rope_multi(const T *x, T *dst, const int ne00, const int ne01,
                       const int ne02, const int s01, const int s02,
                       const int s03, const int s1, const int s2, const int s3,
                       const int n_dims, const int n_offs, const int32_t *pos,
                       const float freq_scale, const float ext_factor,
                       const float attn_factor, const rope_corr_dims corr_dims,
                       const float theta_scale, const double theta_scale_d, const float *freq_factors,
                       const mrope_sections sections, const bool is_imrope) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int64_t idst = (int64_t) i0 / 2 + (int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3;
    const int64_t ix = (int64_t) i0 / 2 + (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        dst[idst + i0 / 2 + 0] = x[ix + i0 / 2 + 0];
        dst[idst + i0 / 2 + 1] = x[ix + i0 / 2 + 1];

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const int sect_dims =
        sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (iw / 2) % sect_dims;

    int32_t pos_val = 0;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) { // h
            pos_val = pos[i2 + ne02 * 1];
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) { // w
            pos_val = pos[i2 + ne02 * 2];
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) { // t
            pos_val = pos[i2];
        } else {
            pos_val = pos[i2 + ne02 * 3];
        }
    } else {
        if (sector < sections.v[0]) {
            pos_val = pos[i2];
        } else if (sector >= sections.v[0] && sector < sec_w) {
            pos_val = pos[i2 + ne02 * 1];
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            pos_val = pos[i2 + ne02 * 2];
        } else if (sector >= sec_w + sections.v[2]) {
            pos_val = pos[i2 + ne02 * 3];
        }
    }

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn_pos<forward>(pos_val, iw * 0.5f, freq_factor, theta_scale, theta_scale_d,
                           freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs / 2 + 0];
    const float x1 = x[ix + n_offs / 2 + n_dims / 2];

    dst[idst + n_offs / 2 + 0] = x0 * cos_theta - x1 * sin_theta;
    dst[idst + n_offs / 2 + n_dims / 2] = x0 * sin_theta + x1 * cos_theta;
}

template <bool forward, bool has_ff, typename T>
static void rope_vision(const T *x, T *dst, const int ne00, const int ne01,
                        const int ne02, const int s01, const int s02,
                        const int s03, const int s1, const int s2, const int s3,
                        const int n_dims, const int32_t *pos,
                        const float freq_scale, const float ext_factor,
                        const float attn_factor, const rope_corr_dims corr_dims,
                        const float theta_scale, const double theta_scale_d, const float *freq_factors,
                        const mrope_sections sections) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int64_t idst = (int64_t) i0 / 2 + (int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3;
    const int64_t ix = (int64_t) i0 / 2 + (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;

    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (i0 / 2) % sect_dims;

    int32_t pos_val = 0;
    int     p       = 0;
    if (sector < sections.v[0]) {
        p = sector;
        pos_val = pos[i2];
    } else if (sector >= sections.v[0] && sector < sec_w) {
        p = sector - sections.v[0];
        pos_val = pos[i2 + ne02];
    }

    const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn_pos<forward>(pos_val, (float) p, freq_factor, theta_scale, theta_scale_d,
                           freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims];

    dst[idst + 0] = x0 * cos_theta - x1 * sin_theta;
    dst[idst + n_dims] = x0 * sin_theta + x1 * cos_theta;
}

template <bool forward, typename T, typename D>
static void
rope_norm_sycl(const T *x, D *dst, const int ne00, const int ne01,
               const int ne02, const int s01, const int s02, const int s03,
               const int s1, const int s2, const int s3, const int n_dims,
               const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
               const float freq_base, const float ext_factor,
               const float attn_factor, const rope_corr_dims corr_dims,
               const float *freq_factors, const int64_t *row_indices,
               const int set_rows_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = (-2.0f / (float) n_dims) * std::log2(freq_base);
    const double theta_scale_d = (-2.0 / (double) n_dims) * std::log2((double) freq_base);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_norm<forward, false>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, row_indices, set_rows_stride);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_norm<forward, true>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, row_indices, set_rows_stride);
            });
    }
}

template <bool forward, typename T, typename D>
static void
rope_neox_sycl(const T *x, D *dst, const int ne00, const int ne01,
               const int ne02, const int s01, const int s02, const int s03,
               const int s1, const int s2, const int s3, const int n_dims,
               const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
               const float freq_base, const float ext_factor,
               const float attn_factor, const rope_corr_dims corr_dims,
               const float *freq_factors, const int64_t *row_indices,
               const int set_rows_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = (-2.0f / (float) n_dims) * std::log2(freq_base);
    const double theta_scale_d = (-2.0 / (double) n_dims) * std::log2((double) freq_base);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_neox<forward, false>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, row_indices, set_rows_stride);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_neox<forward, true>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, row_indices, set_rows_stride);
            });
    }
}

template <bool forward, typename T>
static void
rope_multi_sycl(const T *x, T *dst, const int ne00, const int ne01,
                const int ne02, const int s01, const int s02, const int s03,
                const int s1, const int s2, const int s3, const int n_dims,
                const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
                const float freq_base, const float ext_factor,
                const float attn_factor, const rope_corr_dims corr_dims,
                const float *freq_factors, const mrope_sections sections,
                const bool is_imrope, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = (-2.0f / (float) n_dims) * std::log2(freq_base);
    const double theta_scale_d = (-2.0 / (double) n_dims) * std::log2((double) freq_base);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_multi<forward, false, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, sections, is_imrope);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_multi<forward, true, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, sections, is_imrope);
            });
    }
}

template <bool forward, typename T>
static void
rope_vision_sycl(const T *x, T *dst, const int ne00, const int ne01,
                 const int ne02, const int s01, const int s02, const int s03,
                 const int s1, const int s2, const int s3, const int n_dims,
                 const int nr, const int32_t *pos, const float freq_scale,
                 const float freq_base, const float ext_factor,
                 const float attn_factor, const rope_corr_dims corr_dims,
                 const float *freq_factors, const mrope_sections sections,
                 dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = (-2.0f / (float) n_dims) * std::log2(freq_base);
    const double theta_scale_d = (-2.0 / (double) n_dims) * std::log2((double) freq_base);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_vision<forward, false, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, sections);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_vision<forward, true, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, theta_scale_d, freq_factors, sections);
            });
    }
}

template <bool forward>
void ggml_sycl_op_rope_impl(ggml_backend_sycl_context &ctx, ggml_tensor *dst,
                            const ggml_tensor *set_rows = nullptr) {
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    const ggml_tensor *src2 = dst->src[2];

    const float *src0_d = (const float *)src0->data;
    const float *src1_d = (const float *)src1->data;

    void *dst_d = dst->data;
    const int64_t *row_indices = nullptr;
    ggml_type dst_type = dst->type;
    int set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d = set_rows->data;
        row_indices = (const int64_t *)set_rows->src[1]->data;
        dst_type = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type ||
                (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    const int n_dims = ((int32_t *)dst->op_params)[1];
    const int mode = ((int32_t *)dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *)dst->op_params)[4];
    const int n_offs = ((int32_t *)dst->op_params)[15];
    mrope_sections sections;

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base, (int32_t *)dst->op_params + 5, sizeof(float));
    memcpy(&freq_scale, (int32_t *)dst->op_params + 6, sizeof(float));
    memcpy(&ext_factor, (int32_t *)dst->op_params + 7, sizeof(float));
    memcpy(&attn_factor, (int32_t *)dst->op_params + 8, sizeof(float));
    memcpy(&beta_fast, (int32_t *)dst->op_params + 9, sizeof(float));
    memcpy(&beta_slow, (int32_t *)dst->op_params + 10, sizeof(float));
    memcpy(&sections.v, (int32_t *)dst->op_params + 11, sizeof(int) * 4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 ||
                    sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00 / 2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t *pos = (const int32_t *)src1_d;

    const float *freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *)src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast,
                             beta_slow, ggml_rope_get_truncate(dst), corr_dims.v);

    // compute
    if (is_neox) {
        GGML_SYCL_DEBUG("%s: neox path\n", __func__);
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_sycl<forward, float, float>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_sycl<forward, float, sycl::half>(
                (const float *)src0_d, (sycl::half *)dst_d, ne00, ne01, ne02,
                s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_sycl<forward, sycl::half, sycl::half>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else if (is_mrope && !is_vision) {
        GGML_SYCL_DEBUG("%s: mrope path\n", __func__);
        if (src0->type == GGML_TYPE_F32) {
            rope_multi_sycl<forward>((const float *)src0_d, (float *)dst_d,
                                     ne00, ne01, ne02, s01, s02, s03, s1, s2,
                                     s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                     ext_factor, attn_factor, corr_dims,
                                     freq_factors, sections, is_imrope, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_multi_sycl<forward>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, is_imrope, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else if (is_vision) {
        GGML_SYCL_DEBUG("%s: vision path\n", __func__);
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_sycl<forward>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, sections,
                stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_sycl<forward>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else {
        GGML_SYCL_DEBUG("%s: norm path\n", __func__);
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_sycl<forward, float, float>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_sycl<forward, float, sycl::half>(
                (const float *)src0_d, (sycl::half *)dst_d, ne00, ne01, ne02,
                s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_sycl<forward, sycl::half, sycl::half>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    }
}

void ggml_sycl_rope(ggml_backend_sycl_context &ctx, ggml_tensor *dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    ggml_sycl_op_rope_impl<true>(ctx, dst);
}

void ggml_sycl_rope_back(ggml_backend_sycl_context &ctx, ggml_tensor *dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    ggml_sycl_op_rope_impl<false>(ctx, dst);
}

void ggml_sycl_rope_fused(ggml_backend_sycl_context &ctx, ggml_tensor *rope,
                          ggml_tensor *set_rows) {
    scope_op_debug_print scope_dbg_print(__func__, rope, /*num_src=*/3);
    ggml_sycl_op_rope_impl<true>(ctx, rope, set_rows);
}

template <typename T, bool has_ff>
static void kpool_rms_norm_mul_rope_set_rows_sycl(
        const T * __restrict__ src_cache,
        const int32_t * __restrict__ src_idxs,
        T * __restrict__ dst_cache,
        const int64_t * __restrict__ dst_idxs,
        const float * __restrict__ norm_w,
        const int32_t * __restrict__ pos,
        const float * __restrict__ freq_factors,
        const int ncols,
        const int n_new,
        const int kpool,
        const int64_t s_src1,
        const int64_t s_dst1,
        const float scale_val,
        const float eps,
        const int n_dims,
        const float freq_scale,
        const float ext_factor,
        const float attn_factor,
        const rope_corr_dims corr_dims,
        const float theta_scale,
        const double theta_scale_d,
        const mrope_sections sections,
        const bool is_neox,
        const bool is_mrope,
        const bool is_imrope,
        queue_ptr stream) {
    constexpr int block_size = 256;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_row_acc(sycl::range<1>(std::is_same_v<T, block_q8_0> ? ncols : 1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_new * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int pool = item_ct1.get_group(0);
                const int tid  = item_ct1.get_local_id(0);
                if (pool >= n_new) {
                    return;
                }

                const int  i0     = 2 * tid;
                const bool active = i0 < ncols;
                int        ix0    = 0;
                int        ix1    = 0;
                float      v0     = 0.0f;
                float      v1     = 0.0f;

                if (active) {
                    if ((is_neox || is_mrope) && i0 < n_dims) {
                        ix0 = i0 / 2;
                        ix1 = i0 / 2 + n_dims / 2;
                    } else {
                        ix0 = i0;
                        ix1 = i0 + 1;
                    }
                    const int32_t * idxs_p = src_idxs + (int64_t) pool * kpool;
                    for (int p = 0; p < kpool; ++p) {
                        const T * row_p = src_cache + (int64_t) idxs_p[p] * s_src1;
                        float     a0    = 0.0f;
                        float     a1    = 0.0f;
                        if constexpr (std::is_same_v<T, block_q8_0>) {
                            const block_q8_0 & b0 = row_p[ix0 / QK8_0];
                            const block_q8_0 & b1 = row_p[ix1 / QK8_0];
                            a0 = (float) b0.qs[ix0 % QK8_0] * (float) b0.d;
                            a1 = (float) b1.qs[ix1 % QK8_0] * (float) b1.d;
                        } else {
                            a0 = (float) row_p[ix0];
                            a1 = (float) row_p[ix1];
                        }
                        v0 = (p == 0) ? a0 : (v0 + a0);
                        v1 = (p == 0) ? a1 : (v1 + a1);
                    }
                    v0 *= scale_val;
                    v1 *= scale_val;
                }

                float tmp = active ? (v0 * v0 + v1 * v1) : 0.0f;
                tmp = sycl::reduce_over_group(item_ct1.get_group(), tmp, sycl::plus<float>());
                const float norm_scale = sycl::rsqrt(tmp / (float) ncols + eps);

                float y0 = 0.0f;
                float y1 = 0.0f;
                if (active) {
                    y0 = norm_scale * v0 * norm_w[ix0];
                    y1 = norm_scale * v1 * norm_w[ix1];
                    if (i0 < n_dims) {
                        int pos_idx = pool;
                        if (is_mrope) {
                            const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
                            const int sec_w     = sections.v[0] + sections.v[1];
                            const int sector    = (i0 / 2) % sect_dims;
                            if (is_imrope) {
                                if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                                    pos_idx = pool + n_new * 1;
                                } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                                    pos_idx = pool + n_new * 2;
                                } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                                    pos_idx = pool;
                                } else {
                                    pos_idx = pool + n_new * 3;
                                }
                            } else {
                                if (sector < sections.v[0]) {
                                    pos_idx = pool;
                                } else if (sector < sec_w) {
                                    pos_idx = pool + n_new * 1;
                                } else if (sector < sec_w + sections.v[2]) {
                                    pos_idx = pool + n_new * 2;
                                } else {
                                    pos_idx = pool + n_new * 3;
                                }
                            }
                        }
                        const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;
                        float       cos_theta   = 1.0f;
                        float       sin_theta   = 0.0f;
                        rope_yarn_pos<true>(pos[pos_idx], i0 * 0.5f, freq_factor, theta_scale, theta_scale_d,
                                            freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);
                        const float x0 = y0;
                        y0 = x0 * cos_theta - y1 * sin_theta;
                        y1 = x0 * sin_theta + y1 * cos_theta;
                    }
                }

                T * dst_row = dst_cache + (int64_t) dst_idxs[pool] * s_dst1;
                if constexpr (std::is_same_v<T, block_q8_0>) {
                    if (active) {
                        s_row_acc[ix0] = y0;
                        s_row_acc[ix1] = y1;
                    }
                    sycl::group_barrier(item_ct1.get_group());
                    const int n_q8_blocks = ncols / QK8_0;
                    if constexpr (WARP_SIZE == 16) {
                        const auto sg   = item_ct1.get_sub_group();
                        const int  lane = tid & (WARP_SIZE - 1);
                        for (int blk_idx = tid / WARP_SIZE; blk_idx < n_q8_blocks; blk_idx += block_size / WARP_SIZE) {
                            const int   base = blk_idx * QK8_0 + lane * 2;
                            const float qv0  = s_row_acc[base + 0];
                            const float qv1  = s_row_acc[base + 1];
                            float       amax = sycl::fmax(sycl::fabs(qv0), sycl::fabs(qv1));
                            amax             = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                            const float d    = amax / 127.0f;
                            const float id   = d != 0.0f ? 127.0f / amax : 0.0f;
                            block_q8_0 & blk = dst_row[blk_idx];
                            if (lane == 0) {
                                blk.d = sycl::half(d);
                            }
                            const int8_t iq0 = static_cast<int8_t>(sycl::clamp(sycl::rint(qv0 * id), -127.0f, 127.0f));
                            const int8_t iq1 = static_cast<int8_t>(sycl::clamp(sycl::rint(qv1 * id), -127.0f, 127.0f));
                            reinterpret_cast<uint16_t *>(blk.qs)[lane] =
                                static_cast<uint16_t>(static_cast<uint8_t>(iq0)) |
                                (static_cast<uint16_t>(static_cast<uint8_t>(iq1)) << 8);
                        }
                    } else if (tid < n_q8_blocks) {
                        const int base = tid * QK8_0;
                        float     amax = 0.0f;
                        for (int k = 0; k < QK8_0; ++k) {
                            amax = sycl::fmax(amax, sycl::fabs(s_row_acc[base + k]));
                        }
                        const float d  = amax / 127.0f;
                        const float id = d != 0.0f ? 127.0f / amax : 0.0f;
                        block_q8_0 & blk = dst_row[tid];
                        blk.d = sycl::half(d);
                        for (int k = 0; k < QK8_0; ++k) {
                            blk.qs[k] = static_cast<int8_t>(sycl::clamp(sycl::rint(s_row_acc[base + k] * id), -127.0f, 127.0f));
                        }
                    }
                } else {
                    if (active) {
                        dst_row[ix0] = (T) y0;
                        dst_row[ix1] = (T) y1;
                    }
                }
            });
    });
}

void ggml_sycl_op_kpool_rms_norm_mul_rope_set_rows(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * src_cache,
        const ggml_tensor * src_idxs,
        int kpool,
        float scale_val,
        const ggml_tensor * rms,
        const ggml_tensor * norm_w,
        const ggml_tensor * rope,
        ggml_tensor * sr) {
    scope_op_debug_print scope_dbg_print(__func__, sr, /*num_src=*/2);

    const int     ncols  = (int) src_cache->ne[0];
    const int     n_new  = (int) sr->src[1]->ne[0];
    const int64_t s_src1 = src_cache->nb[1] / ggml_type_size(src_cache->type);
    const int64_t s_dst1 = sr->nb[1] / ggml_type_size(sr->type);

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));

    const int   n_dims     = ((const int32_t *) rope->op_params)[1];
    const int   mode       = ((const int32_t *) rope->op_params)[2];
    const int   n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    float       freq_base;
    float       freq_scale;
    float       ext_factor;
    float       attn_factor;
    float       beta_fast;
    float       beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             ggml_rope_get_truncate(rope), corr_dims.v);
    const float theta_scale = (-2.0f / (float) n_dims) * std::log2(freq_base);
    const double theta_scale_d = (-2.0 / (double) n_dims) * std::log2((double) freq_base);

    const int32_t * pos          = static_cast<const int32_t *>(rope->src[1]->data);
    const float *   freq_factors = rope->src[2] != nullptr ? static_cast<const float *>(rope->src[2]->data) : nullptr;

    queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const auto launch = [&](auto dummy, auto has_ff_c) {
        using T = decltype(dummy);
        kpool_rms_norm_mul_rope_set_rows_sycl<T, decltype(has_ff_c)::value>(
            static_cast<const T *>(src_cache->data),
            static_cast<const int32_t *>(src_idxs->data),
            static_cast<T *>(sr->data),
            static_cast<const int64_t *>(sr->src[1]->data),
            static_cast<const float *>(norm_w->data),
            pos, freq_factors, ncols, n_new, kpool, s_src1, s_dst1,
            scale_val, eps, n_dims, freq_scale, ext_factor, attn_factor,
            corr_dims, theta_scale, theta_scale_d, sections, is_neox, is_mrope, is_imrope, stream);
    };

    if (src_cache->type == GGML_TYPE_Q8_0) {
        if (freq_factors != nullptr) {
            launch(block_q8_0{}, std::true_type{});
        } else {
            launch(block_q8_0{}, std::false_type{});
        }
    } else {
        if (freq_factors != nullptr) {
            launch(sycl::half{}, std::true_type{});
        } else {
            launch(sycl::half{}, std::false_type{});
        }
    }
}

template <bool has_norm, bool has_mul, bool has_ff, typename T, typename D>
static void rms_norm_mul_rope_sycl(
        const T * __restrict__ x,
        D * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int nchannels,
        const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * __restrict__ mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const int mul_ncols, const int mul_nrows,
        const int mul_nchannels, const int mul_nsamples,
        const int n_dims,
        const int32_t * __restrict__ pos,
        const float freq_scale,
        const float ext_factor,
        const float attn_factor,
        const rope_corr_dims corr_dims,
        const float theta_scale,
        const double theta_scale_d,
        const float * __restrict__ freq_factors,
        const mrope_sections sections,
        const int64_t * __restrict__ row_indices,
        const int64_t set_rows_stride,
        const bool is_neox,
        const bool is_mrope,
        const bool is_imrope,
        queue_ptr stream) {
    constexpr int block_size = 128;
    const sycl::range<3> global_dims((size_t) nsamples, (size_t) nchannels, (size_t) nrows * block_size);
    const sycl::range<3> block_dims(1, 1, block_size);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_row_acc(sycl::range<1>(std::is_same_v<D, block_q8_0> ? ncols : 1), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(global_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int sample  = item_ct1.get_group(0);
                const int channel = item_ct1.get_group(1);
                const int row     = item_ct1.get_group(2);
                const int tid     = item_ct1.get_local_id(2);

                const T * xc = x + sample * s03 + channel * s02 + row * s01;

                const bool mul_exact_cols = (mul_ncols == ncols);
                const bool one_pass       = (ncols <= 2 * block_size);
                const bool same_pair_idx  = !(is_neox || is_mrope);

                float norm_scale = 1.0f;
                float cached_v0  = 0.0f;
                float cached_v1  = 0.0f;
                if constexpr (has_norm) {
                    float sum_sq = 0.0f;
                    for (int i0 = 2 * tid; i0 < ncols; i0 += 2 * block_size) {
                        float v0, v1;
                        if constexpr (std::is_same_v<T, float>) {
                            if ((s01 & 1) == 0 && (s02 & 1) == 0 && (s03 & 1) == 0 && (((uintptr_t) x & 7u) == 0)) {
                                const sycl::float2 v2 = *reinterpret_cast<const sycl::float2 *>(xc + i0);
                                v0 = v2.x();
                                v1 = v2.y();
                            } else {
                                v0 = xc[i0 + 0];
                                v1 = xc[i0 + 1];
                            }
                        } else {
                            v0 = (float) xc[i0 + 0];
                            v1 = (float) xc[i0 + 1];
                        }
                        if (one_pass && same_pair_idx) {
                            cached_v0 = v0;
                            cached_v1 = v1;
                        }
                        sum_sq += v0 * v0 + v1 * v1;
                    }
                    sum_sq = sycl::reduce_over_group(item_ct1.get_group(), sum_sq, sycl::plus<float>());
                    norm_scale = sycl::rsqrt(sum_sq / (float) ncols + eps);
                }

                const float * mulc = nullptr;
                if constexpr (has_mul) {
                    const int mr = row     % mul_nrows;
                    const int mc = channel % mul_nchannels;
                    const int ms = sample  % mul_nsamples;
                    mulc = mul + ms * mul_s03 + mc * mul_s02 + mr * mul_s01;
                }

                D * dstc = nullptr;
                if constexpr (!std::is_same_v<D, block_q8_0>) {
                    if (row_indices != nullptr) {
                        dstc = dst + row_indices[channel] * set_rows_stride + row * ncols;
                    } else {
                        dstc = dst + sample * s3 + channel * s2 + row * s1;
                    }
                }

                const int32_t pos_ch = (!is_mrope) ? pos[channel] : 0;

                for (int i0 = 2 * tid; i0 < ncols; i0 += 2 * block_size) {
                    int ix0 = 0;
                    int ix1 = 0;
                    float x0;
                    float x1;
                    if ((is_neox || is_mrope) && i0 < n_dims) {
                        ix0 = i0 / 2;
                        ix1 = i0 / 2 + n_dims / 2;
                        x0  = norm_scale * (float) xc[ix0];
                        x1  = norm_scale * (float) xc[ix1];
                    } else {
                        ix0 = i0 + 0;
                        ix1 = i0 + 1;
                        if constexpr (has_norm) {
                            if (one_pass && same_pair_idx) {
                                x0 = norm_scale * cached_v0;
                                x1 = norm_scale * cached_v1;
                            } else {
                                x0 = norm_scale * (float) xc[ix0];
                                x1 = norm_scale * (float) xc[ix1];
                            }
                        } else {
                            x0 = (float) xc[ix0];
                            x1 = (float) xc[ix1];
                        }
                    }

                    if constexpr (has_mul) {
                        x0 *= mulc[mul_exact_cols ? ix0 : (ix0 % mul_ncols)];
                        x1 *= mulc[mul_exact_cols ? ix1 : (ix1 % mul_ncols)];
                    }

                    if (i0 < n_dims) {
                        int32_t pos_val = pos_ch;
                        if (is_mrope) {
                            int pos_idx = channel;
                            const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
                            const int sec_w     = sections.v[0] + sections.v[1];
                            const int sector    = (i0 / 2) % sect_dims;
                            if (is_imrope) {
                                if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                                    pos_idx = channel + nchannels * 1;
                                } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                                    pos_idx = channel + nchannels * 2;
                                } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                                    pos_idx = channel;
                                } else {
                                    pos_idx = channel + nchannels * 3;
                                }
                            } else {
                                if (sector < sections.v[0]) {
                                    pos_idx = channel;
                                } else if (sector < sec_w) {
                                    pos_idx = channel + nchannels * 1;
                                } else if (sector < sec_w + sections.v[2]) {
                                    pos_idx = channel + nchannels * 2;
                                } else {
                                    pos_idx = channel + nchannels * 3;
                                }
                            }
                            pos_val = pos[pos_idx];
                        }
                        const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;
                        float       cos_theta   = 1.0f;
                        float       sin_theta   = 0.0f;
                        rope_yarn_pos<true>(pos_val, i0 * 0.5f, freq_factor, theta_scale, theta_scale_d,
                                            freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);
                        const float rx0 = x0;
                        x0 = rx0 * cos_theta - x1 * sin_theta;
                        x1 = rx0 * sin_theta + x1 * cos_theta;
                    }

                    if constexpr (std::is_same_v<D, block_q8_0>) {
                        s_row_acc[ix0] = x0;
                        s_row_acc[ix1] = x1;
                    } else {
                        dstc[ix0] = (D) x0;
                        dstc[ix1] = (D) x1;
                    }
                }

                if constexpr (std::is_same_v<D, block_q8_0>) {
                    sycl::group_barrier(item_ct1.get_group());
                    block_q8_0 * dst_q       = dst + row_indices[channel] * set_rows_stride + row * (ncols / QK8_0);
                    const int    n_q8_blocks = ncols / QK8_0;
                    if constexpr (WARP_SIZE == 16) {
                        const auto sg   = item_ct1.get_sub_group();
                        const int  lane = tid & (WARP_SIZE - 1);
                        for (int blk_idx = tid / WARP_SIZE; blk_idx < n_q8_blocks; blk_idx += block_size / WARP_SIZE) {
                            const int   base = blk_idx * QK8_0 + lane * 2;
                            const float qv0  = s_row_acc[base + 0];
                            const float qv1  = s_row_acc[base + 1];
                            float       amax = sycl::fmax(sycl::fabs(qv0), sycl::fabs(qv1));
                            amax             = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                            const float d    = amax / 127.0f;
                            const float id   = d != 0.0f ? 127.0f / amax : 0.0f;
                            block_q8_0 & blk = dst_q[blk_idx];
                            if (lane == 0) {
                                blk.d = sycl::half(d);
                            }
                            const int8_t iq0 = static_cast<int8_t>(sycl::clamp(sycl::rint(qv0 * id), -127.0f, 127.0f));
                            const int8_t iq1 = static_cast<int8_t>(sycl::clamp(sycl::rint(qv1 * id), -127.0f, 127.0f));
                            reinterpret_cast<uint16_t *>(blk.qs)[lane] =
                                static_cast<uint16_t>(static_cast<uint8_t>(iq0)) |
                                (static_cast<uint16_t>(static_cast<uint8_t>(iq1)) << 8);
                        }
                    } else if (tid < n_q8_blocks) {
                        const int base = tid * QK8_0;
                        float     amax = 0.0f;
                        for (int k = 0; k < QK8_0; ++k) {
                            amax = sycl::fmax(amax, sycl::fabs(s_row_acc[base + k]));
                        }
                        const float d  = amax / 127.0f;
                        const float id = d != 0.0f ? 127.0f / amax : 0.0f;
                        block_q8_0 & blk = dst_q[tid];
                        blk.d = sycl::half(d);
                        for (int k = 0; k < QK8_0; ++k) {
                            blk.qs[k] = static_cast<int8_t>(sycl::clamp(sycl::rint(s_row_acc[base + k] * id), -127.0f, 127.0f));
                        }
                    }
                }
            });
    });
}

void ggml_sycl_op_rms_norm_mul_rope_fused(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * rms_norm,
        const ggml_tensor * norm_w,
        ggml_tensor * rope,
        ggml_tensor * set_rows) {
    scope_op_debug_print scope_dbg_print(__func__, set_rows != nullptr ? set_rows : rope, /*num_src=*/3);

    const ggml_tensor * src0      = rms_norm != nullptr ? rms_norm->src[0] : rope->src[0];
    const ggml_tensor * dst_t     = set_rows != nullptr ? set_rows : rope;
    const int64_t       ncols     = src0->ne[0];
    const int64_t       nrows     = src0->ne[1];
    const int64_t       nchannels = src0->ne[2];
    const int64_t       nsamples  = src0->ne[3];

    const size_t  ts0 = ggml_type_size(src0->type);
    const int64_t s01 = src0->nb[1] / ts0;
    const int64_t s02 = src0->nb[2] / ts0;
    const int64_t s03 = src0->nb[3] / ts0;

    const size_t  ts_dst = ggml_type_size(rope->type);
    const int64_t s1     = rope->nb[1] / ts_dst;
    const int64_t s2     = rope->nb[2] / ts_dst;
    const int64_t s3     = rope->nb[3] / ts_dst;

    float eps = 0.0f;
    if (rms_norm != nullptr) {
        memcpy(&eps, rms_norm->op_params, sizeof(float));
    }

    const int64_t mul_s01 = norm_w != nullptr ? norm_w->nb[1] / sizeof(float) : 0;
    const int64_t mul_s02 = norm_w != nullptr ? norm_w->nb[2] / sizeof(float) : 0;
    const int64_t mul_s03 = norm_w != nullptr ? norm_w->nb[3] / sizeof(float) : 0;
    const int     mul_nc  = norm_w != nullptr ? (int) norm_w->ne[0] : 1;
    const int     mul_nr  = norm_w != nullptr ? (int) norm_w->ne[1] : 1;
    const int     mul_nch = norm_w != nullptr ? (int) norm_w->ne[2] : 1;
    const int     mul_ns  = norm_w != nullptr ? (int) norm_w->ne[3] : 1;

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             ggml_rope_get_truncate(rope), corr_dims.v);
    const float theta_scale = (-2.0f / (float) n_dims) * std::log2(freq_base);
    const double theta_scale_d = (-2.0 / (double) n_dims) * std::log2((double) freq_base);

    const int32_t * pos          = static_cast<const int32_t *>(rope->src[1]->data);
    const float *   freq_factors = rope->src[2] != nullptr ? static_cast<const float *>(rope->src[2]->data) : nullptr;
    const int64_t * row_indices  = set_rows != nullptr ? static_cast<const int64_t *>(set_rows->src[1]->data) : nullptr;
    const int64_t   sr_stride    = set_rows != nullptr ? (int64_t) (set_rows->nb[1] / ggml_type_size(set_rows->type)) : 0;

    queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const auto launch_typed = [&](auto src_dummy, auto dst_dummy, auto has_norm_c, auto has_mul_c, auto has_ff_c) {
        using T = decltype(src_dummy);
        using D = decltype(dst_dummy);
        rms_norm_mul_rope_sycl<decltype(has_norm_c)::value, decltype(has_mul_c)::value, decltype(has_ff_c)::value, T, D>(
            static_cast<const T *>(src0->data), static_cast<D *>(dst_t->data),
            (int) ncols, (int) nrows, (int) nchannels, (int) nsamples,
            s01, s02, s03, s1, s2, s3, eps,
            norm_w != nullptr ? static_cast<const float *>(norm_w->data) : nullptr,
            mul_s01, mul_s02, mul_s03, mul_nc, mul_nr, mul_nch, mul_ns,
            n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, theta_scale_d,
            freq_factors, sections, row_indices, sr_stride, is_neox, is_mrope, is_imrope, stream);
    };

    const auto dispatch_flags = [&](auto src_dummy, auto dst_dummy) {
        if (rms_norm != nullptr) {
            if (norm_w != nullptr) {
                if (freq_factors != nullptr) {
                    launch_typed(src_dummy, dst_dummy, std::true_type{}, std::true_type{}, std::true_type{});
                } else {
                    launch_typed(src_dummy, dst_dummy, std::true_type{}, std::true_type{}, std::false_type{});
                }
            } else {
                if (freq_factors != nullptr) {
                    launch_typed(src_dummy, dst_dummy, std::true_type{}, std::false_type{}, std::true_type{});
                } else {
                    launch_typed(src_dummy, dst_dummy, std::true_type{}, std::false_type{}, std::false_type{});
                }
            }
        } else {
            if (freq_factors != nullptr) {
                launch_typed(src_dummy, dst_dummy, std::false_type{}, std::false_type{}, std::true_type{});
            } else {
                launch_typed(src_dummy, dst_dummy, std::false_type{}, std::false_type{}, std::false_type{});
            }
        }
    };

    if (src0->type == GGML_TYPE_F32) {
        if (dst_t->type == GGML_TYPE_F32) {
            dispatch_flags(float{}, float{});
        } else if (dst_t->type == GGML_TYPE_F16) {
            dispatch_flags(float{}, sycl::half{});
        } else if (dst_t->type == GGML_TYPE_Q8_0) {
            dispatch_flags(float{}, block_q8_0{});
        } else {
            GGML_ABORT("rms_norm_mul_rope: unsupported dst type");
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (dst_t->type == GGML_TYPE_F16) {
            dispatch_flags(sycl::half{}, sycl::half{});
        } else if (dst_t->type == GGML_TYPE_Q8_0) {
            dispatch_flags(sycl::half{}, block_q8_0{});
        } else {
            GGML_ABORT("rms_norm_mul_rope: unsupported f16 dst type");
        }
    } else {
        GGML_ABORT("rms_norm_mul_rope: unsupported src type");
    }
}
