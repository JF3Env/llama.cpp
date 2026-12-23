#include <cfloat>
#include "convert.hpp"
#include "dmmv.hpp"
#include "mmvq.hpp"
#include "dequantize.hpp"
#include "presets.hpp"

#if defined(__INTEL_LLVM_COMPILER)
    #if __has_include(<sycl/ext/oneapi/bfloat16.hpp>)
        #include <sycl/ext/oneapi/bfloat16.hpp>
        #define GGML_SYCL_DMMV_HAS_BF16
    #endif
    #include <sycl/ext/intel/esimd.hpp>
    #include <sycl/ext/intel/experimental/esimd/memory.hpp>
    #include "esimd.hpp"
#endif

static void convert_f16(const void * vx, const int64_t ib, const int iqs, dfloat2 & v){
    const sycl::half *x = (const sycl::half *)vx;

    // automatic half -> float type cast if dfloat == float
    v.x() = x[ib + iqs + 0];
    v.y() = x[ib + iqs + 1];
}

#ifdef GGML_SYCL_DMMV_HAS_BF16
static void convert_bf16(const void * vx, const int64_t ib, const int iqs, dfloat2 & v){
    const sycl::ext::oneapi::bfloat16 *x = (const sycl::ext::oneapi::bfloat16 *)vx;

    // automatic bfloat16 -> float type cast if dfloat == float
    v.x() = x[ib + iqs + 0];
    v.y() = x[ib + iqs + 1];
}
#endif

static void convert_f32(const void * vx, const int64_t ib, const int iqs, dfloat2 & v){
    const float * x = (const float *) vx;

    // automatic half -> float type cast if dfloat == float
    v.x() = x[ib + iqs + 0];
    v.y() = x[ib + iqs + 1];
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel>
static void dequantize_mul_mat_vec(const void * __restrict__ vx, const dfloat * __restrict__ y, float * __restrict__ dst, const int ncols, const int nrows,
                                   const sycl::nd_item<3> &item_ct1) {
    // qk = quantized weights per x block
    // qr = number of quantized weights per data value in x block
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int tid = item_ct1.get_local_id(2);

    const int iter_stride = 2*GGML_SYCL_DMMV_X;
    const int vals_per_iter = iter_stride / WARP_SIZE; // num quantized vals per thread and i iter
    const int y_offset = qr == 1 ? 1 : qk/2;

// partial sum for each thread
#ifdef GGML_SYCL_F16
    sycl::half2 tmp = {0.0f, 0.0f}; // two sums for f16 to take advantage of half2 intrinsics
#else
    float tmp = 0.0f;
#endif // GGML_SYCL_F16

    for (int i = 0; i < ncols; i += iter_stride) {
        const int col = i + vals_per_iter*tid;
        if (col >= ncols) {
            continue;
        }
        const int ib = (row*ncols + col)/qk; // x block index
        const int iqs = (col%qk)/qr; // x quant index
        const int iybs = col - col%qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
        for (int j = 0; j < vals_per_iter; j += 2) {
            // process 2 vals per j iter

            // dequantize
            // for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
            dfloat2 v;
            dequantize_kernel(vx, ib, iqs + j/qr, v);

            // matrix multiplication
            // for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
#ifdef GGML_SYCL_F16
            dfloat2 t1{y[iybs + iqs + j / qr + 0],
                        y[iybs + iqs + j / qr + y_offset]};

            tmp += v * t1;
#else
            tmp += v.x() * y[iybs + iqs + j / qr + 0];
            tmp += v.y() * y[iybs + iqs + j / qr + y_offset];
#endif // GGML_SYCL_F16
        }
    }

    // sum up partial sums and write back result
    const int mask_start = ncols > GGML_SYCL_DMMV_X ? WARP_SIZE >> 1 : WARP_SIZE >> 2;
    for (int mask = mask_start; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
#ifdef GGML_SYCL_F16
        dst[row] = tmp.x() + tmp.y();
#else
        dst[row] = tmp;
#endif // GGML_SYCL_F16
    }
}

template <int qk, int qr, int qbytes, dequantize_kernel_t_reorder dequantize_kernel_reorder>
static void dequantize_mul_mat_vec_reorder(const void * __restrict__ vx, const dfloat * __restrict__ y, float * __restrict__ dst, const int ncols, const int nrows,
                                   const sycl::nd_item<3> &item_ct1) {
    // qk = quantized weights per x block
    // qr = number of quantized weights per data value in x block
    // qbytes = bytes of the quants region per block (not qk/qr for bit-packed types)
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int tid = item_ct1.get_local_id(2);


    const int ncols_left = ncols % (qk*WARP_SIZE);
    const int ncols_align = ncols - ncols_left;
    const int iter_stride = 8*2*GGML_SYCL_DMMV_X;
    const int vals_per_iter = iter_stride / WARP_SIZE; // num quantized vals per thread and i iter //64/16=4, 512/16/2= 16
    const int y_offset = qr == 1 ? 1 : qk/2;

// partial sum for each thread
#ifdef GGML_SYCL_F16
    sycl::half2 tmp = {0.0f, 0.0f}; // two sums for f16 to take advantage of half2 intrinsics
#else
    float tmp = 0.0f;
#endif // GGML_SYCL_F16
    const char *d_ptr = (const char*)vx + (size_t) ncols * nrows / qk * qbytes;
    int i=0;
    for (i = 0; i < ncols_align; i += iter_stride) {
        const int col = i + vals_per_iter*tid;
        const int ib = (row*ncols + col)/qk; // x block index
        const int iqs = (col%qk)/qr; // x quant index
        const int iybs = col - col%qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
        for (int j = 0; j < vals_per_iter; j += 2) {
            // process 2 vals per j iter

            // dequantize
            // for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
            dfloat2 v;
            dequantize_kernel_reorder((const void *)d_ptr, ib, (const void *)vx, ib * (qk/qr) +iqs+j/qr, v);

            // matrix multiplication
            // for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
#ifdef GGML_SYCL_F16
            dfloat2 t1{y[iybs + iqs + j / qr + 0],
                        y[iybs + iqs + j / qr + y_offset]};

            tmp += v * t1;
#else
            tmp += v.x() * y[iybs + iqs + j / qr + 0];
            tmp += v.y() * y[iybs + iqs + j / qr + y_offset];
#endif // GGML_SYCL_F16
        }
    }

    for (; i < ncols; i += iter_stride) {
        if (tid>=ncols_left/qk) continue;
        const int col = i + vals_per_iter*tid;
        const int ib = (row*ncols + col)/qk; // x block index
        const int iqs = (col%qk)/qr; // x quant index
        const int iybs = col - col%qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
        for (int j = 0; j < vals_per_iter; j += 2) {
            // process 2 vals per j iter

            // dequantize
            // for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
            dfloat2 v;
            dequantize_kernel_reorder((const void *)d_ptr, ib, (const void *)vx, ib * (qk/qr) +iqs+j/qr, v);

            // matrix multiplication
            // for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
#ifdef GGML_SYCL_F16
            dfloat2 t1{y[iybs + iqs + j / qr + 0],
                        y[iybs + iqs + j / qr + y_offset]};

            tmp += v * t1;
#else
            tmp += v.x() * y[iybs + iqs + j / qr + 0];
            tmp += v.y() * y[iybs + iqs + j / qr + y_offset];
#endif // GGML_SYCL_F16
        }
    }

    // sum up partial sums and write back result
    const int mask_start = ncols > GGML_SYCL_DMMV_X ? WARP_SIZE >> 1 : WARP_SIZE >> 2;
    for (int mask = mask_start; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
#ifdef GGML_SYCL_F16
        dst[row] = tmp.x() + tmp.y();
#else
        dst[row] = tmp;
#endif // GGML_SYCL_F16
    }
}

static void convert_mul_mat_vec_f16_sycl(const void *vx, const dfloat *y,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % GGML_SYCL_DMMV_X == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                dequantize_mul_mat_vec<1, 1, convert_f16>(vx, y, dst, ncols,
                                                          nrows, item_ct1);
            });
    }
}

#ifdef GGML_SYCL_DMMV_HAS_BF16
static void convert_mul_mat_vec_bf16_sycl(const void *vx, const dfloat *y,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    // The qk=1 kernel iterates with stride 2*GGML_SYCL_DMMV_X, so ncols must be a
    // multiple of that — not just GGML_SYCL_DMMV_X — to avoid out-of-bounds reads.
    GGML_ASSERT(ncols % (2*GGML_SYCL_DMMV_X) == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                dequantize_mul_mat_vec<1, 1, convert_bf16>(vx, y, dst, ncols,
                                                           nrows, item_ct1);
            });
    }
}
#endif

static void dequantize_mul_mat_vec_q2_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q2_K * x = (const block_q2_K *)vx + ib0;

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 16/K_QUANTS_PER_ITERATION;

    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15 or 0...14 in steps of 2

    uint32_t aux[4];
    const uint8_t * d = (const uint8_t *)aux;
    const uint8_t * m = (const uint8_t *)(aux + 2);

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const float dall = x[i].dm[0];
        const float dmin = x[i].dm[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int s_offset = 8*im;
            const int y_offset = 128*im + l0;

            const float   * y = yy + i * QK_K + y_offset;
            const uint8_t * q = x[i].qs + q_offset;

            const uint32_t * a = (const uint32_t *)(x[i].scales + s_offset);
            aux[0] = a[0] & 0x0f0f0f0f;
            aux[1] = a[1] & 0x0f0f0f0f;
            aux[2] = (a[0] >> 4) & 0x0f0f0f0f;
            aux[3] = (a[1] >> 4) & 0x0f0f0f0f;

            float sum1 = 0, sum2 = 0;
            for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
                sum1 += y[l+ 0] * d[0] * ((q[l+ 0] >> 0) & 3)
                      + y[l+32] * d[2] * ((q[l+ 0] >> 2) & 3)
                      + y[l+64] * d[4] * ((q[l+ 0] >> 4) & 3)
                      + y[l+96] * d[6] * ((q[l+ 0] >> 6) & 3)
                      + y[l+16] * d[1] * ((q[l+16] >> 0) & 3)
                      + y[l+48] * d[3] * ((q[l+16] >> 2) & 3)
                      + y[l+80] * d[5] * ((q[l+16] >> 4) & 3)
                      +y[l+112] * d[7] * ((q[l+16] >> 6) & 3);
                sum2 += y[l+ 0] * m[0] + y[l+32] * m[2] + y[l+64] * m[4] + y[ l+96] * m[6]
                      + y[l+16] * m[1] + y[l+48] * m[3] + y[l+80] * m[5] + y[l+112] * m[7];

            }
            tmp += dall * sum1 - dmin * sum2;
        }

    }
#else
    const int tid = item_ct1.get_local_id(2) /
                    (2 * K_QUANTS_PER_ITERATION); // 0...15 or 0...7
    const int ix = item_ct1.get_local_id(2) %
                   (2 * K_QUANTS_PER_ITERATION); // 0....1 or 0...3
    const int offset = tid * K_QUANTS_PER_ITERATION;

    uint32_t uaux[2];
    const uint8_t * d = (const uint8_t *)uaux;


    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {

        const float   * y = yy + i * QK_K + offset;
        const uint8_t * q = x[i].qs + offset;
        const uint32_t * s = (const uint32_t *)x[i].scales;

        uaux[0] = s[0] & 0x0f0f0f0f;
        uaux[1] = (s[0] >> 4) & 0x0f0f0f0f;

        const sycl::float2 dall =
            x[i].dm.convert<float, sycl::rounding_mode::automatic>();

        float sum1 = 0, sum2 = 0;
        for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
            const uint8_t ql = q[l];
            sum1 += y[l+ 0] * d[0] * ((ql >> 0) & 3)
                  + y[l+16] * d[1] * ((ql >> 2) & 3)
                  + y[l+32] * d[2] * ((ql >> 4) & 3)
                  + y[l+48] * d[3] * ((ql >> 6) & 3);
            sum2 += y[l+0] * d[4] + y[l+16] * d[5] + y[l+32] * d[6] + y[l+48] * d[7];
        }
        tmp += dall.x() * sum1 - dall.y() * sum2;
    }

#endif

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

static void dequantize_mul_mat_vec_q2_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * (QK_K/4)] [scales: nb * (QK_K/16)] [dm: nb * sizeof(half2)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t     * qs_base     = (const uint8_t *)vx;
    const uint8_t     * scales_base = qs_base + (size_t)nb * (QK_K / 4);
    const sycl::half2 * dm_base     = (const sycl::half2 *)(scales_base + (size_t)nb * (QK_K / 16));

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 16/K_QUANTS_PER_ITERATION;

    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15 or 0...14 in steps of 2

    uint32_t aux[4];
    const uint8_t * d = (const uint8_t *)aux;
    const uint8_t * m = (const uint8_t *)(aux + 2);

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const sycl::half2 dm_val = dm_base[bi];
        const float dall = dm_val[0];
        const float dmin = dm_val[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int s_offset = 8*im;
            const int y_offset = 128*im + l0;

            const float   * y = yy + i * QK_K + y_offset;
            const uint8_t * q = qs_base + bi * (QK_K / 4) + q_offset;

            const uint32_t * a = (const uint32_t *)(scales_base + bi * (QK_K / 16) + s_offset);
            aux[0] = a[0] & 0x0f0f0f0f;
            aux[1] = a[1] & 0x0f0f0f0f;
            aux[2] = (a[0] >> 4) & 0x0f0f0f0f;
            aux[3] = (a[1] >> 4) & 0x0f0f0f0f;

            float sum1 = 0, sum2 = 0;
            for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
                sum1 += y[l+ 0] * d[0] * ((q[l+ 0] >> 0) & 3)
                      + y[l+32] * d[2] * ((q[l+ 0] >> 2) & 3)
                      + y[l+64] * d[4] * ((q[l+ 0] >> 4) & 3)
                      + y[l+96] * d[6] * ((q[l+ 0] >> 6) & 3)
                      + y[l+16] * d[1] * ((q[l+16] >> 0) & 3)
                      + y[l+48] * d[3] * ((q[l+16] >> 2) & 3)
                      + y[l+80] * d[5] * ((q[l+16] >> 4) & 3)
                      +y[l+112] * d[7] * ((q[l+16] >> 6) & 3);
                sum2 += y[l+ 0] * m[0] + y[l+32] * m[2] + y[l+64] * m[4] + y[ l+96] * m[6]
                      + y[l+16] * m[1] + y[l+48] * m[3] + y[l+80] * m[5] + y[l+112] * m[7];

            }
            tmp += dall * sum1 - dmin * sum2;
        }
    }
#else
    GGML_UNUSED(vx);
    GGML_UNUSED(yy);
    GGML_UNUSED(ncols);
    GGML_UNUSED(item_ct1);
    GGML_ABORT("Q2_K reorder DMMV not supported for QK_K != 256");
#endif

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

static void dequantize_mul_mat_vec_q3_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q3_K * x = (const block_q3_K *)vx + ib0;

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256

    const uint16_t kmask1 = 0x0303;
    const uint16_t kmask2 = 0x0f0f;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int n  = K_QUANTS_PER_ITERATION;               // iterations in the inner loop
    const int step = 16/K_QUANTS_PER_ITERATION;
    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = n*in;                                 // 0...15 or 0...14 in steps of 2

    uint16_t utmp[4];
    const int8_t * s = (const int8_t *)utmp;

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const uint8_t * h = x[i].hmask + l0;
        const float d = x[i].d;

        for (int im = 0; im < 2; ++im) {
            const int q_offset =  32*im + l0;
            const int y_offset = 128*im + l0;
            const uint16_t s_shift = 4*im;
            const uint8_t m = 1 << (4*im);

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * q = x[i].qs + q_offset;

            const uint16_t * a = (const uint16_t *)x[i].scales;
            utmp[0] = ((a[0] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 0)) & kmask1) << 4);
            utmp[1] = ((a[1] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 0)) & kmask1) << 4);
            utmp[2] = ((a[2] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 2)) & kmask1) << 4);
            utmp[3] = ((a[3] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 2)) & kmask1) << 4);

            float sum = 0;
            for (int l = 0; l < n; ++l) {
                sum += y[l+ 0] * (s[0] - 32) * (((q[l] >> 0) & 3) - (h[l] & (m << 0) ? 0 : 4))
                     + y[l+32] * (s[2] - 32) * (((q[l] >> 2) & 3) - (h[l] & (m << 1) ? 0 : 4))
                     + y[l+64] * (s[4] - 32) * (((q[l] >> 4) & 3) - (h[l] & (m << 2) ? 0 : 4))
                     + y[l+96] * (s[6] - 32) * (((q[l] >> 6) & 3) - (h[l] & (m << 3) ? 0 : 4));
                sum += y[l+16] * (s[1] - 32) * (((q[l+16] >> 0) & 3) - (h[l+16] & (m << 0) ? 0 : 4))
                     + y[l+48] * (s[3] - 32) * (((q[l+16] >> 2) & 3) - (h[l+16] & (m << 1) ? 0 : 4))
                     + y[l+80] * (s[5] - 32) * (((q[l+16] >> 4) & 3) - (h[l+16] & (m << 2) ? 0 : 4))
                    + y[l+112] * (s[7] - 32) * (((q[l+16] >> 6) & 3) - (h[l+16] & (m << 3) ? 0 : 4));
            }
            tmp += d * sum;
        }

    }
#else

    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15 or 0...7
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);  // 0....1 or 0...3
    const int offset = tid * K_QUANTS_PER_ITERATION;         // 0...15 or 0...14
    const int in = offset/8;                                 // 0 or 1
    const int im = offset%8;                                 // 0...7

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {

        const float   * y = yy + i * QK_K + offset;
        const uint8_t * q = x[i].qs + offset;
        const uint8_t * s = x[i].scales;

        const float dall = (float)x[i].d;

        float sum = 0;
        for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
            const uint8_t hl = x[i].hmask[im+l] >> in;
            const uint8_t ql = q[l];
            sum += y[l+ 0] * dall * ((s[0] & 0xF) - 8) * ((int8_t)((ql >> 0) & 3) - ((hl >> 0) & 1 ? 0 : 4))
                 + y[l+16] * dall * ((s[0] >>  4) - 8) * ((int8_t)((ql >> 2) & 3) - ((hl >> 2) & 1 ? 0 : 4))
                 + y[l+32] * dall * ((s[1] & 0xF) - 8) * ((int8_t)((ql >> 4) & 3) - ((hl >> 4) & 1 ? 0 : 4))
                 + y[l+48] * dall * ((s[1] >>  4) - 8) * ((int8_t)((ql >> 6) & 3) - ((hl >> 6) & 1 ? 0 : 4));
        }
        tmp += sum;
    }
#endif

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

static void dequantize_mul_mat_vec_q3_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * (QK_K/4)] [hmask: nb * (QK_K/8)] [scales: nb * 12] [d: nb * sizeof(half)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t   * qs_base     = (const uint8_t *)vx;
    const uint8_t   * hmask_base  = qs_base + (size_t)nb * (QK_K / 4);
    const uint8_t   * scales_base = hmask_base + (size_t)nb * (QK_K / 8);
    const sycl::half * d_base     = (const sycl::half *)(scales_base + (size_t)nb * 12);

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256

    const uint16_t kmask1 = 0x0303;
    const uint16_t kmask2 = 0x0f0f;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int n  = K_QUANTS_PER_ITERATION;               // iterations in the inner loop
    const int step = 16/K_QUANTS_PER_ITERATION;
    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = n*in;                                 // 0...15 or 0...14 in steps of 2

    uint16_t utmp[4];
    const int8_t * s = (const int8_t *)utmp;

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const uint8_t * h  = hmask_base + bi * (QK_K / 8) + l0;

        const float d = d_base[bi];

        for (int im = 0; im < 2; ++im) {
            const int q_offset =  32*im + l0;
            const int y_offset = 128*im + l0;
            const uint16_t s_shift = 4*im;
            const uint8_t m = 1 << (4*im);

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * q  = qs_base + bi * (QK_K / 4) + q_offset;

            const uint16_t * a = (const uint16_t *)(scales_base + bi * 12);
            utmp[0] = ((a[0] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 0)) & kmask1) << 4);
            utmp[1] = ((a[1] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 0)) & kmask1) << 4);
            utmp[2] = ((a[2] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 2)) & kmask1) << 4);
            utmp[3] = ((a[3] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 2)) & kmask1) << 4);

            float sum = 0;
            for (int l = 0; l < n; ++l) {
                sum += y[l+ 0] * (s[0] - 32) * (((q[l] >> 0) & 3) - (h[l] & (m << 0) ? 0 : 4))
                     + y[l+32] * (s[2] - 32) * (((q[l] >> 2) & 3) - (h[l] & (m << 1) ? 0 : 4))
                     + y[l+64] * (s[4] - 32) * (((q[l] >> 4) & 3) - (h[l] & (m << 2) ? 0 : 4))
                     + y[l+96] * (s[6] - 32) * (((q[l] >> 6) & 3) - (h[l] & (m << 3) ? 0 : 4));
                sum += y[l+16] * (s[1] - 32) * (((q[l+16] >> 0) & 3) - (h[l+16] & (m << 0) ? 0 : 4))
                     + y[l+48] * (s[3] - 32) * (((q[l+16] >> 2) & 3) - (h[l+16] & (m << 1) ? 0 : 4))
                     + y[l+80] * (s[5] - 32) * (((q[l+16] >> 4) & 3) - (h[l+16] & (m << 2) ? 0 : 4))
                    + y[l+112] * (s[7] - 32) * (((q[l+16] >> 6) & 3) - (h[l+16] & (m << 3) ? 0 : 4));
            }
            tmp += d * sum;
        }
    }
#else
    GGML_UNUSED(vx);
    GGML_UNUSED(yy);
    GGML_UNUSED(ncols);
    GGML_UNUSED(item_ct1);
    GGML_ABORT("Q3_K reorder DMMV not supported for QK_K != 256");
#endif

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

static void dequantize_mul_mat_vec_q4_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q4_K * x = (const block_q4_K *)vx + ib0;

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 8/K_QUANTS_PER_ITERATION;           // 8 or 4

    const int il_base = tid/step;                        // 0 or 1 (was 0...3)
    const int ir  = tid - step*il_base;                  // 0...7 or 0...3
    const int n   = 2 * K_QUANTS_PER_ITERATION;          // 2 or 4

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

#if K_QUANTS_PER_ITERATION == 2
    uint32_t q32[4];
    const uint8_t * q4 = (const uint8_t *)q32;
#else
    uint16_t q16[4];
    const uint8_t * q4 = (const uint8_t *)q16;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const float dall = x[i].dm[0];
        const float dmin = x[i].dm[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const float   * y1 = yy + i*QK_K + y_offset;
            const float   * y2 = y1 + 128;

            const uint16_t * a = (const uint16_t *)x[i].scales;
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

#if K_QUANTS_PER_ITERATION == 2
            const uint32_t * q1 = (const uint32_t *)(x[i].qs + q_offset);
            const uint32_t * q2 = q1 + 16;

            q32[0] = q1[0] & 0x0f0f0f0f;
            q32[1] = q1[0] & 0xf0f0f0f0;
            q32[2] = q2[0] & 0x0f0f0f0f;
            q32[3] = q2[0] & 0xf0f0f0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 4; ++l) {
                s.x() += y1[l] * q4[l + 0]; s.y() += y1[l + 32] * q4[l + 4];
                s.z() += y2[l] * q4[l + 8]; s.w() += y2[l + 32] * q4[l + 12];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f / 16.f +
                           s.z() * sc[4] + s.w() * sc[5] * 1.f / 16.f) -
                   dmin * smin;
#else
            const uint16_t * q1 = (const uint16_t *)(x[i].qs + q_offset);
            const uint16_t * q2 = q1 + 32;

            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[0] & 0xf0f0;
            q16[2] = q2[0] & 0x0f0f;
            q16[3] = q2[0] & 0xf0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 2; ++l) {
                s.x() += y1[l] * q4[l+0]; s.y() += y1[l+32] * q4[l+2];
                s.z() += y2[l] * q4[l+4]; s.w() += y2[l+32] * q4[l+6];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f/16.f + s.z() * sc[4] + s.w() * sc[5] * 1.f/16.f) - dmin * smin;
#endif
        }

    }
#else
    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);

    const int step = tid * K_QUANTS_PER_ITERATION;

    uint16_t aux16[2];
    const uint8_t * s = (const uint8_t *)aux16;

    float tmp = 0;

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const uint8_t * q = x[i].qs + step;
        const float   * y = yy + i*QK_K + step;
        const uint16_t * a = (const uint16_t *)x[i].scales;
        aux16[0] = a[0] & 0x0f0f;
        aux16[1] = (a[0] >> 4) & 0x0f0f;
        const float d = (float)x[i].dm[0];
        const float m = (float)x[i].dm[1];
        float sum = 0.f;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * (d * s[0] * (q[j+ 0] & 0xF) - m * s[2])
                 + y[j+16] * (d * s[0] * (q[j+16] & 0xF) - m * s[2])
                 + y[j+32] * (d * s[1] * (q[j+ 0] >>  4) - m * s[3])
                 + y[j+48] * (d * s[1] * (q[j+16] >>  4) - m * s[3]);
        }
        tmp += sum;
    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q4_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * QK_K/2] [scales: nb * K_SCALE_SIZE] [dm: nb * sizeof(half2)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t     * qs_base     = (const uint8_t *)vx;
    const uint8_t     * scales_base = qs_base + (size_t)nb * (QK_K / 2);
    const sycl::half2 * dm_base     = (const sycl::half2 *)(scales_base + (size_t)nb * K_SCALE_SIZE);

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 8/K_QUANTS_PER_ITERATION;           // 8 or 4

    const int il_base = tid/step;                        // 0 or 1 (was 0...3)
    const int ir  = tid - step*il_base;                  // 0...7 or 0...3
    const int n   = 2 * K_QUANTS_PER_ITERATION;          // 2 or 4

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

#if K_QUANTS_PER_ITERATION == 2
    uint32_t q32[4];
    const uint8_t * q4 = (const uint8_t *)q32;
#else
    uint16_t q16[4];
    const uint8_t * q4 = (const uint8_t *)q16;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const sycl::half2 dm_val = dm_base[bi];
        const float dall = dm_val[0];
        const float dmin = dm_val[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const float   * y1 = yy + i*QK_K + y_offset;
            const float   * y2 = y1 + 128;

            const uint16_t * a = (const uint16_t *)(scales_base + bi * K_SCALE_SIZE);
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

#if K_QUANTS_PER_ITERATION == 2
            const uint32_t * q1 = (const uint32_t *)(qs_base + bi * (QK_K / 2) + q_offset);
            const uint32_t * q2 = q1 + 16;

            q32[0] = q1[0] & 0x0f0f0f0f;
            q32[1] = q1[0] & 0xf0f0f0f0;
            q32[2] = q2[0] & 0x0f0f0f0f;
            q32[3] = q2[0] & 0xf0f0f0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 4; ++l) {
                s.x() += y1[l] * q4[l + 0]; s.y() += y1[l + 32] * q4[l + 4];
                s.z() += y2[l] * q4[l + 8]; s.w() += y2[l + 32] * q4[l + 12];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f / 16.f +
                           s.z() * sc[4] + s.w() * sc[5] * 1.f / 16.f) -
                   dmin * smin;
#else
            const uint16_t * q1 = (const uint16_t *)(qs_base + bi * (QK_K / 2) + q_offset);
            const uint16_t * q2 = q1 + 32;

            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[0] & 0xf0f0;
            q16[2] = q2[0] & 0x0f0f;
            q16[3] = q2[0] & 0xf0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 2; ++l) {
                s.x() += y1[l] * q4[l+0]; s.y() += y1[l+32] * q4[l+2];
                s.z() += y2[l] * q4[l+4]; s.w() += y2[l+32] * q4[l+6];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f/16.f + s.z() * sc[4] + s.w() * sc[5] * 1.f/16.f) - dmin * smin;
#endif
        }

    }
#else
    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);

    const int step = tid * K_QUANTS_PER_ITERATION;

    uint16_t aux16[2];
    const uint8_t * s = (const uint8_t *)aux16;

    float tmp = 0;

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const uint8_t * q = qs_base + bi * (QK_K / 2) + step;
        const float   * y = yy + i*QK_K + step;
        const uint16_t * a = (const uint16_t *)(scales_base + bi * K_SCALE_SIZE);
        aux16[0] = a[0] & 0x0f0f;
        aux16[1] = (a[0] >> 4) & 0x0f0f;
        const sycl::half2 dm_val = dm_base[bi];
        const float d = (float)dm_val[0];
        const float m = (float)dm_val[1];
        float sum = 0.f;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * (d * s[0] * (q[j+ 0] & 0xF) - m * s[2])
                 + y[j+16] * (d * s[0] * (q[j+16] & 0xF) - m * s[2])
                 + y[j+32] * (d * s[1] * (q[j+ 0] >>  4) - m * s[3])
                 + y[j+48] * (d * s[1] * (q[j+16] >>  4) - m * s[3]);
        }
        tmp += sum;
    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q5_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q5_K * x = (const block_q5_K *)vx + ib0;

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid = item_ct1.get_local_id(2) / 2; // 0...7
    const int ix = item_ct1.get_local_id(2) % 2;

    const int il_base = tid/4;     // 0 or 1 (was 0...3)
    const int ir  = tid - 4*il_base;// 0...3
    const int n   = 2;

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

    uint16_t q16[8];
    const uint8_t * q4 = (const uint8_t *)q16;

    for (int i = ix; i < num_blocks_per_row; i += 2) {

        const uint8_t * qh  = x[i].qh + l0;
        const float dall = x[i].dm[0];
        const float dmin = x[i].dm[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const uint8_t hm1  = 1 << (2*im);
            const uint8_t hm2  = hm1 << 4;

            const uint8_t * ql1 = x[i].qs + q_offset;
            const float   * y1  = yy + i*QK_K + y_offset;
            const float   * y2  = y1 + 128;

            const uint16_t * a = (const uint16_t *)x[i].scales;
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

            sycl::float4 sum = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            const uint16_t * q1 = (const uint16_t *)ql1;
            const uint16_t * q2 = q1 + 32;
            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[8] & 0x0f0f;
            q16[2] = (q1[0] >> 4) & 0x0f0f;
            q16[3] = (q1[8] >> 4) & 0x0f0f;
            q16[4] = q2[0] & 0x0f0f;
            q16[5] = q2[8] & 0x0f0f;
            q16[6] = (q2[0] >> 4) & 0x0f0f;
            q16[7] = (q2[8] >> 4) & 0x0f0f;
            for (int l = 0; l < n; ++l) {
                sum.x() +=
                    y1[l + 0] * (q4[l + 0] + (qh[l + 0] & (hm1 << 0) ? 16 : 0)) +
                    y1[l + 16] * (q4[l + 2] + (qh[l + 16] & (hm1 << 0) ? 16 : 0));
                sum.y() +=
                    y1[l + 32] * (q4[l + 4] + (qh[l + 0] & (hm1 << 1) ? 16 : 0)) +
                    y1[l + 48] * (q4[l + 6] + (qh[l + 16] & (hm1 << 1) ? 16 : 0));
                sum.z() +=
                    y2[l + 0] * (q4[l + 8] + (qh[l + 0] & (hm2 << 0) ? 16 : 0)) +
                    y2[l + 16] * (q4[l + 10] + (qh[l + 16] & (hm2 << 0) ? 16 : 0));
                sum.w() +=
                    y2[l + 32] * (q4[l + 12] + (qh[l + 0] & (hm2 << 1) ? 16 : 0)) +
                    y2[l + 48] * (q4[l + 14] + (qh[l + 16] & (hm2 << 1) ? 16 : 0));
                smin += (y1[l] + y1[l+16]) * sc[2] + (y1[l+32] + y1[l+48]) * sc[3]
                      + (y2[l] + y2[l+16]) * sc[6] + (y2[l+32] + y2[l+48]) * sc[7];
            }
            tmp += dall * (sum.x() * sc[0] + sum.y() * sc[1] + sum.z() * sc[4] +
                           sum.w() * sc[5]) -
                   dmin * smin;
        }
    }

#else
    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);
    const int step = tid * K_QUANTS_PER_ITERATION;
    const int im = step/8;
    const int in = step%8;

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const uint8_t * q = x[i].qs + step;
        const int8_t  * s = x[i].scales;
        const float   * y = yy + i*QK_K + step;
        const float     d = x[i].d;
        float sum = 0.f;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            const uint8_t h = x[i].qh[in+j] >> im;
            sum += y[j+ 0] * d * s[0] * ((q[j+ 0] & 0xF) - ((h >> 0) & 1 ? 0 : 16))
                 + y[j+16] * d * s[1] * ((q[j+16] & 0xF) - ((h >> 2) & 1 ? 0 : 16))
                 + y[j+32] * d * s[2] * ((q[j+ 0] >>  4) - ((h >> 4) & 1 ? 0 : 16))
                 + y[j+48] * d * s[3] * ((q[j+16] >>  4) - ((h >> 6) & 1 ? 0 : 16));
        }
        tmp += sum;
    }
#endif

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

static void dequantize_mul_mat_vec_q5_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * QK_K/2] [qh: nb * QK_K/8] [scales: nb * K_SCALE_SIZE] [dm: nb * sizeof(half2)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t     * qs_base     = (const uint8_t *)vx;
    const uint8_t     * qh_base     = qs_base + (size_t)nb * (QK_K / 2);
    const uint8_t     * scales_base = qh_base + (size_t)nb * (QK_K / 8);
    const sycl::half2 * dm_base     = (const sycl::half2 *)(scales_base + (size_t)nb * K_SCALE_SIZE);

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid = item_ct1.get_local_id(2) / 2; // 0...15
    const int ix = item_ct1.get_local_id(2) % 2;

    const int il_base = tid/4;      // 0...3
    const int ir  = tid - 4*il_base;// 0...3
    const int n   = 2;

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

    uint16_t q16[8];
    const uint8_t * q4 = (const uint8_t *)q16;

    for (int i = ix; i < num_blocks_per_row; i += 2) {
        const int bi = ib0 + i;

        const uint8_t * qh  = qh_base + bi * (QK_K / 8) + l0;
        const sycl::half2 dm_val = dm_base[bi];
        const float dall = dm_val[0];
        const float dmin = dm_val[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const uint8_t hm1  = 1 << (2*im);
            const uint8_t hm2  = hm1 << 4;

            const uint8_t * ql1 = qs_base + bi * (QK_K / 2) + q_offset;
            const float   * y1  = yy + i*QK_K + y_offset;
            const float   * y2  = y1 + 128;

            const uint16_t * a = (const uint16_t *)(scales_base + bi * K_SCALE_SIZE);
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

            sycl::float4 sum = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            const uint16_t * q1 = (const uint16_t *)ql1;
            const uint16_t * q2 = q1 + 32;
            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[8] & 0x0f0f;
            q16[2] = (q1[0] >> 4) & 0x0f0f;
            q16[3] = (q1[8] >> 4) & 0x0f0f;
            q16[4] = q2[0] & 0x0f0f;
            q16[5] = q2[8] & 0x0f0f;
            q16[6] = (q2[0] >> 4) & 0x0f0f;
            q16[7] = (q2[8] >> 4) & 0x0f0f;
            for (int l = 0; l < n; ++l) {
                sum.x() +=
                    y1[l + 0] * (q4[l + 0] + (qh[l + 0] & (hm1 << 0) ? 16 : 0)) +
                    y1[l + 16] * (q4[l + 2] + (qh[l + 16] & (hm1 << 0) ? 16 : 0));
                sum.y() +=
                    y1[l + 32] * (q4[l + 4] + (qh[l + 0] & (hm1 << 1) ? 16 : 0)) +
                    y1[l + 48] * (q4[l + 6] + (qh[l + 16] & (hm1 << 1) ? 16 : 0));
                sum.z() +=
                    y2[l + 0] * (q4[l + 8] + (qh[l + 0] & (hm2 << 0) ? 16 : 0)) +
                    y2[l + 16] * (q4[l + 10] + (qh[l + 16] & (hm2 << 0) ? 16 : 0));
                sum.w() +=
                    y2[l + 32] * (q4[l + 12] + (qh[l + 0] & (hm2 << 1) ? 16 : 0)) +
                    y2[l + 48] * (q4[l + 14] + (qh[l + 16] & (hm2 << 1) ? 16 : 0));
                smin += (y1[l] + y1[l+16]) * sc[2] + (y1[l+32] + y1[l+48]) * sc[3]
                      + (y2[l] + y2[l+16]) * sc[6] + (y2[l+32] + y2[l+48]) * sc[7];
            }
            tmp += dall * (sum.x() * sc[0] + sum.y() * sc[1] + sum.z() * sc[4] +
                           sum.w() * sc[5]) -
                   dmin * smin;
        }
    }
#else
    // The reordered Q5_K layout is only produced for QK_K == 256.
#endif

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

static void dequantize_mul_mat_vec_q6_k(const void * __restrict__ vx, const float * __restrict__ yy, float * __restrict__ dst, const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q6_K * x = (const block_q6_K *)vx + ib0;

#if QK_K == 256

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0, 1

    const int step = 16/K_QUANTS_PER_ITERATION;          // 16 or 8

    const int in = tid % step;                           // 0...15 or 0...7

#if K_QUANTS_PER_ITERATION == 1
    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15
    const int is = 0;
#else
    const int l0 = 4 * in;                               // 0, 4, 8, ..., 28
    const int is = in / 4;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const float d = x[i].d;

        for (int im = 0; im < 2; ++im) {
            const int ql_offset = 64*im + l0;
            const int qh_offset = 32*im + l0;
            const int s_offset  =  8*im + is;
            const int y_offset = 128*im + l0;

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * ql = x[i].ql + ql_offset;
            const uint8_t * qh = x[i].qh + qh_offset;
            const int8_t  * s  = x[i].scales + s_offset;

#if K_QUANTS_PER_ITERATION == 1
            float sum = y[ 0] * s[0] * d * ((int8_t)((ql[ 0] & 0xF) | ((qh[ 0] & 0x03) << 4)) - 32)
                      + y[16] * s[1] * d * ((int8_t)((ql[16] & 0xF) | ((qh[16] & 0x03) << 4)) - 32)
                      + y[32] * s[2] * d * ((int8_t)((ql[32] & 0xF) | ((qh[ 0] & 0x0c) << 2)) - 32)
                      + y[48] * s[3] * d * ((int8_t)((ql[48] & 0xF) | ((qh[16] & 0x0c) << 2)) - 32)
                      + y[64] * s[4] * d * ((int8_t)((ql[ 0]  >> 4) | ((qh[ 0] & 0x30) >> 0)) - 32)
                      + y[80] * s[5] * d * ((int8_t)((ql[16]  >> 4) | ((qh[16] & 0x30) >> 0)) - 32)
                      + y[96] * s[6] * d * ((int8_t)((ql[32]  >> 4) | ((qh[ 0] & 0xc0) >> 2)) - 32)
                      +y[112] * s[7] * d * ((int8_t)((ql[48]  >> 4) | ((qh[16] & 0xc0) >> 2)) - 32);
            tmp += sum;
#else
            float sum = 0;
            for (int l = 0; l < 4; ++l) {
                sum += y[l+ 0] * s[0] * d * ((int8_t)((ql[l+ 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32)
                     + y[l+32] * s[2] * d * ((int8_t)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32)
                     + y[l+64] * s[4] * d * ((int8_t)((ql[l+ 0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32)
                     + y[l+96] * s[6] * d * ((int8_t)((ql[l+32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            tmp += sum;
#endif
        }

    }

#else

    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...7
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);  // 0...3

    const int step = tid * K_QUANTS_PER_ITERATION;

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {

        const float   * y  = yy + i * QK_K + step;
        const uint8_t * ql = x[i].ql + step;
        const uint8_t * qh = x[i].qh + step;
        const int8_t  * s  = x[i].scales;

        const float d = x[i+0].d;

        float sum = 0;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * s[0] * d * ((int8_t)((ql[j+ 0] & 0xF) | ((qh[j] & 0x03) << 4)) - 32)
                 + y[j+16] * s[1] * d * ((int8_t)((ql[j+16] & 0xF) | ((qh[j] & 0x0c) << 2)) - 32)
                 + y[j+32] * s[2] * d * ((int8_t)((ql[j+ 0] >>  4) | ((qh[j] & 0x30) >> 0)) - 32)
                 + y[j+48] * s[3] * d * ((int8_t)((ql[j+16] >>  4) | ((qh[j] & 0xc0) >> 2)) - 32);
        }
        tmp += sum;

    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q6_k_reorder(const void * __restrict__ vx, const float * __restrict__ yy, float * __restrict__ dst, const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [ql: nb * QK_K/2] [qh: nb * QK_K/4] [scales: nb * QK_K/16] [d: nb * sizeof(half)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t   * ql_base     = (const uint8_t *)vx;
    const uint8_t   * qh_base     = ql_base + (size_t)nb * (QK_K / 2);
    const int8_t    * scales_base = (const int8_t *)(qh_base + (size_t)nb * (QK_K / 4));
    const sycl::half * d_base     = (const sycl::half *)((const uint8_t *)scales_base + (size_t)nb * (QK_K / 16));

#if QK_K == 256

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0, 1

    const int step = 16/K_QUANTS_PER_ITERATION;          // 16 or 8

    const int in = tid % step;                           // 0...15 or 0...7

#if K_QUANTS_PER_ITERATION == 1
    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15
    const int is = 0;
#else
    const int l0 = 4 * in;                               // 0, 4, 8, ..., 28
    const int is = in / 4;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const float d = d_base[bi];

        for (int im = 0; im < 2; ++im) {
            const int ql_offset = 64*im + l0;
            const int qh_offset = 32*im + l0;
            const int s_offset  =  8*im + is;
            const int y_offset = 128*im + l0;

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * ql = ql_base + bi * (QK_K / 2) + ql_offset;
            const uint8_t * qh = qh_base + bi * (QK_K / 4) + qh_offset;
            const int8_t  * s  = scales_base + bi * (QK_K / 16) + s_offset;

#if K_QUANTS_PER_ITERATION == 1
            float sum = y[ 0] * s[0] * d * ((int8_t)((ql[ 0] & 0xF) | ((qh[ 0] & 0x03) << 4)) - 32)
                      + y[16] * s[1] * d * ((int8_t)((ql[16] & 0xF) | ((qh[16] & 0x03) << 4)) - 32)
                      + y[32] * s[2] * d * ((int8_t)((ql[32] & 0xF) | ((qh[ 0] & 0x0c) << 2)) - 32)
                      + y[48] * s[3] * d * ((int8_t)((ql[48] & 0xF) | ((qh[16] & 0x0c) << 2)) - 32)
                      + y[64] * s[4] * d * ((int8_t)((ql[ 0]  >> 4) | ((qh[ 0] & 0x30) >> 0)) - 32)
                      + y[80] * s[5] * d * ((int8_t)((ql[16]  >> 4) | ((qh[16] & 0x30) >> 0)) - 32)
                      + y[96] * s[6] * d * ((int8_t)((ql[32]  >> 4) | ((qh[ 0] & 0xc0) >> 2)) - 32)
                      +y[112] * s[7] * d * ((int8_t)((ql[48]  >> 4) | ((qh[16] & 0xc0) >> 2)) - 32);
            tmp += sum;
#else
            float sum = 0;
            for (int l = 0; l < 4; ++l) {
                sum += y[l+ 0] * s[0] * d * ((int8_t)((ql[l+ 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32)
                     + y[l+32] * s[2] * d * ((int8_t)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32)
                     + y[l+64] * s[4] * d * ((int8_t)((ql[l+ 0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32)
                     + y[l+96] * s[6] * d * ((int8_t)((ql[l+32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            tmp += sum;
#endif
        }

    }

#else

    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...7
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);  // 0...3

    const int step = tid * K_QUANTS_PER_ITERATION;

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const float   * y  = yy + i * QK_K + step;
        const uint8_t * ql = ql_base + bi * (QK_K / 2) + step;
        const uint8_t * qh = qh_base + bi * (QK_K / 4) + step;
        const int8_t  * s  = scales_base + bi * (QK_K / 16);

        const float d = d_base[bi];

        float sum = 0;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * s[0] * d * ((int8_t)((ql[j+ 0] & 0xF) | ((qh[j] & 0x03) << 4)) - 32)
                 + y[j+16] * s[1] * d * ((int8_t)((ql[j+16] & 0xF) | ((qh[j] & 0x0c) << 2)) - 32)
                 + y[j+32] * s[2] * d * ((int8_t)((ql[j+ 0] >>  4) | ((qh[j] & 0x30) >> 0)) - 32)
                 + y[j+48] * s[3] * d * ((int8_t)((ql[j+16] >>  4) | ((qh[j] & 0xc0) >> 2)) - 32);
        }
        tmp += sum;

    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel>
static void launch_dequantize_mul_mat_vec(const void *vx, const dfloat *y, float *dst,
                                          const int ncols, const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % GGML_SYCL_DMMV_X == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    // the number of rows may exceed maximum grid size in the y or z dimensions, use the x dimension instead
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                dequantize_mul_mat_vec<qk, qr, dequantize_kernel>(
                    vx, y, dst, ncols, nrows, item_ct1);
            });
    }
}

template <int qk, int qr, int qbytes, dequantize_kernel_t_reorder dequantize_kernel>
static void launch_dequantize_mul_mat_vec_reorder(const void *vx, const dfloat *y, float *dst,
                                                  const int ncols, const int nrows,
                                                  dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % GGML_SYCL_DMMV_X == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    // the number of rows may exceed maximum grid size in the y or z dimensions, use the x dimension instead
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                dequantize_mul_mat_vec_reorder<qk, qr, qbytes, dequantize_kernel>(
                    vx, y, dst, ncols, nrows, item_ct1);
            });
    }
}

template <int ny, auto kernel>
static void launch_dequantize_mul_mat_vec_k(const void *vx, const float *y, float *dst,
                                            const int ncols, const int nrows,
                                            dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + ny - 1) / ny;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, ny, WARP_SIZE);
    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            kernel(vx, y, dst, ncols, nrows, item_ct1);
        });
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
using ggml_sycl_esimd::GGML_SYCL_DMMV_ESIMD_WG_SIZE;

// policies for dequantize_mul_mat_vec_reorder_esimd: row mapping and what to do with the two sums
// plain mat-vec: a work-group owns two consecutive rows of one matrix
struct esimd_dmmv_row_pair_policy {
    const void * vx;
    float *      dst;

    ESIMD_INLINE const void * w_a() const { return vx; }
    ESIMD_INLINE const void * w_b() const { return vx; }

    ESIMD_INLINE int  row_a(int g) const { return g * 2; }
    ESIMD_INLINE int  row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return row_b(g) < nrows; }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        dst[row_a(g)] = sum_a;
        if (has_b(g, nrows)) {
            dst[row_b(g)] = sum_b;
        }
    }
};

// fused gate+up+GLU: a work-group owns one row of both matrices; a is the gate, b the up
struct esimd_dmmv_glu_policy {
    const void * vgate;
    const void * vup;
    float *      dst;
    ggml_glu_op  glu_op;

    ESIMD_INLINE const void * w_a() const { return vgate; }
    ESIMD_INLINE const void * w_b() const { return vup; }

    ESIMD_INLINE int  row_a(int g) const { return g; }
    ESIMD_INLINE int  row_b(int g) const { return g; }
    ESIMD_INLINE bool has_b(int, int) const { return true; } // up always contributes

    ESIMD_INLINE void epilogue(int g, int, float gate, float up) const {
        using namespace sycl::ext::intel::esimd;

        // SwiGLU: silu(gate)*up = gate*sigmoid(gate)*up. GEGLU's tanh form reduces
        // to the same shape via tanh(y) = 2*sigmoid(2y) - 1, so only the sigmoid
        // argument differs. sigmoid via exp2 (width-1 simd is a degenerate case for
        // the EM pipe, so broadcast to 16 lanes); lane 0 holds the result.
        const float GELU_COEF_A    = 0.044715f;
        const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
        const float NEG_LOG2E      = -1.44269504088896341f;

        const float arg = (glu_op == GGML_GLU_OP_GEGLU) ?
            2.0f * SQRT_2_OVER_PI * gate * (1.0f + GELU_COEF_A * gate * gate) :
            gate;

        simd<float, 16> t = arg * NEG_LOG2E;
        simd<float, 16> e = exp2(t);
        dst[g] = gate / (1.0f + e[0]) * up;
    }
};

// generic reordered dequantize-matvec: each work-group owns a pair of rows chosen by the policy
// and updates one 32-wide accumulator per row
template <ggml_type T, typename Policy, bool L2Stream = false>
ESIMD_INLINE void dequantize_mul_mat_vec_reorder_esimd(
        const Policy & policy, const float * y,
        const int ncols, const int nrows,
        sycl::local_accessor<float, 1> lmem,
        const sycl::nd_item<1> & it) {
    using namespace sycl::ext::intel::esimd;
    using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

    const int    num_blocks_per_row = ncols / QK_K;
    const size_t nb = (size_t) nrows * num_blocks_per_row;
    const auto   pa = traits::make_ptrs(policy.w_a(), nb);
    const auto   pb = traits::make_ptrs(policy.w_b(), nb);

    const int  tid   = it.get_local_id(0);
    const int  g     = it.get_group(0);
    const int  row_a = policy.row_a(g);
    const int  row_b = policy.row_b(g);
    const bool has_b = policy.has_b(g, nrows);

    // one 32-wide accumulator per row (small footprint, no spill)
    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    for (int ib = tid; ib < num_blocks_per_row; ib += GGML_SYCL_DMMV_ESIMD_WG_SIZE) {
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_K);

        const size_t bi_a = (size_t) row_a * num_blocks_per_row + ib;
        const size_t bi_b = (size_t) row_b * num_blocks_per_row + ib;

        if constexpr (L2Stream) {
            traits::template mac_pair<true>(pa, bi_a, pb, bi_b, has_b, y_vec, acc_a, acc_b);
        } else {
            traits::mac_pair(pa, bi_a, pb, bi_b, has_b, y_vec, acc_a, acc_b);
        }
    }

    lmem[tid * 2 + 0] = reduce<float>(acc_a, std::plus<>{});
    lmem[tid * 2 + 1] = reduce<float>(acc_b, std::plus<>{});
    sycl::group_barrier(it.get_group());

    if (tid == 0) {
        float sum_a = 0.0f;
        float sum_b = 0.0f;
        for (int p = 0; p < GGML_SYCL_DMMV_ESIMD_WG_SIZE; ++p) {
            sum_a += lmem[p * 2 + 0];
            sum_b += lmem[p * 2 + 1];
        }

        policy.epilogue(g, nrows, sum_a, sum_b);
    }
}

static void dequantize_mul_mat_vec_q2_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q2_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

static void dequantize_mul_mat_vec_q3_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q3_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

static void dequantize_mul_mat_vec_q4_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    const bool l2_stream = (size_t) nrows * (ncols / QK_K) * ggml_type_size(GGML_TYPE_Q4_K) > (16u << 20);
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                if (l2_stream) {
                    dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q4_K, esimd_dmmv_row_pair_policy, true>(
                        esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
                } else {
                    dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q4_K>(
                        esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
                }
            });
    });
}

// Barrier-free K-quant matvec when a thread handles all blocks of a row pair (no SLM or barrier).
template <ggml_type T, bool L2Stream = false>
static void dequantize_mul_mat_vec_reorder_esimd_wg1(const void * vx, const float * y,
                                                     float * dst, const int ncols,
                                                     const int nrows, dpct::queue_ptr stream) {
    constexpr int WG_PACK = 16;
    const int n_pairs  = (nrows + 1) / 2;
    const int n_groups = (n_pairs + WG_PACK - 1) / WG_PACK;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_groups * WG_PACK), sycl::range<1>(WG_PACK)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

                const int g = (int) it.get_global_id(0);
                if (g >= n_pairs) {
                    return;
                }
                const esimd_dmmv_row_pair_policy policy{ vx, dst };
                const int    num_blocks_per_row = ncols / QK_K;
                const size_t nb    = (size_t) nrows * num_blocks_per_row;
                const auto   pa    = traits::make_ptrs(policy.w_a(), nb);
                const auto   pb    = traits::make_ptrs(policy.w_b(), nb);
                const int    row_a = policy.row_a(g);
                const int    row_b = policy.row_b(g);
                const bool   has_b = policy.has_b(g, nrows);

                simd<float, 32> acc_a = 0.0f;
                simd<float, 32> acc_b = 0.0f;
                for (int ib = 0; ib < num_blocks_per_row; ++ib) {
                    simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_K, element_aligned_tag{});
                    const size_t bi_a = (size_t) row_a * num_blocks_per_row + ib;
                    const size_t bi_b = (size_t) row_b * num_blocks_per_row + ib;
                    if constexpr (L2Stream) {
                        traits::template mac_pair<true>(pa, bi_a, pb, bi_b, has_b, y_vec, acc_a, acc_b);
                    } else {
                        traits::mac_pair(pa, bi_a, pb, bi_b, has_b, y_vec, acc_a, acc_b);
                    }
                }
                policy.epilogue(g, nrows, reduce<float>(acc_a, std::plus<>{}),
                                reduce<float>(acc_b, std::plus<>{}));
            });
    });
}

static void dequantize_mul_mat_vec_q5_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q5_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

// Fast barrier-free Q6_K matvec when ncols == QK_K (1 super-block per row):
// each thread reuses y in registers across R contiguous rows with coalesced loads.
template <int R>
static void dequantize_mul_mat_vec_q6_k_bpr1_esimd(const void * vx, const float * y,
                                                   float * dst, const int nrows,
                                                   dpct::queue_ptr stream) {
    static_assert(R % 2 == 0 && R >= 2, "R must be an even row count");
    constexpr int WG = 16;
    const int n_threads = (nrows + R - 1) / R;
    const int n_groups  = (n_threads + WG - 1) / WG;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_groups * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<GGML_TYPE_Q6_K>;

                const int row0 = (int) it.get_global_id(0) * R;
                if (row0 >= nrows) {
                    return;
                }

                const auto       pa    = traits::make_ptrs(vx, (size_t) nrows);
                simd<float, 256> y_vec = block_load<float, 256>(y, element_aligned_tag{});

                if (row0 + R <= nrows) {
                    simd<float, R> out;
                    simd<float, R> d_all = convert<float>(
                        block_load<sycl::half, R>(pa.d + row0, element_aligned_tag{}));
                    simd<int8_t, R * 16> sc_all =
                        block_load<int8_t, R * 16>(pa.scales + (size_t) row0 * 16, element_aligned_tag{});

#pragma unroll
                    for (int p = 0; p < R; p += 2) {
                        const int r = row0 + p;
                        simd<uint8_t, 256> ql_pair =
                            block_load<uint8_t, 256>(pa.ql + (size_t) r * 128, element_aligned_tag{});
                        simd<uint8_t, 128> qh_pair =
                            block_load<uint8_t, 128>(pa.qh + (size_t) r * 64, element_aligned_tag{});
                        simd<float, 32> acc_a = 0.0f;
                        simd<float, 32> acc_b = 0.0f;
                        traits::mac_pair_regs(
                            ql_pair.template select<128, 1>(0), qh_pair.template select<64, 1>(0),
                            sc_all.template select<16, 1>(p * 16), d_all[p],
                            ql_pair.template select<128, 1>(128), qh_pair.template select<64, 1>(64),
                            sc_all.template select<16, 1>((p + 1) * 16), d_all[p + 1],
                            y_vec, acc_a, acc_b);
                        out[p]     = reduce<float>(acc_a, std::plus<>{});
                        out[p + 1] = reduce<float>(acc_b, std::plus<>{});
                    }
                    block_store<float, R>(dst + row0, out, element_aligned_tag{});
                } else {
                    for (int r = row0; r < nrows; ++r) {
                        simd<float, 32> acc_a = 0.0f;
                        simd<float, 32> acc_b = 0.0f;
                        traits::mac_pair(pa, (size_t) r, pa, (size_t) r, false, y_vec, acc_a, acc_b);
                        dst[r] = reduce<float>(acc_a, std::plus<>{});
                    }
                }
            });
    });
}

static void dequantize_mul_mat_vec_q6_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    if (ncols == QK_K) {
        dequantize_mul_mat_vec_q6_k_bpr1_esimd<4>(vx, y, dst, nrows, stream);
        return;
    }
    const bool l2_stream = false;
    if (nrows >= 4096 && ncols / QK_K <= 8) {
        if (l2_stream) {
            dequantize_mul_mat_vec_reorder_esimd_wg1<GGML_TYPE_Q6_K, true>(vx, y, dst, ncols, nrows, stream);
        } else {
            dequantize_mul_mat_vec_reorder_esimd_wg1<GGML_TYPE_Q6_K>(vx, y, dst, ncols, nrows, stream);
        }
        return;
    }
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                if (l2_stream) {
                    dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q6_K, esimd_dmmv_row_pair_policy, true>(
                        esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
                } else {
                    dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q6_K>(
                        esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
                }
            });
    });
}

// Q8_0 SOA reorder layout: [qs: nb*QK8_0] [d: nb*sizeof(half)].
// Process eight blocks per stripe and process remaining blocks one at a time.
template <int NBLK, bool L1UC = false>
ESIMD_INLINE void q8_0_mac_stripe(
        const int8_t * qs_a, const int8_t * qs_b,
        const sycl::half * d_a, const sycl::half * d_b, bool has_b,
        sycl::ext::intel::esimd::simd<float, 32 * NBLK> & y_vec,
        sycl::ext::intel::esimd::simd<float, 32> & acc_a,
        sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
    using namespace sycl::ext::intel::esimd;

    simd<int8_t, 32 * NBLK> qa;
    simd<int8_t, 32 * NBLK> qb = 0;
    if constexpr (L1UC) {
        const properties weight_props{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached> };
        qa = block_load<int8_t, 32 * NBLK>(qs_a, weight_props);
        if (has_b) {
            qb = block_load<int8_t, 32 * NBLK>(qs_b, weight_props);
        }
    } else {
        qa = block_load<int8_t, 32 * NBLK>(qs_a);
        if (has_b) {
            qb = block_load<int8_t, 32 * NBLK>(qs_b);
        }
    }
    // Scale rows can be only 2-byte aligned when nblk_row is odd.
    simd<sycl::half, NBLK>  da = block_load<sycl::half, NBLK>(d_a, element_aligned_tag{});
    simd<sycl::half, NBLK>  db = 0;
    if (has_b) {
        db = block_load<sycl::half, NBLK>(d_b, element_aligned_tag{});
    }

    simd<float, NBLK> da_f = convert<float>(da);
    simd<float, NBLK> db_f = convert<float>(db);

#pragma unroll
    for (int s = 0; s < NBLK; ++s) {
        simd<float, 32>  y_s  = y_vec.template select<32, 1>(s * 32);
        simd<int8_t, 32> qa_s = qa.template select<32, 1>(s * 32);
        simd<int8_t, 32> qb_s = qb.template select<32, 1>(s * 32);
        const float sa = da_f[s];
        const float sb = db_f[s];
        acc_a += y_s * (convert<float>(qa_s) * sa);
        acc_b += y_s * (convert<float>(qb_s) * sb);
    }
}

template <int WG, typename Policy, bool L1UC = false>
ESIMD_INLINE void dequantize_mul_mat_vec_q8_0_reorder_esimd(
        const Policy & policy, const float * y,
        const int ncols, const int nrows,
        sycl::local_accessor<float, 1> lmem,
        const sycl::nd_item<1> & it) {
    using namespace sycl::ext::intel::esimd;

    constexpr int STRIPE = 8;

    const int          nblk_row = ncols / QK8_0;
    const size_t       nb       = (size_t) nrows * nblk_row;
    const int8_t *     qs_a     = (const int8_t *) policy.w_a();
    const int8_t *     qs_b     = (const int8_t *) policy.w_b();
    const sycl::half * d_a      = (const sycl::half *) (qs_a + nb * QK8_0);
    const sycl::half * d_b      = (const sycl::half *) (qs_b + nb * QK8_0);

    const int  tid   = it.get_local_id(0);
    const int  g     = it.get_group(0);
    const bool has_b = policy.has_b(g, nrows);

    const size_t base_a = (size_t) policy.row_a(g) * nblk_row;
    const size_t base_b = (size_t) policy.row_b(g) * nblk_row;

    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    // Each thread processes one contiguous stripe.
    int ib = 0;
    for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
        const int b = ib + tid * STRIPE;
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<STRIPE, L1UC>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                                      d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    // Distribute remaining blocks across the work-group.
    for (int b = ib + tid; b < nblk_row; b += WG) {
        simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<1, L1UC>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                                 d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    lmem[0 * WG + tid] = reduce<float>(acc_a, std::plus<>{});
    lmem[1 * WG + tid] = reduce<float>(acc_b, std::plus<>{});
    sycl::group_barrier(it.get_group());

    if (tid == 0) {
        const float sum_a = reduce<float>(block_load<float, WG>(&lmem[0 * WG], element_aligned_tag{}), std::plus<>{});
        const float sum_b = reduce<float>(block_load<float, WG>(&lmem[1 * WG], element_aligned_tag{}), std::plus<>{});

        policy.epilogue(g, nrows, sum_a, sum_b);
    }
}

template <int WG, typename Policy, bool L1UC = false>
static void q8_0_esimd_launch(const Policy & policy, const float * y, const int ncols, const int nrows,
                              const int workgroups, dpct::queue_ptr stream) {
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) workgroups * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_q8_0_reorder_esimd<WG, Policy, L1UC>(policy, y, ncols, nrows, lmem, it);
            });
    });
}

// Barrier-free Q8_0 row-pair path when nblk_row <= 16: one thread handles two rows without SLM.
static void q8_0_esimd_launch_small_k(const esimd_dmmv_row_pair_policy & policy, const float * y,
                                      const int ncols, const int nrows, dpct::queue_ptr stream) {
    constexpr int WG_PACK = 16;
    const int n_pairs  = (nrows + 1) / 2;
    const int n_groups = (n_pairs + WG_PACK - 1) / WG_PACK;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_groups * WG_PACK), sycl::range<1>(WG_PACK)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                const int g = (int) it.get_global_id(0);
                if (g >= n_pairs) {
                    return;
                }
                const int          nblk_row = ncols / QK8_0;
                const size_t       nb       = (size_t) nrows * nblk_row;
                const int8_t *     qs       = (const int8_t *) policy.vx;
                const sycl::half * d        = (const sycl::half *) (qs + nb * QK8_0);
                const bool         has_b    = policy.has_b(g, nrows);
                const size_t       base_a   = (size_t) policy.row_a(g) * nblk_row;
                const size_t       base_b   = (size_t) policy.row_b(g) * nblk_row;

                simd<float, 32> acc_a = 0.0f;
                simd<float, 32> acc_b = 0.0f;
                int b = 0;
                for (; b + 8 <= nblk_row; b += 8) {
                    simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK8_0, element_aligned_tag{});
                    q8_0_mac_stripe<8, true>(qs + (base_a + b) * QK8_0, qs + (base_b + b) * QK8_0,
                                             d + base_a + b, d + base_b + b, has_b, y_vec, acc_a, acc_b);
                }
                for (; b < nblk_row; ++b) {
                    simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK8_0, element_aligned_tag{});
                    q8_0_mac_stripe<1, true>(qs + (base_a + b) * QK8_0, qs + (base_b + b) * QK8_0,
                                             d + base_a + b, d + base_b + b, has_b, y_vec, acc_a, acc_b);
                }
                policy.epilogue(g, nrows, reduce<float>(acc_a, std::plus<>{}),
                                reduce<float>(acc_b, std::plus<>{}));
            });
    });
}

// Scale the work-group with the number of blocks per row.
template <typename Policy>
static void q8_0_esimd_launch_scaled(const Policy & policy, const float * y, const int ncols, const int nrows,
                                     const int workgroups, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);

    const int nblk_row = ncols / QK8_0;
    if (nblk_row >= 64) {
        q8_0_esimd_launch<8, Policy, true>(policy, y, ncols, nrows, workgroups, stream);
    } else if (nblk_row >= 32) {
        q8_0_esimd_launch<4, Policy, true>(policy, y, ncols, nrows, workgroups, stream);
    } else if (nblk_row >= 16) {
        q8_0_esimd_launch<2, Policy, true>(policy, y, ncols, nrows, workgroups, stream);
    } else {
        q8_0_esimd_launch<1, Policy, true>(policy, y, ncols, nrows, workgroups, stream);
    }
}

template <int WG, int STRIPE = 8, bool L1UC = false>
static void q8_0_esimd_launch_1row(const void * vx, const float * y, float * dst,
                                   const int ncols, const int nrows, dpct::queue_ptr stream) {
    const int    nblk_row = ncols / QK8_0;
    const size_t nb       = (size_t) nrows * nblk_row;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                const int8_t *     qs   = (const int8_t *) vx;
                const sycl::half * d    = (const sycl::half *) (qs + nb * QK8_0);
                const int          tid  = (int) it.get_local_id(0);
                const int          row  = (int) it.get_group(0);
                const size_t       base = (size_t) row * nblk_row;

                simd<float, 32> acc = 0.0f;
                const properties weight_props{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached> };

                int ib = 0;
                for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
                    const int                 b     = ib + tid * STRIPE;
                    simd<float, 32 * STRIPE>  y_vec = block_load<float, 32 * STRIPE>(y + (size_t) b * QK8_0, element_aligned_tag{});
                    simd<int8_t, 32 * STRIPE> qa    = L1UC ? block_load<int8_t, 32 * STRIPE>(qs + (base + b) * QK8_0, weight_props)
                                                           : block_load<int8_t, 32 * STRIPE>(qs + (base + b) * QK8_0, element_aligned_tag{});
                    simd<float, STRIPE>       da_f  = convert<float>(block_load<sycl::half, STRIPE>(d + base + b, element_aligned_tag{}));
#pragma unroll
                    for (int s = 0; s < STRIPE; ++s) {
                        simd<float, 32>  y_s  = y_vec.template select<32, 1>(s * 32);
                        simd<int8_t, 32> qa_s = qa.template select<32, 1>(s * 32);
                        const float      sa   = da_f[s];
                        acc += y_s * (convert<float>(qa_s) * sa);
                    }
                }
                for (int b = ib + tid; b < nblk_row; b += WG) {
                    simd<float, 32>  y_vec = block_load<float, 32>(y + (size_t) b * QK8_0, element_aligned_tag{});
                    simd<int8_t, 32> qa    = L1UC ? block_load<int8_t, 32>(qs + (base + b) * QK8_0, weight_props)
                                                  : block_load<int8_t, 32>(qs + (base + b) * QK8_0, element_aligned_tag{});
                    const float      da_f  = (float) d[base + b];
                    acc += y_vec * (convert<float>(qa) * da_f);
                }

                lmem[tid] = reduce<float>(acc, std::plus<>{});
                sycl::group_barrier(it.get_group());

                if (tid == 0) {
                    dst[row] = reduce<float>(block_load<float, WG>(&lmem[0], element_aligned_tag{}), std::plus<>{});
                }
            });
    });
}

template <int WG, int STRIPE, bool L1UC, int NCOLS>
static void q8_0_esimd_launch_1row_ncols(const void * vx, const float * y, float * dst,
                                         const int ncols, const int nrows,
                                         const int stride_col_y, const int stride_col_dst,
                                         dpct::queue_ptr stream) {
    const int    nblk_row = ncols / QK8_0;
    const size_t nb       = (size_t) nrows * nblk_row;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG * NCOLS), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                const int8_t *     qs   = (const int8_t *) vx;
                const sycl::half * d    = (const sycl::half *) (qs + nb * QK8_0);
                const int          tid  = (int) it.get_local_id(0);
                const int          row  = (int) it.get_group(0);
                const size_t       base = (size_t) row * nblk_row;

                simd<float, 32> acc[NCOLS];
#pragma unroll
                for (int col = 0; col < NCOLS; ++col) {
                    acc[col] = 0.0f;
                }
                const properties weight_props{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached> };

                int ib = 0;
                for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
                    const int                 b    = ib + tid * STRIPE;
                    simd<int8_t, 32 * STRIPE> qa   = L1UC ? block_load<int8_t, 32 * STRIPE>(qs + (base + b) * QK8_0, weight_props)
                                                          : block_load<int8_t, 32 * STRIPE>(qs + (base + b) * QK8_0, element_aligned_tag{});
                    simd<float, STRIPE>       da_f = convert<float>(block_load<sycl::half, STRIPE>(d + base + b, element_aligned_tag{}));
#pragma unroll
                    for (int s = 0; s < STRIPE; ++s) {
                        simd<int8_t, 32> qa_s = qa.template select<32, 1>(s * 32);
                        simd<float, 32>  w_s  = convert<float>(qa_s) * (float) da_f[s];
#pragma unroll
                        for (int col = 0; col < NCOLS; ++col) {
                            simd<float, 32> y_s = block_load<float, 32>(y + (size_t) col * stride_col_y + (size_t) (b + s) * QK8_0, element_aligned_tag{});
                            acc[col] += y_s * w_s;
                        }
                    }
                }
                for (int b = ib + tid; b < nblk_row; b += WG) {
                    simd<int8_t, 32> qa   = L1UC ? block_load<int8_t, 32>(qs + (base + b) * QK8_0, weight_props)
                                                 : block_load<int8_t, 32>(qs + (base + b) * QK8_0, element_aligned_tag{});
                    const float      da_f = (float) d[base + b];
                    simd<float, 32>  w_s  = convert<float>(qa) * da_f;
#pragma unroll
                    for (int col = 0; col < NCOLS; ++col) {
                        simd<float, 32> y_s = block_load<float, 32>(y + (size_t) col * stride_col_y + (size_t) b * QK8_0, element_aligned_tag{});
                        acc[col] += y_s * w_s;
                    }
                }

#pragma unroll
                for (int col = 0; col < NCOLS; ++col) {
                    lmem[col * WG + tid] = reduce<float>(acc[col], std::plus<>{});
                }
                sycl::group_barrier(it.get_group());

                if (tid == 0) {
#pragma unroll
                    for (int col = 0; col < NCOLS; ++col) {
                        dst[(size_t) col * stride_col_dst + row] =
                            reduce<float>(block_load<float, WG>(&lmem[col * WG], element_aligned_tag{}), std::plus<>{});
                    }
                }
            });
    });
}

void ggml_sycl_mul_mat_vec_q8_0_reorder_esimd_ncols(const void * vx, const float * y, float * dst,
                                                    int ncols, int nrows, int ncols_dst,
                                                    int stride_col_y, int stride_col_dst, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    switch (ncols_dst) {
        case 1: q8_0_esimd_launch_1row_ncols<16, 4, true, 1>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 2: q8_0_esimd_launch_1row_ncols<16, 4, true, 2>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 3: q8_0_esimd_launch_1row_ncols<16, 4, true, 3>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 4: q8_0_esimd_launch_1row_ncols<16, 4, true, 4>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q8_0 ESIMD", ncols_dst);
    }
}

static void dequantize_mul_mat_vec_q8_0_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    const int nblk_row = ncols / QK8_0;
    if (nblk_row <= 16) {
        q8_0_esimd_launch_small_k(esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, stream);
        return;
    }
    if (nblk_row >= 64 && nrows <= 512) {
        q8_0_esimd_launch_1row<8, 8, true>(vx, y, dst, ncols, nrows, stream);
        return;
    }
    q8_0_esimd_launch_scaled(esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, (nrows + 1) / 2, stream);
}

// ESIMD fused gate+up+GLU on reordered K-quant SOA weights: one output row (gate
// and up) per work-group, two independent 32-wide accumulators per super-block.
// Reuses the DMMV kernels' dequant+MAC primitive (esimd_reorder_q_traits<T>::mac_pair).
template <ggml_type T>
static void dequantize_mul_mat_vec_glu_reorder_esimd(const void * vx, const void * vgate,
                                                     const float * y, float * dst,
                                                     const int ncols, const int nrows,
                                                     const ggml_glu_op glu_op,
                                                     dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = nrows; // one output row (gate+up) per work-group
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<T>(
                    esimd_dmmv_glu_policy{ vgate, vx, dst, glu_op }, y, ncols, nrows, lmem, it);
            });
    });
}

// A dense policy applied to one route of a MUL_MAT_ID: the work-groups of all routes form one 1-D grid, `per`
// groups a route, and the dense policy sees the group index within its route.
template <typename P> struct esimd_moe_route_policy {
    P   inner;
    int per;

    ESIMD_INLINE const void * w_a() const { return inner.w_a(); }
    ESIMD_INLINE const void * w_b() const { return inner.w_b(); }

    ESIMD_INLINE int  row_a(int g) const { return inner.row_a(g % per); }
    ESIMD_INLINE int  row_b(int g) const { return inner.row_b(g % per); }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return inner.has_b(g % per, nrows); }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        inner.epilogue(g % per, nrows, sum_a, sum_b);
    }
};

// Routed-expert mat-vec on per-expert reordered K-quant slices, on the dense ESIMD kernel and its traits: each
// expert slice has the layout reorder_qw_<type> gives a dense weight of nrows rows, so the dense kernel runs on it
// unchanged. GLU: gate and up of one row per work-group, fused SwiGLU/GEGLU; otherwise a row pair per work-group.
// The activation is read as f32, so the q8_1 quantize of the sub-group path is skipped.
template <ggml_type T, bool GLU>
static void moe_reorder_esimd_launch(const void * vx_a, const void * vx_up, const float * y_base, const int32_t * ids_dev,
                                     float * dst_base, const int ncols, const int nrows, const int n_experts_used,
                                     const int n_tokens, const size_t expert_weight_stride, const size_t dst_row_stride,
                                     const size_t src1_row_stride, const size_t ids_token_stride,
                                     const size_t dst_token_stride, const size_t src1_token_stride,
                                     const ggml_glu_op glu_op, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int    per    = GLU ? nrows : (nrows + 1) / 2;
    const size_t groups = (size_t) n_tokens * n_experts_used * per;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups * GGML_SYCL_DMMV_ESIMD_WG_SIZE),
                              sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                const int g     = it.get_group(0);
                const int route = g / per;
                const int token = route / n_experts_used;
                const int slot  = route - token * n_experts_used;
                const int i02   = *(const int32_t *) ((const char *) ids_dev + (size_t) token * ids_token_stride +
                                                     (size_t) slot * sizeof(int32_t));
                float * dst = (float *) ((char *) dst_base + (size_t) token * dst_token_stride +
                                         (size_t) slot * dst_row_stride);
                if (i02 < 0) {  // skipped slot (id -1): zero rows; the whole work-group leaves before the barrier
                    if (it.get_local_id(0) == 0) {
                        const int r = GLU ? g % per : 2 * (g % per);
                        dst[r] = 0.0f;
                        if (!GLU && r + 1 < nrows) {
                            dst[r + 1] = 0.0f;
                        }
                    }
                    return;
                }
                const float * y = (const float *) ((const char *) y_base + (size_t) token * src1_token_stride +
                                                   (size_t) slot * src1_row_stride);
                const char * wa = (const char *) vx_a + (size_t) i02 * expert_weight_stride;
                if constexpr (GLU) {
                    const char * wu = (const char *) vx_up + (size_t) i02 * expert_weight_stride;
                    dequantize_mul_mat_vec_reorder_esimd<T>(
                        esimd_moe_route_policy<esimd_dmmv_glu_policy>{ { wa, wu, dst, glu_op }, per },
                        y, ncols, nrows, lmem, it);
                } else {
                    dequantize_mul_mat_vec_reorder_esimd<T>(
                        esimd_moe_route_policy<esimd_dmmv_row_pair_policy>{ { wa, dst }, per },
                        y, ncols, nrows, lmem, it);
                }
            });
    });
}

static void moe_reorder_esimd_launch_q4k_bpr2(const void * vx_base, const float * y_base, const int32_t * ids_dev,
                                             float * dst_base, const int nrows, const int n_experts_used,
                                             const size_t expert_weight_stride, const size_t dst_row_stride,
                                             const size_t src1_row_stride, dpct::queue_ptr stream) {
    const int    per    = (nrows + 1) / 2;
    const size_t groups = (size_t) n_experts_used * per;
    const size_t nb     = (size_t) nrows * 2;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups), sycl::range<1>(1)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<GGML_TYPE_Q4_K>;

                const int  g     = it.get_group(0);
                const int  slot  = g / per;
                const int  rpair = g - slot * per;
                const int  i02   = ids_dev[slot];
                float *    dst   = (float *) ((char *) dst_base + (size_t) slot * dst_row_stride);
                const int  row_a = rpair * 2;
                const int  row_b = row_a + 1;
                const bool has_b = row_b < nrows;
                if (i02 < 0) {
                    dst[row_a] = 0.0f;
                    if (has_b) {
                        dst[row_b] = 0.0f;
                    }
                    return;
                }
                const float * y  = (const float *) ((const char *) y_base + (size_t) slot * src1_row_stride);
                const char *  wa = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                const auto    pa = traits::make_ptrs(wa, nb);

                simd<float, 32> acc_a = 0.0f;
                simd<float, 32> acc_b = 0.0f;
                traits::mac_pair_bpr2(pa, (size_t) row_a * 2, pa, (size_t) row_b * 2, has_b, y, acc_a, acc_b);
                dst[row_a] = reduce<float>(acc_a, std::plus<>{});
                if (has_b) {
                    dst[row_b] = reduce<float>(acc_b, std::plus<>{});
                }
            });
    });
}

template <ggml_type T>
static void moe_reorder_esimd_launch_wg1(const void * vx_base, const float * y_base, const int32_t * ids_dev,
                                         float * dst_base, const int ncols, const int nrows, const int n_experts_used,
                                         const size_t expert_weight_stride, const size_t dst_row_stride,
                                         const size_t src1_row_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int    per                = (nrows + 1) / 2;
    const size_t groups             = (size_t) n_experts_used * per;
    const int    num_blocks_per_row = ncols / QK_K;
    const size_t nb                 = (size_t) nrows * num_blocks_per_row;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups), sycl::range<1>(1)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

                const int  g     = it.get_group(0);
                const int  slot  = g / per;
                const int  rpair = g - slot * per;
                const int  i02   = ids_dev[slot];
                float *    dst   = (float *) ((char *) dst_base + (size_t) slot * dst_row_stride);
                const int  row_a = rpair * 2;
                const int  row_b = row_a + 1;
                const bool has_b = row_b < nrows;
                if (i02 < 0) {
                    dst[row_a] = 0.0f;
                    if (has_b) {
                        dst[row_b] = 0.0f;
                    }
                    return;
                }
                const float * y  = (const float *) ((const char *) y_base + (size_t) slot * src1_row_stride);
                const char *  wa = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
                const auto    pa = traits::make_ptrs(wa, nb);

                simd<float, 32> acc_a = 0.0f;
                simd<float, 32> acc_b = 0.0f;
                for (int ib = 0; ib < num_blocks_per_row; ++ib) {
                    simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_K, element_aligned_tag{});
                    const size_t     bia   = (size_t) row_a * num_blocks_per_row + ib;
                    const size_t     bib   = (size_t) row_b * num_blocks_per_row + ib;
                    traits::mac_pair(pa, bia, pa, bib, has_b, y_vec, acc_a, acc_b);
                }
                dst[row_a] = reduce<float>(acc_a, std::plus<>{});
                if (has_b) {
                    dst[row_b] = reduce<float>(acc_b, std::plus<>{});
                }
            });
    });
}

template <ggml_type T>
static void moe_reorder_esimd_launch_glu_2row(const void * vx_up, const void * vx_gate, const float * y_base,
                                              const int32_t * ids_dev, float * dst_base, const int ncols,
                                              const int nrows, const int n_experts_used,
                                              const size_t expert_weight_stride, const size_t dst_row_stride,
                                              const size_t src1_row_stride, const ggml_glu_op glu_op,
                                              dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int    per                = (nrows + 1) / 2;
    const size_t groups             = (size_t) n_experts_used * per;
    const int    num_blocks_per_row = ncols / QK_K;
    const size_t nb                 = (size_t) nrows * num_blocks_per_row;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups), sycl::range<1>(1)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

                const int  g     = it.get_group(0);
                const int  slot  = g / per;
                const int  rpair = g - slot * per;
                const int  i02   = ids_dev[slot];
                float *    dst   = (float *) ((char *) dst_base + (size_t) slot * dst_row_stride);
                const int  r0    = rpair * 2;
                const int  r1    = r0 + 1;
                const bool has1  = r1 < nrows;
                if (i02 < 0) {
                    dst[r0] = 0.0f;
                    if (has1) {
                        dst[r1] = 0.0f;
                    }
                    return;
                }
                const float * y  = (const float *) ((const char *) y_base + (size_t) slot * src1_row_stride);
                const char *  wg = (const char *) vx_gate + (size_t) i02 * expert_weight_stride;
                const char *  wu = (const char *) vx_up   + (size_t) i02 * expert_weight_stride;
                const auto    pa = traits::make_ptrs(wg, nb);
                const auto    pb = traits::make_ptrs(wu, nb);

                simd<float, 32> acc_g0 = 0.0f;
                simd<float, 32> acc_u0 = 0.0f;
                simd<float, 32> acc_g1 = 0.0f;
                simd<float, 32> acc_u1 = 0.0f;
                for (int ib = 0; ib < num_blocks_per_row; ++ib) {
                    simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_K, element_aligned_tag{});
                    const size_t     bi0   = (size_t) r0 * num_blocks_per_row + ib;
                    traits::mac_pair(pa, bi0, pb, bi0, true, y_vec, acc_g0, acc_u0);
                    if (has1) {
                        const size_t bi1 = (size_t) r1 * num_blocks_per_row + ib;
                        traits::mac_pair(pa, bi1, pb, bi1, true, y_vec, acc_g1, acc_u1);
                    }
                }
                const esimd_dmmv_glu_policy pol{ wg, wu, dst, glu_op };
                pol.epilogue(r0, nrows, reduce<float>(acc_g0, std::plus<>{}), reduce<float>(acc_u0, std::plus<>{}));
                if (has1) {
                    pol.epilogue(r1, nrows, reduce<float>(acc_g1, std::plus<>{}), reduce<float>(acc_u1, std::plus<>{}));
                }
            });
    });
}

template <ggml_type T>
static void moe_reorder_esimd_launch_glu_1row(const void * vx_up, const void * vx_gate, const float * y_base,
                                              const int32_t * ids_dev, float * dst_base, const int ncols,
                                              const int nrows, const int n_experts_used,
                                              const size_t expert_weight_stride, const size_t dst_row_stride,
                                              const size_t src1_row_stride, const ggml_glu_op glu_op,
                                              dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const size_t groups             = (size_t) n_experts_used * nrows;
    const int    num_blocks_per_row = ncols / QK_K;
    const size_t nb                 = (size_t) nrows * num_blocks_per_row;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups), sycl::range<1>(1)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

                const int  g    = it.get_group(0);
                const int  slot = g / nrows;
                const int  row  = g - slot * nrows;
                const int  i02  = ids_dev[slot];
                float *    dst  = (float *) ((char *) dst_base + (size_t) slot * dst_row_stride);
                if (i02 < 0) {
                    dst[row] = 0.0f;
                    return;
                }
                const float * y  = (const float *) ((const char *) y_base + (size_t) slot * src1_row_stride);
                const char *  wg = (const char *) vx_gate + (size_t) i02 * expert_weight_stride;
                const char *  wu = (const char *) vx_up   + (size_t) i02 * expert_weight_stride;
                const auto    pa = traits::make_ptrs(wg, nb);
                const auto    pb = traits::make_ptrs(wu, nb);

                simd<float, 32> acc_g = 0.0f;
                simd<float, 32> acc_u = 0.0f;
                for (int ib = 0; ib < num_blocks_per_row; ++ib) {
                    simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_K, element_aligned_tag{});
                    const size_t     bi    = (size_t) row * num_blocks_per_row + ib;
                    traits::mac_pair(pa, bi, pb, bi, true, y_vec, acc_g, acc_u);
                }
                const esimd_dmmv_glu_policy pol{ wg, wu, dst, glu_op };
                pol.epilogue(row, nrows, reduce<float>(acc_g, std::plus<>{}), reduce<float>(acc_u, std::plus<>{}));
            });
    });
}

static void moe_reorder_esimd_launch_q4k_bpr2_dedup(const void * vx_base, const float * y_base,
                                                    const ggml_sycl_moe_dedup_slot * dedup, float * dst_base,
                                                    const int nrows, const int n_experts_used, const int n_tokens,
                                                    const size_t expert_weight_stride, const size_t dst_row_stride,
                                                    const size_t dst_token_stride, const size_t src1_row_stride,
                                                    const size_t src1_token_stride, dpct::queue_ptr stream) {
    const int    per    = (nrows + 1) / 2;
    const int    n_dedup_slots = n_tokens * n_experts_used;
    const size_t groups = (size_t) n_dedup_slots * per;
    const size_t nb     = (size_t) nrows * 2;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups), sycl::range<1>(1)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<GGML_TYPE_Q4_K>;

                const int g    = it.get_group(0);
                const int sidx = g / per;
                const ggml_sycl_moe_dedup_slot ds = dedup[sidx];
                if (ds.count == 0) {
                    return;
                }
                const int  rpair = g - sidx * per;
                const int  row_a = rpair * 2;
                const int  row_b = row_a + 1;
                const bool has_b = row_b < nrows;

                float * dst_ptrs[4] = {};
                const float * y_ptrs[4] = {};
                for (int m = 0; m < ds.count && m < 4; ++m) {
                    dst_ptrs[m] = (float *) ((char *) dst_base + (size_t) ds.tok[m] * dst_token_stride +
                                             (size_t) ds.slot[m] * dst_row_stride);
                    y_ptrs[m]   = (const float *) ((const char *) y_base + (size_t) ds.tok[m] * src1_token_stride +
                                                   (size_t) ds.slot[m] * src1_row_stride);
                }

                if (ds.expert_id < 0) {
                    for (int m = 0; m < ds.count && m < 4; ++m) {
                        dst_ptrs[m][row_a] = 0.0f;
                        if (has_b) {
                            dst_ptrs[m][row_b] = 0.0f;
                        }
                    }
                    return;
                }

                const char * wa = (const char *) vx_base + (size_t) ds.expert_id * expert_weight_stride;
                const auto   pa = traits::make_ptrs(wa, nb);

                simd<float, 32> acc_a[4];
                simd<float, 32> acc_b[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc_a[m] = 0.0f;
                    acc_b[m] = 0.0f;
                }
                switch (ds.count) {
                    case 1:
                        traits::mac_pair_bpr2_m<1>(pa, (size_t) row_a * 2, pa, (size_t) row_b * 2, has_b, y_ptrs, acc_a, acc_b);
                        break;
                    case 2:
                        traits::mac_pair_bpr2_m<2>(pa, (size_t) row_a * 2, pa, (size_t) row_b * 2, has_b, y_ptrs, acc_a, acc_b);
                        break;
                    case 3:
                        traits::mac_pair_bpr2_m<3>(pa, (size_t) row_a * 2, pa, (size_t) row_b * 2, has_b, y_ptrs, acc_a, acc_b);
                        break;
                    default:
                        traits::mac_pair_bpr2_m<4>(pa, (size_t) row_a * 2, pa, (size_t) row_b * 2, has_b, y_ptrs, acc_a, acc_b);
                        break;
                }
                for (int m = 0; m < ds.count && m < 4; ++m) {
                    dst_ptrs[m][row_a] = reduce<float>(acc_a[m], std::plus<>{});
                    if (has_b) {
                        dst_ptrs[m][row_b] = reduce<float>(acc_b[m], std::plus<>{});
                    }
                }
            });
    });
}

template <ggml_type T>
static void moe_reorder_esimd_launch_wg1_dedup(const void * vx_base, const float * y_base,
                                               const ggml_sycl_moe_dedup_slot * dedup, float * dst_base,
                                               const int ncols, const int nrows, const int n_experts_used,
                                               const int n_tokens, const size_t expert_weight_stride,
                                               const size_t dst_row_stride, const size_t dst_token_stride,
                                               const size_t src1_row_stride, const size_t src1_token_stride,
                                               dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int    per                = (nrows + 1) / 2;
    const size_t groups             = (size_t) n_tokens * n_experts_used * per;
    const int    num_blocks_per_row = ncols / QK_K;
    const size_t nb                 = (size_t) nrows * num_blocks_per_row;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups), sycl::range<1>(1)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

                const int g    = it.get_group(0);
                const int sidx = g / per;
                const ggml_sycl_moe_dedup_slot ds = dedup[sidx];
                if (ds.count == 0) {
                    return;
                }
                const int  rpair = g - sidx * per;
                const int  row_a = rpair * 2;
                const int  row_b = row_a + 1;
                const bool has_b = row_b < nrows;

                float * dst_ptrs[4] = {};
                const float * y_ptrs[4] = {};
                for (int m = 0; m < ds.count && m < 4; ++m) {
                    dst_ptrs[m] = (float *) ((char *) dst_base + (size_t) ds.tok[m] * dst_token_stride +
                                             (size_t) ds.slot[m] * dst_row_stride);
                    y_ptrs[m]   = (const float *) ((const char *) y_base + (size_t) ds.tok[m] * src1_token_stride +
                                                   (size_t) ds.slot[m] * src1_row_stride);
                }

                if (ds.expert_id < 0) {
                    for (int m = 0; m < ds.count && m < 4; ++m) {
                        dst_ptrs[m][row_a] = 0.0f;
                        if (has_b) {
                            dst_ptrs[m][row_b] = 0.0f;
                        }
                    }
                    return;
                }

                const char * wa = (const char *) vx_base + (size_t) ds.expert_id * expert_weight_stride;
                const auto   pa = traits::make_ptrs(wa, nb);

                simd<float, 32> acc_a[4];
                simd<float, 32> acc_b[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc_a[m] = 0.0f;
                    acc_b[m] = 0.0f;
                }
                for (int ib = 0; ib < num_blocks_per_row; ++ib) {
                    const size_t bia   = (size_t) row_a * num_blocks_per_row + ib;
                    const size_t bib   = (size_t) row_b * num_blocks_per_row + ib;
                    const size_t y_off = (size_t) ib * QK_K;
                    switch (ds.count) {
                        case 1: traits::template mac_pair_m<1>(pa, bia, pa, bib, has_b, y_off, y_ptrs, acc_a, acc_b); break;
                        case 2: traits::template mac_pair_m<2>(pa, bia, pa, bib, has_b, y_off, y_ptrs, acc_a, acc_b); break;
                        case 3: traits::template mac_pair_m<3>(pa, bia, pa, bib, has_b, y_off, y_ptrs, acc_a, acc_b); break;
                        default: traits::template mac_pair_m<4>(pa, bia, pa, bib, has_b, y_off, y_ptrs, acc_a, acc_b); break;
                    }
                }
                for (int m = 0; m < ds.count && m < 4; ++m) {
                    dst_ptrs[m][row_a] = reduce<float>(acc_a[m], std::plus<>{});
                    if (has_b) {
                        dst_ptrs[m][row_b] = reduce<float>(acc_b[m], std::plus<>{});
                    }
                }
            });
    });
}

template <ggml_type T>
static void moe_reorder_esimd_launch_glu_1row_dedup(const void * vx_up, const void * vx_gate, const float * y_base,
                                                    const ggml_sycl_moe_dedup_slot * dedup, float * dst_base,
                                                    const int ncols, const int nrows, const int n_experts_used,
                                                    const int n_tokens, const size_t expert_weight_stride,
                                                    const size_t dst_row_stride, const size_t dst_token_stride,
                                                    const size_t src1_row_stride, const size_t src1_token_stride,
                                                    const ggml_glu_op glu_op, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const size_t groups             = (size_t) n_tokens * n_experts_used * nrows;
    const int    num_blocks_per_row = ncols / QK_K;
    const size_t nb                 = (size_t) nrows * num_blocks_per_row;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups), sycl::range<1>(1)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

                const int g    = it.get_group(0);
                const int sidx = g / nrows;
                const ggml_sycl_moe_dedup_slot ds = dedup[sidx];
                if (ds.count == 0) {
                    return;
                }
                const int row = g - sidx * nrows;

                float * dst_ptrs[4] = {};
                const float * y_ptrs[4] = {};
                for (int m = 0; m < ds.count && m < 4; ++m) {
                    dst_ptrs[m] = (float *) ((char *) dst_base + (size_t) ds.tok[m] * dst_token_stride +
                                             (size_t) ds.slot[m] * dst_row_stride);
                    y_ptrs[m]   = (const float *) ((const char *) y_base + (size_t) ds.tok[m] * src1_token_stride +
                                                   (size_t) ds.slot[m] * src1_row_stride);
                }

                if (ds.expert_id < 0) {
                    for (int m = 0; m < ds.count && m < 4; ++m) {
                        dst_ptrs[m][row] = 0.0f;
                    }
                    return;
                }

                const char * wg = (const char *) vx_gate + (size_t) ds.expert_id * expert_weight_stride;
                const char * wu = (const char *) vx_up   + (size_t) ds.expert_id * expert_weight_stride;
                const auto   pa = traits::make_ptrs(wg, nb);
                const auto   pb = traits::make_ptrs(wu, nb);

                simd<float, 32> acc_g[4];
                simd<float, 32> acc_u[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc_g[m] = 0.0f;
                    acc_u[m] = 0.0f;
                }
                for (int ib = 0; ib < num_blocks_per_row; ++ib) {
                    const size_t bi    = (size_t) row * num_blocks_per_row + ib;
                    const size_t y_off = (size_t) ib * QK_K;
                    switch (ds.count) {
                        case 1: traits::template mac_pair_m<1>(pa, bi, pb, bi, true, y_off, y_ptrs, acc_g, acc_u); break;
                        case 2: traits::template mac_pair_m<2>(pa, bi, pb, bi, true, y_off, y_ptrs, acc_g, acc_u); break;
                        case 3: traits::template mac_pair_m<3>(pa, bi, pb, bi, true, y_off, y_ptrs, acc_g, acc_u); break;
                        default: traits::template mac_pair_m<4>(pa, bi, pb, bi, true, y_off, y_ptrs, acc_g, acc_u); break;
                    }
                }
                for (int m = 0; m < ds.count && m < 4; ++m) {
                    const esimd_dmmv_glu_policy pol{ wg, wu, dst_ptrs[m], glu_op };
                    pol.epilogue(row, nrows, reduce<float>(acc_g[m], std::plus<>{}), reduce<float>(acc_u[m], std::plus<>{}));
                }
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_glu_reorder_esimd(enum ggml_type src0_type, enum ggml_glu_op glu_op,
                                                  const void * vx_up, const void * vx_gate, const float * y,
                                                  const int32_t * ids_dev, float * dst_base, int ncols, int nrows,
                                                  int n_experts_used, size_t expert_weight_stride, size_t dst_row_stride,
                                                  size_t src1_row_stride, dpct::queue_ptr stream, int n_tokens,
                                                  size_t dst_token_stride, size_t src1_token_stride,
                                                  const ggml_sycl_moe_dedup_slot * dedup) {
    if ((src0_type != GGML_TYPE_IQ4_XS && src0_type != GGML_TYPE_Q4_K && src0_type != GGML_TYPE_Q5_K) ||
        ncols % QK_K != 0 || (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU)) {
        return false;
    }
    if (n_tokens >= 2 && dedup != nullptr && ncols / QK_K <= 16) {
        if (src0_type == GGML_TYPE_IQ4_XS) {
            moe_reorder_esimd_launch_glu_1row_dedup<GGML_TYPE_IQ4_XS>(
                vx_up, vx_gate, y, dedup, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride,
                glu_op, stream);
        } else if (src0_type == GGML_TYPE_Q4_K) {
            moe_reorder_esimd_launch_glu_1row_dedup<GGML_TYPE_Q4_K>(
                vx_up, vx_gate, y, dedup, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride,
                glu_op, stream);
        } else {
            moe_reorder_esimd_launch_glu_1row_dedup<GGML_TYPE_Q5_K>(
                vx_up, vx_gate, y, dedup, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride,
                glu_op, stream);
        }
        return true;
    }
    if (n_tokens != 1) {
        return false;
    }
    const size_t groups = (size_t) n_experts_used * ((nrows + 1) / 2);
    if (ncols / QK_K <= 16 && groups >= 1024) {
        if (src0_type == GGML_TYPE_IQ4_XS) {
            moe_reorder_esimd_launch_glu_1row<GGML_TYPE_IQ4_XS>(vx_up, vx_gate, y, ids_dev, dst_base, ncols, nrows,
                n_experts_used, expert_weight_stride, dst_row_stride, src1_row_stride, glu_op, stream);
        } else if (src0_type == GGML_TYPE_Q4_K) {
            moe_reorder_esimd_launch_glu_1row<GGML_TYPE_Q4_K>(vx_up, vx_gate, y, ids_dev, dst_base, ncols, nrows,
                n_experts_used, expert_weight_stride, dst_row_stride, src1_row_stride, glu_op, stream);
        } else {
            moe_reorder_esimd_launch_glu_1row<GGML_TYPE_Q5_K>(vx_up, vx_gate, y, ids_dev, dst_base, ncols, nrows,
                n_experts_used, expert_weight_stride, dst_row_stride, src1_row_stride, glu_op, stream);
        }
    } else if (src0_type == GGML_TYPE_IQ4_XS) {
        moe_reorder_esimd_launch<GGML_TYPE_IQ4_XS, true>(vx_gate, vx_up, y, ids_dev, dst_base, ncols, nrows,
            n_experts_used, 1, expert_weight_stride, dst_row_stride, src1_row_stride, 0, 0, 0, glu_op, stream);
    } else if (src0_type == GGML_TYPE_Q4_K) {
        moe_reorder_esimd_launch<GGML_TYPE_Q4_K, true>(vx_gate, vx_up, y, ids_dev, dst_base, ncols, nrows,
            n_experts_used, 1, expert_weight_stride, dst_row_stride, src1_row_stride, 0, 0, 0, glu_op, stream);
    } else {
        moe_reorder_esimd_launch<GGML_TYPE_Q5_K, true>(vx_gate, vx_up, y, ids_dev, dst_base, ncols, nrows,
            n_experts_used, 1, expert_weight_stride, dst_row_stride, src1_row_stride, 0, 0, 0, glu_op, stream);
    }
    return true;
}

bool ggml_sycl_mul_mat_vec_q_id_reorder_esimd(enum ggml_type src0_type, const void * vx_base, const float * y,
                                              const int32_t * ids_dev, float * dst_base, int ncols, int nrows,
                                              int n_experts_used, size_t expert_weight_stride, size_t dst_row_stride,
                                              size_t src1_row_stride, dpct::queue_ptr stream, int n_tokens,
                                              size_t dst_token_stride, size_t src1_token_stride,
                                              const ggml_sycl_moe_dedup_slot * dedup) {
    if (ncols % QK_K != 0) {
        return false;
    }
    if (src0_type == GGML_TYPE_Q4_K) {
        const size_t groups = (size_t) n_tokens * n_experts_used * ((nrows + 1) / 2);
        if (n_tokens >= 2 && dedup != nullptr && ncols == 2 * QK_K && groups >= 2048) {
            moe_reorder_esimd_launch_q4k_bpr2_dedup(vx_base, y, dedup, dst_base, nrows,
                n_experts_used, n_tokens, expert_weight_stride, dst_row_stride, dst_token_stride,
                src1_row_stride, src1_token_stride, stream);
            return true;
        }
        if (n_tokens >= 2 && dedup != nullptr && ncols / QK_K <= 8 && groups >= 2048) {
            moe_reorder_esimd_launch_wg1_dedup<GGML_TYPE_Q4_K>(vx_base, y, dedup, dst_base, ncols, nrows,
                n_experts_used, n_tokens, expert_weight_stride, dst_row_stride, dst_token_stride,
                src1_row_stride, src1_token_stride, stream);
            return true;
        }
        if (n_tokens != 1) {
            return false;
        }
        if (ncols == 2 * QK_K && groups >= 2048) {
            moe_reorder_esimd_launch_q4k_bpr2(vx_base, y, ids_dev, dst_base, nrows,
                n_experts_used, expert_weight_stride, dst_row_stride, src1_row_stride, stream);
        } else if (ncols / QK_K <= 8 && groups >= 2048) {
            moe_reorder_esimd_launch_wg1<GGML_TYPE_Q4_K>(vx_base, y, ids_dev, dst_base, ncols, nrows,
                n_experts_used, expert_weight_stride, dst_row_stride, src1_row_stride, stream);
        } else {
            moe_reorder_esimd_launch<GGML_TYPE_Q4_K, false>(vx_base, nullptr, y, ids_dev, dst_base, ncols, nrows,
                n_experts_used, 1, expert_weight_stride, dst_row_stride, src1_row_stride, 0, 0, 0, GGML_GLU_OP_SWIGLU, stream);
        }
        return true;
    }
    if (n_tokens != 1 || src0_type != GGML_TYPE_Q3_K) {
        return false;
    }
    // one token: the token strides are never applied
    moe_reorder_esimd_launch<GGML_TYPE_Q3_K, false>(vx_base, nullptr, y, ids_dev, dst_base, ncols, nrows,
        n_experts_used, 1, expert_weight_stride, dst_row_stride, src1_row_stride, 0, 0, 0, GGML_GLU_OP_SWIGLU, stream);
    return true;
}

bool ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(enum ggml_type src0_type, enum ggml_glu_op glu_op,
                                                        const void * vx, const void * vgate, const float * y,
                                                        float * dst, int ncols, int nrows, dpct::queue_ptr stream) {
    switch (src0_type) {
        case GGML_TYPE_Q2_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q2_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q3_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q3_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q4_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q4_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q5_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q5_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q6_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q6_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q8_0:
            q8_0_esimd_launch_scaled(esimd_dmmv_glu_policy{ vgate, vx, dst, glu_op }, y, ncols, nrows, nrows, stream);
            return true;
        default:
            return false;
    }
}

template <int WG, int NCOLS>
static void mul_mat_vec_f32_esimd_launch(const float * vx, const float * y, float * dst,
                                         const int ncols, const int nrows,
                                         const int stride_col_y, const int stride_col_dst,
                                         dpct::queue_ptr stream) {
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) workgroups * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                using namespace sycl::ext::intel::esimd;
                if constexpr (WG > 1) {
                    slm_init<WG * NCOLS * 8>();
                }

                const int  tid   = it.get_local_id(0);
                const int  g     = it.get_group(0);
                const int  row_a = g * 2;
                const int  row_b = g * 2 + 1;
                const bool has_b = row_b < nrows;

                const float * xa = vx + (size_t) row_a * ncols;
                const float * xb = has_b ? (vx + (size_t) row_b * ncols) : xa;

                simd<float, 64> acc_a[NCOLS];
                simd<float, 64> acc_b[NCOLS];
#pragma unroll
                for (int col = 0; col < NCOLS; ++col) {
                    acc_a[col] = 0.0f;
                    acc_b[col] = 0.0f;
                }

                const properties w_props{
                    cache_hint_L1<cache_hint::uncached>,
                    cache_hint_L2<cache_hint::cached>
                };

                int c = 0;
                for (; c + WG * 64 <= ncols; c += WG * 64) {
                    const int off = c + tid * 64;
                    simd<float, 64> va = block_load<float, 64>(xa + off, w_props);
                    simd<float, 64> vb = has_b ? block_load<float, 64>(xb + off, w_props) : simd<float, 64>(0.0f);
#pragma unroll
                    for (int col = 0; col < NCOLS; ++col) {
                        simd<float, 64> yv = block_load<float, 64>(y + (size_t) col * stride_col_y + off, element_aligned_tag{});
                        acc_a[col] += yv * va;
                        if (has_b) {
                            acc_b[col] += yv * vb;
                        }
                    }
                }
                for (int off = c + tid * 64; off + 64 <= ncols; off += WG * 64) {
                    simd<float, 64> va = block_load<float, 64>(xa + off, w_props);
                    simd<float, 64> vb = has_b ? block_load<float, 64>(xb + off, w_props) : simd<float, 64>(0.0f);
#pragma unroll
                    for (int col = 0; col < NCOLS; ++col) {
                        simd<float, 64> yv = block_load<float, 64>(y + (size_t) col * stride_col_y + off, element_aligned_tag{});
                        acc_a[col] += yv * va;
                        if (has_b) {
                            acc_b[col] += yv * vb;
                        }
                    }
                }

                float sum_a[NCOLS];
                float sum_b[NCOLS];
#pragma unroll
                for (int col = 0; col < NCOLS; ++col) {
                    sum_a[col] = reduce<float>(acc_a[col], std::plus<>{});
                    sum_b[col] = has_b ? reduce<float>(acc_b[col], std::plus<>{}) : 0.0f;
                }

                const int rem_start = (ncols / 64) * 64;
                if (tid == 0) {
                    for (int k = rem_start; k < ncols; ++k) {
                        const float xak = xa[k];
                        const float xbk = has_b ? xb[k] : 0.0f;
#pragma unroll
                        for (int col = 0; col < NCOLS; ++col) {
                            const float yk = y[(size_t) col * stride_col_y + k];
                            sum_a[col] += yk * xak;
                            if (has_b) {
                                sum_b[col] += yk * xbk;
                            }
                        }
                    }
                }

                if constexpr (WG > 1) {
#pragma unroll
                    for (int col = 0; col < NCOLS; ++col) {
                        simd<float, 2> pair_sum;
                        pair_sum[0] = sum_a[col];
                        pair_sum[1] = sum_b[col];
                        slm_block_store<float, 2>((uint32_t) (tid * NCOLS + col) * 8u, pair_sum);
                    }
                    sycl::group_barrier(it.get_group());

                    if (tid == 0) {
                        simd<float, WG * NCOLS * 2> all = slm_block_load<float, WG * NCOLS * 2>(0);
#pragma unroll
                        for (int col = 0; col < NCOLS; ++col) {
                            float ta = 0.0f;
                            float tb = 0.0f;
#pragma unroll
                            for (int p = 0; p < WG; ++p) {
                                const int idx = (p * NCOLS + col) * 2;
                                ta += all[idx + 0];
                                tb += all[idx + 1];
                            }
                            float * dcol = dst + (size_t) col * stride_col_dst;
                            dcol[row_a] = ta;
                            if (has_b) {
                                dcol[row_b] = tb;
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int col = 0; col < NCOLS; ++col) {
                        float * dcol = dst + (size_t) col * stride_col_dst;
                        dcol[row_a] = sum_a[col];
                        if (has_b) {
                            dcol[row_b] = sum_b[col];
                        }
                    }
                }
            });
    });
}

template <int NCOLS>
static void mul_mat_vec_f32_esimd_dispatch_wg(const float * vx, const float * y, float * dst,
                                              int ncols, int nrows, int stride_col_y, int stride_col_dst,
                                              dpct::queue_ptr stream) {
    if (nrows <= 4 && ncols >= 2048) {
        mul_mat_vec_f32_esimd_launch<32, NCOLS>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
    } else if (ncols >= 512) {
        mul_mat_vec_f32_esimd_launch<8, NCOLS>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
    } else if (ncols >= 128) {
        mul_mat_vec_f32_esimd_launch<2, NCOLS>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
    } else {
        mul_mat_vec_f32_esimd_launch<1, NCOLS>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
    }
}

void ggml_sycl_mul_mat_vec_f32_esimd(const float * vx, const float * y, float * dst,
                                     int ncols, int nrows, int ncols_dst,
                                     int stride_col_y, int stride_col_dst, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols_dst > 0);
    while (ncols_dst > 0) {
        const int c = std::min(ncols_dst, 8);
        switch (c) {
            case 1: mul_mat_vec_f32_esimd_dispatch_wg<1>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            case 2: mul_mat_vec_f32_esimd_dispatch_wg<2>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            case 3: mul_mat_vec_f32_esimd_dispatch_wg<3>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            case 4: mul_mat_vec_f32_esimd_dispatch_wg<4>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            case 5: mul_mat_vec_f32_esimd_dispatch_wg<5>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            case 6: mul_mat_vec_f32_esimd_dispatch_wg<6>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            case 7: mul_mat_vec_f32_esimd_dispatch_wg<7>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            case 8: mul_mat_vec_f32_esimd_dispatch_wg<8>(vx, y, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
            default: GGML_ABORT("unsupported ncols_dst=%d for F32 ESIMD", c);
        }
        y   += (size_t) c * stride_col_y;
        dst += (size_t) c * stride_col_dst;
        ncols_dst -= c;
    }
}

struct esimd_mul_mat_vec_f32_topk_moe_kernel {
    uint32_t * done_cnt;
    const float * vx;
    const float * y;
    float * logits;
    float * weights;
    int32_t * ids;
    int ncols;
    int nrows;
    float scale_val;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        constexpr int WG = 8;
        slm_init<576>();

        const int tid        = it.get_local_id(0);
        const int g          = it.get_group(0);
        const int workgroups = nrows / 4;
        const int row0       = g * 4;

        const float * x0 = vx + (size_t) (row0 + 0) * ncols;
        const float * x1 = vx + (size_t) (row0 + 1) * ncols;
        const float * x2 = vx + (size_t) (row0 + 2) * ncols;
        const float * x3 = vx + (size_t) (row0 + 3) * ncols;

        const properties w_props{
            cache_hint_L1<cache_hint::uncached>,
            cache_hint_L2<cache_hint::cached>,
            alignment<16>
        };

        simd<float, 64> acc0 = 0.0f;
        simd<float, 64> acc1 = 0.0f;
        simd<float, 64> acc2 = 0.0f;
        simd<float, 64> acc3 = 0.0f;

        int c = 0;
        for (; c + WG * 64 <= ncols; c += WG * 64) {
            const int off = c + tid * 64;
            simd<float, 64> yv = block_load<float, 64>(y + off, element_aligned_tag{});
            simd<float, 64> v0 = block_load<float, 64>(x0 + off, w_props);
            simd<float, 64> v1 = block_load<float, 64>(x1 + off, w_props);
            simd<float, 64> v2 = block_load<float, 64>(x2 + off, w_props);
            simd<float, 64> v3 = block_load<float, 64>(x3 + off, w_props);
            acc0 += yv * v0;
            acc1 += yv * v1;
            acc2 += yv * v2;
            acc3 += yv * v3;
        }
        for (int off = c + tid * 64; off + 64 <= ncols; off += WG * 64) {
            simd<float, 64> yv = block_load<float, 64>(y + off, element_aligned_tag{});
            simd<float, 64> v0 = block_load<float, 64>(x0 + off, w_props);
            simd<float, 64> v1 = block_load<float, 64>(x1 + off, w_props);
            simd<float, 64> v2 = block_load<float, 64>(x2 + off, w_props);
            simd<float, 64> v3 = block_load<float, 64>(x3 + off, w_props);
            acc0 += yv * v0;
            acc1 += yv * v1;
            acc2 += yv * v2;
            acc3 += yv * v3;
        }

        float sum0 = reduce<float>(acc0, std::plus<>{});
        float sum1 = reduce<float>(acc1, std::plus<>{});
        float sum2 = reduce<float>(acc2, std::plus<>{});
        float sum3 = reduce<float>(acc3, std::plus<>{});

        const int rem_start = (ncols / 64) * 64;
        if (tid == 0) {
            for (int k = rem_start; k < ncols; ++k) {
                const float yk = y[k];
                sum0 += yk * x0[k];
                sum1 += yk * x1[k];
                sum2 += yk * x2[k];
                sum3 += yk * x3[k];
            }
        }

        simd<float, 4> s4;
        s4[0] = sum0;
        s4[1] = sum1;
        s4[2] = sum2;
        s4[3] = sum3;
        slm_block_store<float, 4>((uint32_t) tid * 16u, s4);
        sycl::group_barrier(it.get_group());

        if (tid == 0) {
            simd<float, WG * 4> all = slm_block_load<float, WG * 4>(0);
            float t0 = 0.0f;
            float t1 = 0.0f;
            float t2 = 0.0f;
            float t3 = 0.0f;
#pragma unroll
            for (int p = 0; p < WG; ++p) {
                t0 += all[p * 4 + 0];
                t1 += all[p * 4 + 1];
                t2 += all[p * 4 + 2];
                t3 += all[p * 4 + 3];
            }

            const properties l1uc_l2wb_16{
                cache_hint_L1<cache_hint::uncached>,
                cache_hint_L2<cache_hint::write_back>,
                alignment<16>
            };
            simd<float, 4> t4;
            t4[0] = t0;
            t4[1] = t1;
            t4[2] = t2;
            t4[3] = t3;
            block_store<float, 4>(logits + row0, t4, l1uc_l2wb_16);
            fence<memory_kind::global, fence_flush_op::evict, fence_scope::gpu>();

            const uint32_t old = sycl::ext::intel::experimental::esimd::lsc_atomic_update<
                atomic_op::inc, uint32_t, 1,
                sycl::ext::intel::experimental::esimd::lsc_data_size::default_size,
                sycl::ext::intel::experimental::esimd::cache_hint::uncached,
                sycl::ext::intel::experimental::esimd::cache_hint::write_back>(done_cnt, 0u)[0];

            const uint32_t is_last = (old == (uint32_t) (workgroups - 1)) ? 1u : 0u;
            if (is_last != 0u) {
                block_store<uint32_t, 4>(done_cnt, simd<uint32_t, 4>(0u), l1uc_l2wb_16);
            }
            slm_block_store<uint32_t, 4>(512u, simd<uint32_t, 4>(is_last));
        }
        sycl::group_barrier(it.get_group());

        if (slm_block_load<uint32_t, 4>(512u)[0] == 0u) {
            return;
        }
        fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();

        const properties l1uc_l2c_16{
            cache_hint_L1<cache_hint::uncached>,
            cache_hint_L2<cache_hint::cached>,
            alignment<16>
        };
        simd<float, 32> v = block_load<float, 32>(logits + tid * 32, l1uc_l2c_16);
        v.merge(-FLT_MAX, v != v);
        const simd<uint32_t, 32> ids_local = simd<uint32_t, 32>(0u, 1u) + (uint32_t) (tid * 32);

        simd<float, 8>   top_v;
        simd<int32_t, 8> top_id;
        simd_mask<32>    alive = 1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            simd<float, 32> va = -INFINITY;
            va.merge(v, alive);
            const float mv = hmax<float>(va);
            simd<uint32_t, 32> cand = 256u;
            cand.merge(ids_local, alive & (va == mv));
            const uint32_t bid = hmin<uint32_t>(cand);
            top_v[k]  = mv;
            top_id[k] = (int32_t) bid;
            alive &= (ids_local != bid);
        }

        slm_block_store<float, 8>((uint32_t) tid * 32u, top_v);
        slm_block_store<int32_t, 8>(256u + (uint32_t) tid * 32u, top_id);
        sycl::group_barrier(it.get_group());

        if (tid == 0) {
            simd<float, 32>   v0 = slm_block_load<float, 32>(0u);
            simd<float, 32>   v1 = slm_block_load<float, 32>(128u);
            simd<int32_t, 32> i0 = slm_block_load<int32_t, 32>(256u);
            simd<int32_t, 32> i1 = slm_block_load<int32_t, 32>(384u);

            simd<int32_t, 8> out_ids;
            simd<float, 8>   out_z;
            simd_mask<32>    a0 = 1;
            simd_mask<32>    a1 = 1;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                simd<float, 32>   vmax = -INFINITY;
                simd<int32_t, 32> imax = 256;
                vmax.merge(v0, a0);
                imax.merge(i0, a0);
                const simd_mask<32> take1 = a1 & ((!a0) | (v1 > vmax) | ((v1 == vmax) & (i1 < imax)));
                vmax.merge(v1, take1);
                imax.merge(i1, take1);

                const float         max_val = hmax<float>(vmax);
                const simd_mask<32> valid   = a0 | a1;
                simd<uint32_t, 32>  cand_id = 256u;
                cand_id.merge(convert<uint32_t>(imax), valid & (vmax == max_val));
                const uint32_t best_id = hmin<uint32_t>(cand_id);
                out_ids[k] = (int32_t) best_id;
                out_z[k]   = max_val;
                a0 &= (i0 != (int32_t) best_id);
                a1 &= (i1 != (int32_t) best_id);
            }

            simd<float, 16> z16 = -INFINITY;
            z16.select<8, 1>(0) = out_z;
            const float max_z = out_z[0];
            constexpr float LOG2E = 1.4426950408889634f;
            simd<float, 16> w16 = 0.0f;
            if (max_z > -INFINITY && max_z < INFINITY) {
                const simd_mask<16> valid_m = z16 > -INFINITY;
                w16 = exp2((z16 - max_z) * LOG2E);
                w16.merge(0.0f, !valid_m);
            }
            const float w_sum     = reduce<float>(w16, std::plus<>{});
            const float inv_w_sum = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
            const simd<float, 8> out_w = w16.select<8, 1>(0) * (inv_w_sum * scale_val);
            block_store<int32_t, 8>(ids, out_ids, element_aligned_tag{});
            block_store<float, 8>(weights, out_w, element_aligned_tag{});
        }
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }
};

void ggml_sycl_mul_mat_vec_f32_topk_moe_esimd(uint32_t * done_cnt, const float * vx, const float * y,
                                              float * logits, float * weights, int32_t * ids,
                                              int ncols, int nrows, float scale_val, dpct::queue_ptr stream) {
    GGML_ASSERT(nrows == 256);
    constexpr int WG = 8;
    const int workgroups = nrows / 4;
    esimd_mul_mat_vec_f32_topk_moe_kernel kern{
        done_cnt, vx, y, logits, weights, ids, ncols, nrows, scale_val
    };
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) workgroups * WG), sycl::range<1>(WG)), kern);
    });
}

#endif // GGML_SYCL_DMMV_HAS_ESIMD

void ggml_sycl_op_dequantize_mul_mat_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    // on some GPUs it is faster to convert src1 to half and to use half precision intrinsics
#ifdef GGML_SYCL_F16
    ggml_sycl_pool_alloc<sycl::half> src1_dfloat_a(ctx.pool());
    sycl::half *src1_dfloat = nullptr; // dfloat == half

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // The ESIMD Q8_0 kernel reads F32 activations.
    const bool q8_0_esimd = src0->type == GGML_TYPE_Q8_0 && g_ggml_sycl_enable_esimd &&
                            ((ggml_tensor_extra_gpu *) dst->src[0]->extra) &&
                            ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder;
#else
    const bool q8_0_esimd = false;
#endif

    bool src1_convert_f16 =
        src0->type == GGML_TYPE_Q1_0 ||
        src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_1 ||
        src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_Q5_1 ||
        (src0->type == GGML_TYPE_Q8_0 && !q8_0_esimd) || src0->type == GGML_TYPE_F16 ||
        src0->type == GGML_TYPE_BF16;

    if (src1_convert_f16) {
        scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                             " : converting src1 to fp16");
        src1_dfloat = src1_dfloat_a.alloc(ne00);
        const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
        GGML_ASSERT(to_fp16_sycl != nullptr);
        to_fp16_sycl(src1_ddf_i, src1_dfloat, ne00, stream);
    }
#else
    const dfloat * src1_dfloat = (const dfloat *) src1_ddf_i; // dfloat == float, no conversion
#endif // GGML_SYCL_F16

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
            if ((ggml_tensor_extra_gpu*)dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                launch_dequantize_mul_mat_vec_reorder<QK1_0, QR1_0, QK1_0/8, dequantize_q1_0_reorder>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            } else {
                launch_dequantize_mul_mat_vec<QK1_0, QR1_0, dequantize_q1_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q4_0:
            if ((ggml_tensor_extra_gpu*)dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                launch_dequantize_mul_mat_vec_reorder<QK4_0, QR4_0, QK4_0/2, dequantize_q4_0_reorder>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            } else {
                launch_dequantize_mul_mat_vec<QK4_0, QR4_0, dequantize_q4_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q4_1:
            launch_dequantize_mul_mat_vec<QK4_1, QR4_1, dequantize_q4_1>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
        case GGML_TYPE_Q5_0:
            launch_dequantize_mul_mat_vec<QK5_0, QR5_0, dequantize_q5_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
        case GGML_TYPE_Q5_1:
            launch_dequantize_mul_mat_vec<QK5_1, QR5_1, dequantize_q5_1>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
        case GGML_TYPE_Q8_0:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q8_0_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                } else
#endif
                {
                    launch_dequantize_mul_mat_vec_reorder<QK8_0, QR8_0, QK8_0, dequantize_q8_0_reorder>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec<QK8_0, QR8_0, dequantize_q8_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q2_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q2_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q2_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2, dequantize_mul_mat_vec_q2_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q3_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q3_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q3_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q3_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q4_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q4_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q4_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q4_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q5_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q5_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q5_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q5_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q6_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q6_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q6_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q6_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_F16:
            convert_mul_mat_vec_f16_sycl(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
#ifdef GGML_SYCL_DMMV_HAS_BF16
        case GGML_TYPE_BF16:
            convert_mul_mat_vec_bf16_sycl(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
#endif
        default:
            printf("ggml_sycl_op_dequantize_mul_mat_vec unsupported GGML_TYPE %d\n", src0->type);
            GGML_ABORT("fatal error");
    }

    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_ncols);
    GGML_UNUSED(src1_padded_row_size);
    GGML_UNUSED(ctx);
}
