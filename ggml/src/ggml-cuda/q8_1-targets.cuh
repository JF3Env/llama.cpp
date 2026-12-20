#pragma once

#include "common.cuh"

// Matches MMQ_FEW_NCOLS, MMQ_FEW_Q8_1_INT4, and sizeof(block_q8_1_mmq) without pulling in mmq.cuh.
static constexpr int GGML_CUDA_Q8_1_FEW_NCOLS = 8;
static constexpr int GGML_CUDA_Q8_1_FEW_INT4  = 4 * WARP_SIZE + 4 * 4;
static constexpr int GGML_CUDA_Q8_1_MMQ_INT4  = 9; // sizeof(block_q8_1_mmq) / sizeof(int4) = 144 / 16
static constexpr int GGML_CUDA_Q8_1_FEW_UNIT  = QK_K;      // values per unit of an MMQ_FEW tile row
static constexpr int GGML_CUDA_Q8_1_MMQ_UNIT  = 4 * QK8_1; // values per block_q8_1_mmq

// which q8_1 copies a producer writes besides its F32 output; a kernel variant per mode
enum ggml_cuda_q8_1_mode : int {
    GGML_CUDA_Q8_1_NONE    = 0,
    GGML_CUDA_Q8_1_MMVQ    = 1, // block_q8_1 rows only
    GGML_CUDA_Q8_1_FEW_D4  = 2, // MMQ_FEW tiles with the D4 layout only
    GGML_CUDA_Q8_1_FEW_DS4 = 3, // MMQ_FEW tiles with the DS4 layout only
    GGML_CUDA_Q8_1_FEW_ANY = 4, // MMQ_FEW tiles and block_q8_1 rows, each when its pointer is set
    GGML_CUDA_Q8_1_MMQ_D4  = 5,
    GGML_CUDA_Q8_1_MMQ_DS4 = 6,
    GGML_CUDA_Q8_1_MMQ_ANY = 7,
    GGML_CUDA_Q8_1_N_MODES = 8,
};

static constexpr __host__ __device__ bool ggml_cuda_q8_1_mode_rows(int mode) {
    return mode == GGML_CUDA_Q8_1_MMVQ || mode == GGML_CUDA_Q8_1_FEW_ANY || mode == GGML_CUDA_Q8_1_MMQ_ANY;
}
static constexpr __host__ __device__ bool ggml_cuda_q8_1_mode_tiles(int mode) { return mode >= GGML_CUDA_Q8_1_FEW_D4; }
static constexpr __host__ __device__ bool ggml_cuda_q8_1_mode_mmq(int mode)   { return mode >= GGML_CUDA_Q8_1_MMQ_D4; }

// the coarse mode of kernels that check the pointers at run time
enum ggml_cuda_q8_1_kind : int {
    GGML_CUDA_Q8_1_KIND_NONE = 0,
    GGML_CUDA_Q8_1_KIND_ROWS = 1, // block_q8_1 rows only
    GGML_CUDA_Q8_1_KIND_FEW  = 2, // MMQ_FEW tiles and block_q8_1 rows, each when its pointer is set
    GGML_CUDA_Q8_1_KIND_MMQ  = 3, // MMQ tiles and block_q8_1 rows, each when its pointer is set
    GGML_CUDA_Q8_1_N_KINDS   = 4,
};

// the mode of the stores of a kernel of q8_1 kind
static constexpr __host__ __device__ int ggml_cuda_q8_1_kind_mode(int kind) {
    return kind == GGML_CUDA_Q8_1_KIND_ROWS ? GGML_CUDA_Q8_1_MMVQ :
           kind == GGML_CUDA_Q8_1_KIND_FEW  ? GGML_CUDA_Q8_1_FEW_ANY :
           kind == GGML_CUDA_Q8_1_KIND_MMQ  ? GGML_CUDA_Q8_1_MMQ_ANY : GGML_CUDA_Q8_1_NONE;
}

// how a producer output may map onto the src1 of the matmul that reads it
enum ggml_cuda_q8_1_shape : int {
    GGML_CUDA_Q8_1_SHAPE_NONE     = 0, // no tiles, block_q8_1 rows only
    GGML_CUDA_Q8_1_SHAPE_DIRECT   = 1, // same shape
    GGML_CUDA_Q8_1_SHAPE_COLLAPSE = 2, // dims 0 and 1 of the producer form one row of src1
    GGML_CUDA_Q8_1_SHAPE_ANY_2D   = 3, // any 2D src1 with the same number of elements
};

struct ggml_cuda_q8_1_targets {
    void *  mmvq     = nullptr; // block_q8_1 rows for MMVQ
    int4 *  d4       = nullptr; // tiles with the D4 layout
    int4 *  ds4      = nullptr; // tiles with the DS4 layout
    bool    mmq      = false;   // the tiles are MMQ tiles, else MMQ_FEW tiles
    bool    collapse = false;   // dims 0 and 1 of the producer form one tile row
    int64_t ne10     = 0;       // src1 shape of the tiles
    int64_t ne11     = 0;

    bool tiles()   const { return d4 != nullptr || ds4 != nullptr; }
    bool any()     const { return mmvq != nullptr || tiles(); }
    bool has_few() const { return tiles() && !mmq; }
    bool has_mmq() const { return tiles() && mmq; }

    ggml_cuda_q8_1_mode mode() const {
        if (!tiles()) {
            return mmvq != nullptr ? GGML_CUDA_Q8_1_MMVQ : GGML_CUDA_Q8_1_NONE;
        }
        if (mmvq == nullptr && (d4 == nullptr) != (ds4 == nullptr)) {
            if (mmq) {
                return d4 != nullptr ? GGML_CUDA_Q8_1_MMQ_D4 : GGML_CUDA_Q8_1_MMQ_DS4;
            }
            return d4 != nullptr ? GGML_CUDA_Q8_1_FEW_D4 : GGML_CUDA_Q8_1_FEW_DS4;
        }
        return mmq ? GGML_CUDA_Q8_1_MMQ_ANY : GGML_CUDA_Q8_1_FEW_ANY;
    }

    ggml_cuda_q8_1_kind kind() const {
        return has_mmq() ? GGML_CUDA_Q8_1_KIND_MMQ : has_few() ? GGML_CUDA_Q8_1_KIND_FEW :
            mmvq != nullptr ? GGML_CUDA_Q8_1_KIND_ROWS : GGML_CUDA_Q8_1_KIND_NONE;
    }
};

// calls f(std::integral_constant<int, mode>{}) for a mode in [0, n_modes)
template <int n_modes, int m = 0, typename F>
static void ggml_cuda_q8_1_dispatch(const int mode, F && f) {
    if constexpr (m < n_modes) {
        if (mode == m) {
            f(std::integral_constant<int, m>{});
            return;
        }
        ggml_cuda_q8_1_dispatch<n_modes, m + 1>(mode, f);
    } else {
        GGML_ABORT("invalid q8_1 mode %d", mode);
    }
}
