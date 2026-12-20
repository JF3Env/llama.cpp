#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4070 / Ada Lovelace
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
                if (!small_k && halve_iters && type == GGML_TYPE_Q8_0) {
                    return 8;
                }
                return 4;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1, bool half_warp = false) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return half_warp ? 2 * nwarps : nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                if (small_k) {
                    return half_warp ? 2 * nwarps : nwarps;
                }
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return half_warp ? 2 * nwarps : nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                if (small_k) {
                    return half_warp ? 2 * nwarps : nwarps;
                }
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type>
static constexpr __host__ __device__ int mmvq_iq_smem_lut_words() {
    return (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) ? NGRID_IQ1S :
           (type == GGML_TYPE_IQ2_XXS)                          ? 256 * 2 :
           (type == GGML_TYPE_IQ2_XS)                           ? 512 * 2 :
           (type == GGML_TYPE_IQ2_S)                            ? 1024 * 2 :
           (type == GGML_TYPE_IQ3_XXS)                          ? 256 :
           (type == GGML_TYPE_IQ3_S)                            ? 512 : 0;
}

template <ggml_type type>
static __device__ __forceinline__ const uint32_t * mmvq_iq_global_lut() {
    if constexpr (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
        return iq1s_grid_gpu;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        return (const uint32_t *) iq2xxs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        return (const uint32_t *) iq2xs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        return (const uint32_t *) iq2s_grid;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        return iq3xxs_grid;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        return iq3s_grid;
    } else {
        return nullptr;
    }
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_load_iq_smem_lut(uint32_t * __restrict__ s_lut, int tid, int nthreads) {
    constexpr int smem_lut_words = mmvq_iq_smem_lut_words<type>();
    if constexpr (smem_lut_words > 0) {
        const uint32_t * src_lut = mmvq_iq_global_lut<type>();
        if ((((uintptr_t) src_lut) & 15) == 0 && (smem_lut_words % 4) == 0) {
            const uint4 * src4 = (const uint4 *) src_lut;
            uint4       * dst4 = (uint4 *) s_lut;
            constexpr int smem_lut_vec4 = smem_lut_words / 4;
#pragma unroll 4
            for (int i = tid; i < smem_lut_vec4; i += nthreads) {
                dst4[i] = src4[i];
            }
        } else {
#pragma unroll 4
            for (int i = tid; i < smem_lut_words; i += nthreads) {
                s_lut[i] = src_lut[i];
            }
        }
        __syncthreads();
    }
}

template <ggml_type type>
static __device__ __forceinline__ float mmvq_vec_dot_iq_smem_u(
        const void * __restrict__ vbq, const int * __restrict__ u, const float2 ds,
        const int * __restrict__ sumy_iq1m, const int kbx_abs, const int kqs,
        const uint32_t * __restrict__ s_lut) {
    if constexpr (type == GGML_TYPE_IQ1_S) {
        const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx_abs;
        const int qs_packed = get_int_b2(bq1->qs, kqs);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq1->qh[kqs];
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = s_lut[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
            sumi = ggml_cuda_dp4a(grid0, u[l0 + 0], sumi);
            sumi = ggml_cuda_dp4a(grid1, u[l0 + 1], sumi);
        }
        const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
        return d1q * (ds.x*sumi + ds.y*delta);
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx_abs;
        const int qs_packed = get_int_b4(bq1->qs, kqs);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        int sumi[2] = {0};
        float sumf[2] = {0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2*kqs + l0/4] >> (4 * ((l0/2) % 2));
            const int grid = s_lut[qs[l0/2] | ((qhl & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
            sumi[l0/4] = ggml_cuda_dp4a(grid0, u[l0 + 0], sumi[l0/4]);
            sumi[l0/4] = ggml_cuda_dp4a(grid1, u[l0 + 1], sumi[l0/4]);
            const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
            sumf[l0/4] += delta * sumy_iq1m[l0/2];
        }
        const uint16_t * sc = (const uint16_t *) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d = __half2float(scale.f16) * ds.x;
        const int tmp = sc[kqs/2] >> (6*(kqs%2));
        const int sc0 = 2*((tmp >> 0) & 0x07) + 1;
        const int sc1 = 2*((tmp >> 3) & 0x07) + 1;
        return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx_abs;
        const int q2 = get_int_b2(bq2->qs, kqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
        int sumi = 0;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = s_lut2[aux8[k0/2]];
            const uint32_t s8 = iq_unpack_ksigns_byte(aux32 >> (7 * k0 / 2));
            const uint32_t signs0 = iq_expand_signs4(s8 & 0x0Fu);
            const int grid0 = iq_apply_signs4(grid_pos.x, signs0);
            sumi = ggml_cuda_dp4a(grid0, u[k0 + 0], sumi);
            const uint32_t signs1 = iq_expand_signs4(s8 >> 4);
            const int grid1 = iq_apply_signs4(grid_pos.y, signs1);
            sumi = ggml_cuda_dp4a(grid1, u[k0 + 1], sumi);
        }
        const int ls = aux32 >> 27 | 1;
        sumi = sumi * ls / 8;
        return (__half2float(bq2->d) * ds.x) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx_abs;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
        const uint16_t * q2 = (const uint16_t *) &q2_packed;
        const int ls0 = bq2->scales[kqs/2] & 0x0F;
        const int ls1 = bq2->scales[kqs/2] >> 4;
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = s_lut2[q2[l0/2] & 0x1FF];
            const uint32_t s8 = iq_unpack_ksigns_byte(q2[l0/2] >> 9);
            const uint32_t signs0 = iq_expand_signs4(s8 & 0x0Fu);
            const int grid_l = iq_apply_signs4(grid_pos.x, signs0);
            const uint32_t signs1 = iq_expand_signs4(s8 >> 4);
            const int grid_h = iq_apply_signs4(grid_pos.y, signs1);
            if (l0 < 4) {
                sumi0 = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi0);
                sumi0 = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi0);
            } else {
                sumi1 = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi1);
                sumi1 = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi1);
            }
        }
        const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
        return (__half2float(bq2->d) * ds.x) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx_abs;
        const int qs_packed = get_int_b2(bq2->qs, kqs/2);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq2->qh[kqs/2];
        const uint32_t signs_packed_32 = (uint32_t) get_int_b2(bq2->qs, QK_K/32 + kqs/2);
        const int ls0 = bq2->scales[kqs/2] & 0x0F;
        const int ls1 = bq2->scales[kqs/2] >> 4;
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = s_lut2[qs[l0/2] | ((qh << (8 - l0)) & 0x300)];
            const uint32_t signs0 = iq_expand_signs4((signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu);
            const uint32_t signs1 = iq_expand_signs4((signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu);
            const int grid_l = iq_apply_signs4(grid_pos.x, signs0);
            const int grid_h = iq_apply_signs4(grid_pos.y, signs1);
            if (l0 < 4) {
                sumi0 = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi0);
                sumi0 = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi0);
            } else {
                sumi1 = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi1);
                sumi1 = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi1);
            }
        }
        const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
        return (__half2float(bq2->d) * ds.x) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx_abs;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + kqs/2);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid_l0 = s_lut[q3[l0 + 0]];
            const uint32_t grid_h0 = s_lut[q3[l0 + 1]];
            const uint32_t s8 = iq_unpack_ksigns_byte(aux32 >> (7*l0/2));
            const uint32_t signs0 = iq_expand_signs4(s8 & 0x0Fu);
            const int grid_l = iq_apply_signs4(grid_l0, signs0);
            const uint32_t signs1 = iq_expand_signs4(s8 >> 4);
            const int grid_h = iq_apply_signs4(grid_h0, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi);
            sumi = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi);
        }
        const int ls = aux32 >> 28;
        sumi = (ls*sumi + sumi/2)/2;
        return (__half2float(bq3->d) * ds.x) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx_abs;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq3->qh[kqs/2];
        const uint32_t signs_packed_32 = (uint32_t) get_int_b2(bq3->signs, kqs/2);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid_l0 = s_lut[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t grid_h0 = s_lut[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const uint32_t signs0 = iq_expand_signs4((signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu);
            const uint32_t signs1 = iq_expand_signs4((signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu);
            const int grid_l = iq_apply_signs4(grid_l0, signs0);
            const int grid_h = iq_apply_signs4(grid_h0, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u[l0 + 0], sumi);
            sumi = ggml_cuda_dp4a(grid_h, u[l0 + 1], sumi);
        }
        sumi *= 1 + 2*((bq3->scales[kqs/4] >> ((kqs << 1) & 0x04)) & 0x0F);
        return (__half2float(bq3->d) * ds.x) * sumi;
    } else {
        GGML_UNUSED_VARS(vbq, u, ds, sumy_iq1m, kbx_abs, kqs, s_lut);
        return 0.0f;
    }
}

template <ggml_type type, int ncols_dst>
static __device__ __forceinline__ void mmvq_vec_dot_iq_smem_mcol(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const uint32_t stride_col_y,
        const int kbx_abs, const int kby, const int kqs, const uint32_t * __restrict__ s_lut,
        float (&acc)[ncols_dst]) {
    if constexpr (type == GGML_TYPE_IQ1_S) {
        const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx_abs;
        const int qs_packed = get_int_b2(bq1->qs, kqs);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq1->qh[kqs];
        int sumi[ncols_dst] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid  = s_lut[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 & bq8 = y[j*stride_col_y + kby + kqs];
                sumi[j] = ggml_cuda_dp4a(grid0, get_int_b4(bq8.qs, l0 + 0), sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid1, get_int_b4(bq8.qs, l0 + 1), sumi[j]);
            }
        }
        const float d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float2 ds = __half22float2(y[j*stride_col_y + kby + kqs].ds);
            acc[j] += d1q * (ds.x*sumi[j] + ds.y*delta);
        }
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx_abs;
        const int qs_packed = get_int_b4(bq1->qs, kqs);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        int   sumi0[ncols_dst] = {0};
        int   sumi1[ncols_dst] = {0};
        float sumf0[ncols_dst] = {0.0f};
        float sumf1[ncols_dst] = {0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl   = bq1->qh[2*kqs + l0/4] >> (4 * ((l0/2) % 2));
            const int grid  = s_lut[qs[l0/2] | ((qhl & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
            const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 & bq8 = y[j*stride_col_y + kby + kqs];
                const int u0 = get_int_b4(bq8.qs, l0 + 0);
                const int u1 = get_int_b4(bq8.qs, l0 + 1);
                int sy = ggml_cuda_dp4a(u0, 0x01010101, 0);
                sy = ggml_cuda_dp4a(u1, 0x01010101, sy);
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid0, u0, sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid1, u1, sumi0[j]);
                    sumf0[j] += delta * sy;
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid0, u0, sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid1, u1, sumi1[j]);
                    sumf1[j] += delta * sy;
                }
            }
        }
        const uint16_t * sc = (const uint16_t *) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d_w = __half2float(scale.f16);
        const int tmp   = sc[kqs/2] >> (6*(kqs%2));
        const int sc0   = 2*((tmp >> 0) & 0x07) + 1;
        const int sc1   = 2*((tmp >> 3) & 0x07) + 1;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float d = d_w * __low2float(y[j*stride_col_y + kby + kqs].ds);
            acc[j] += d * ((sumi0[j] + sumf0[j]) * sc0 + (sumi1[j] + sumf1[j]) * sc1);
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx_abs;
        const int q2 = get_int_b2(bq2->qs, kqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
        int sumi[ncols_dst] = {0};
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = s_lut2[aux8[k0/2]];
            const uint32_t s8    = iq_unpack_ksigns_byte(aux32 >> (7 * k0 / 2));
            const int grid0      = iq_apply_signs4(grid_pos.x, iq_expand_signs4(s8 & 0x0Fu));
            const int grid1      = iq_apply_signs4(grid_pos.y, iq_expand_signs4(s8 >> 4));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 & bq8 = y[j*stride_col_y + kby + (kqs/2)];
                sumi[j] = ggml_cuda_dp4a(grid0, get_int_b4(bq8.qs, k0 + 0), sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid1, get_int_b4(bq8.qs, k0 + 1), sumi[j]);
            }
        }
        const int   ls  = aux32 >> 27 | 1;
        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float dsx = __low2float(y[j*stride_col_y + kby + (kqs/2)].ds);
            acc[j] += (d_w * dsx) * ((sumi[j] * ls) / 8);
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx_abs;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
        const uint16_t * q2  = (const uint16_t *) &q2_packed;
        const int ls0 = bq2->scales[kqs/2] & 0x0F;
        const int ls1 = bq2->scales[kqs/2] >> 4;
        int sumi0[ncols_dst] = {0};
        int sumi1[ncols_dst] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = s_lut2[q2[l0/2] & 0x1FF];
            const uint32_t s8    = iq_unpack_ksigns_byte(q2[l0/2] >> 9);
            const int grid_l     = iq_apply_signs4(grid_pos.x, iq_expand_signs4(s8 & 0x0Fu));
            const int grid_h     = iq_apply_signs4(grid_pos.y, iq_expand_signs4(s8 >> 4));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 & bq8 = y[j*stride_col_y + kby + (kqs/2)];
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid_l, get_int_b4(bq8.qs, l0 + 0), sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid_h, get_int_b4(bq8.qs, l0 + 1), sumi0[j]);
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid_l, get_int_b4(bq8.qs, l0 + 0), sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid_h, get_int_b4(bq8.qs, l0 + 1), sumi1[j]);
                }
            }
        }
        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float dsx = __low2float(y[j*stride_col_y + kby + (kqs/2)].ds);
            const int sumi  = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
            acc[j] += (d_w * dsx) * sumi;
        }
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx_abs;
        const int qs_packed  = get_int_b2(bq2->qs, kqs/2);
        const uint8_t * qs   = (const uint8_t *) &qs_packed;
        const int qh         = bq2->qh[kqs/2];
        const uint32_t signs_packed_32 = (uint32_t) get_int_b2(bq2->qs, QK_K/32 + kqs/2);
        const int ls0 = bq2->scales[kqs/2] & 0x0F;
        const int ls1 = bq2->scales[kqs/2] >> 4;
        int sumi0[ncols_dst] = {0};
        int sumi1[ncols_dst] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = s_lut2[qs[l0/2] | ((qh << (8 - l0)) & 0x300)];
            const int grid_l     = iq_apply_signs4(grid_pos.x, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu));
            const int grid_h     = iq_apply_signs4(grid_pos.y, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 & bq8 = y[j*stride_col_y + kby + (kqs/2)];
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid_l, get_int_b4(bq8.qs, l0 + 0), sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid_h, get_int_b4(bq8.qs, l0 + 1), sumi0[j]);
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid_l, get_int_b4(bq8.qs, l0 + 0), sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid_h, get_int_b4(bq8.qs, l0 + 1), sumi1[j]);
                }
            }
        }
        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float dsx = __low2float(y[j*stride_col_y + kby + (kqs/2)].ds);
            const int sumi  = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
            acc[j] += (d_w * dsx) * sumi;
        }
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx_abs;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t * q3   = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + kqs/2);
        int sumi[ncols_dst]  = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid_l0 = s_lut[q3[l0 + 0]];
            const uint32_t grid_h0 = s_lut[q3[l0 + 1]];
            const uint32_t s8      = iq_unpack_ksigns_byte(aux32 >> (7*l0/2));
            const int grid_l       = iq_apply_signs4(grid_l0, iq_expand_signs4(s8 & 0x0Fu));
            const int grid_h       = iq_apply_signs4(grid_h0, iq_expand_signs4(s8 >> 4));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 & bq8 = y[j*stride_col_y + kby + (kqs/2)];
                sumi[j] = ggml_cuda_dp4a(grid_l, get_int_b4(bq8.qs, l0 + 0), sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid_h, get_int_b4(bq8.qs, l0 + 1), sumi[j]);
            }
        }
        const int   ls  = aux32 >> 28;
        const float d_w = __half2float(bq3->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float dsx = __low2float(y[j*stride_col_y + kby + (kqs/2)].ds);
            acc[j] += (d_w * dsx) * ((ls*sumi[j] + sumi[j]/2)/2);
        }
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx_abs;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t * qs   = (const uint8_t *) &qs_packed;
        const int qh         = bq3->qh[kqs/2];
        const uint32_t signs_packed_32 = (uint32_t) get_int_b2(bq3->signs, kqs/2);
        int sumi[ncols_dst]  = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid_l0 = s_lut[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t grid_h0 = s_lut[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const int grid_l       = iq_apply_signs4(grid_l0, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu));
            const int grid_h       = iq_apply_signs4(grid_h0, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 & bq8 = y[j*stride_col_y + kby + (kqs/2)];
                sumi[j] = ggml_cuda_dp4a(grid_l, get_int_b4(bq8.qs, l0 + 0), sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid_h, get_int_b4(bq8.qs, l0 + 1), sumi[j]);
            }
        }
        const int   sc  = 1 + 2*((bq3->scales[kqs/4] >> ((kqs << 1) & 0x04)) & 0x0F);
        const float d_w = __half2float(bq3->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float dsx = __low2float(y[j*stride_col_y + kby + (kqs/2)].ds);
            acc[j] += (d_w * dsx) * (sumi[j] * sc);
        }
    } else {
        GGML_UNUSED_VARS(vbq, y, stride_col_y, kbx_abs, kby, kqs, s_lut, acc);
    }
}

template <ggml_type type, int ncols_dst>
static __device__ __forceinline__ void mmvq_vec_dot_iq_u_mcol(
        const void * __restrict__ vbq,
        const int (&u)[ncols_dst][8], const float2 (&ds)[ncols_dst], const int (&sumy_iq1m)[ncols_dst][4],
        const int kbx_abs, const int kqs, const uint32_t * __restrict__ s_lut,
        float (&acc)[ncols_dst]) {
    if constexpr (type == GGML_TYPE_IQ1_S) {
        const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx_abs;
        const int qs_packed = get_int_b2(bq1->qs, kqs);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bq1->qh[kqs];
        int sumi[ncols_dst] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid  = s_lut[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumi[j] = ggml_cuda_dp4a(grid0, u[j][l0 + 0], sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid1, u[j][l0 + 1], sumi[j]);
            }
        }
        const float d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] += d1q * (ds[j].x*sumi[j] + ds[j].y*delta);
        }
    } else if constexpr (type == GGML_TYPE_IQ1_M) {
        const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx_abs;
        const int qs_packed = get_int_b4(bq1->qs, kqs);
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        int   sumi0[ncols_dst] = {0};
        int   sumi1[ncols_dst] = {0};
        float sumf0[ncols_dst] = {0.0f};
        float sumf1[ncols_dst] = {0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl   = bq1->qh[2*kqs + l0/4] >> (4 * ((l0/2) % 2));
            const int grid  = s_lut[qs[l0/2] | ((qhl & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
            const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid0, u[j][l0 + 0], sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid1, u[j][l0 + 1], sumi0[j]);
                    sumf0[j] += delta * sumy_iq1m[j][l0/2];
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid0, u[j][l0 + 0], sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid1, u[j][l0 + 1], sumi1[j]);
                    sumf1[j] += delta * sumy_iq1m[j][l0/2];
                }
            }
        }
        const uint16_t * sc = (const uint16_t *) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d_w = __half2float(scale.f16);
        const int tmp   = sc[kqs/2] >> (6*(kqs%2));
        const int sc0   = 2*((tmp >> 0) & 0x07) + 1;
        const int sc1   = 2*((tmp >> 3) & 0x07) + 1;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float d = d_w * ds[j].x;
            acc[j] += d * ((sumi0[j] + sumf0[j]) * sc0 + (sumi1[j] + sumf1[j]) * sc1);
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx_abs;
        const int q2 = get_int_b2(bq2->qs, kqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
        int sumi[ncols_dst] = {0};
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = s_lut2[aux8[k0/2]];
            const uint32_t s8    = iq_unpack_ksigns_byte(aux32 >> (7 * k0 / 2));
            const int grid0      = iq_apply_signs4(grid_pos.x, iq_expand_signs4(s8 & 0x0Fu));
            const int grid1      = iq_apply_signs4(grid_pos.y, iq_expand_signs4(s8 >> 4));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumi[j] = ggml_cuda_dp4a(grid0, u[j][k0 + 0], sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid1, u[j][k0 + 1], sumi[j]);
            }
        }
        const int   ls  = aux32 >> 27 | 1;
        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] += (d_w * ds[j].x) * ((sumi[j] * ls) / 8);
        }
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx_abs;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
        const uint16_t * q2  = (const uint16_t *) &q2_packed;
        const int ls0 = bq2->scales[kqs/2] & 0x0F;
        const int ls1 = bq2->scales[kqs/2] >> 4;
        int sumi0[ncols_dst] = {0};
        int sumi1[ncols_dst] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = s_lut2[q2[l0/2] & 0x1FF];
            const uint32_t s8    = iq_unpack_ksigns_byte(q2[l0/2] >> 9);
            const int grid_l     = iq_apply_signs4(grid_pos.x, iq_expand_signs4(s8 & 0x0Fu));
            const int grid_h     = iq_apply_signs4(grid_pos.y, iq_expand_signs4(s8 >> 4));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid_l, u[j][l0 + 0], sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid_h, u[j][l0 + 1], sumi0[j]);
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid_l, u[j][l0 + 0], sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid_h, u[j][l0 + 1], sumi1[j]);
                }
            }
        }
        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const int sumi = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
            acc[j] += (d_w * ds[j].x) * sumi;
        }
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const uint2 * s_lut2 = (const uint2 *) s_lut;
        const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx_abs;
        const int qs_packed  = get_int_b2(bq2->qs, kqs/2);
        const uint8_t * qs   = (const uint8_t *) &qs_packed;
        const int qh         = bq2->qh[kqs/2];
        const uint32_t signs_packed_32 = (uint32_t) get_int_b2(bq2->qs, QK_K/32 + kqs/2);
        const int ls0 = bq2->scales[kqs/2] & 0x0F;
        const int ls1 = bq2->scales[kqs/2] >> 4;
        int sumi0[ncols_dst] = {0};
        int sumi1[ncols_dst] = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = s_lut2[qs[l0/2] | ((qh << (8 - l0)) & 0x300)];
            const int grid_l     = iq_apply_signs4(grid_pos.x, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu));
            const int grid_h     = iq_apply_signs4(grid_pos.y, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (l0 < 4) {
                    sumi0[j] = ggml_cuda_dp4a(grid_l, u[j][l0 + 0], sumi0[j]);
                    sumi0[j] = ggml_cuda_dp4a(grid_h, u[j][l0 + 1], sumi0[j]);
                } else {
                    sumi1[j] = ggml_cuda_dp4a(grid_l, u[j][l0 + 0], sumi1[j]);
                    sumi1[j] = ggml_cuda_dp4a(grid_h, u[j][l0 + 1], sumi1[j]);
                }
            }
        }
        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const int sumi = (sumi0[j]*ls0 + sumi1[j]*ls1 + (sumi0[j] + sumi1[j])/2)/4;
            acc[j] += (d_w * ds[j].x) * sumi;
        }
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx_abs;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t * q3   = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + kqs/2);
        int sumi[ncols_dst]  = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid_l0 = s_lut[q3[l0 + 0]];
            const uint32_t grid_h0 = s_lut[q3[l0 + 1]];
            const uint32_t s8      = iq_unpack_ksigns_byte(aux32 >> (7*l0/2));
            const int grid_l       = iq_apply_signs4(grid_l0, iq_expand_signs4(s8 & 0x0Fu));
            const int grid_h       = iq_apply_signs4(grid_h0, iq_expand_signs4(s8 >> 4));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumi[j] = ggml_cuda_dp4a(grid_l, u[j][l0 + 0], sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid_h, u[j][l0 + 1], sumi[j]);
            }
        }
        const int   ls  = aux32 >> 28;
        const float d_w = __half2float(bq3->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] += (d_w * ds[j].x) * ((ls*sumi[j] + sumi[j]/2)/2);
        }
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx_abs;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t * qs   = (const uint8_t *) &qs_packed;
        const int qh         = bq3->qh[kqs/2];
        const uint32_t signs_packed_32 = (uint32_t) get_int_b2(bq3->signs, kqs/2);
        int sumi[ncols_dst]  = {0};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t grid_l0 = s_lut[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const uint32_t grid_h0 = s_lut[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const int grid_l       = iq_apply_signs4(grid_l0, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 0)) & 0x0Fu));
            const int grid_h       = iq_apply_signs4(grid_h0, iq_expand_signs4((signs_packed_32 >> (4 * l0 + 4)) & 0x0Fu));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumi[j] = ggml_cuda_dp4a(grid_l, u[j][l0 + 0], sumi[j]);
                sumi[j] = ggml_cuda_dp4a(grid_h, u[j][l0 + 1], sumi[j]);
            }
        }
        const int   sc  = 1 + 2*((bq3->scales[kqs/4] >> ((kqs << 1) & 0x04)) & 0x0F);
        const float d_w = __half2float(bq3->d);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] += (d_w * ds[j].x) * (sumi[j] * sc);
        }
    } else {
        GGML_UNUSED_VARS(vbq, u, ds, sumy_iq1m, kbx_abs, kqs, s_lut, acc);
    }
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_load_q8_1_for_iq(
        const block_q8_1 * __restrict__ y, const int kby, const int kqs,
        int (&u)[8], float2 & ds, int (&sumy_iq1m)[4]) {
    const int q8_off = (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) ? kqs : (kqs / 2);
    const block_q8_1 & bq8 = y[kby + q8_off];
#pragma unroll
    for (int l0 = 0; l0 < 8; ++l0) {
        u[l0] = get_int_b4(bq8.qs, l0);
    }
    if constexpr (type == GGML_TYPE_IQ1_S) {
        ds = __half22float2(bq8.ds);
    } else {
        ds = make_float2(__low2float(bq8.ds), 0.0f);
    }
    if constexpr (type == GGML_TYPE_IQ1_M) {
#pragma unroll
        for (int l0 = 0; l0 < 4; ++l0) {
            int sy = ggml_cuda_dp4a(u[2*l0 + 0], 0x01010101, 0);
            sumy_iq1m[l0] = ggml_cuda_dp4a(u[2*l0 + 1], 0x01010101, sy);
        }
    }
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_load_q8_1_for_q45_K(
        const block_q8_1 * __restrict__ bq8_1, const int iqs,
        int (&u)[2 * QR4_K], int (&sumu)[QR4_K], float (&d8)[QR4_K]) {
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q8_off     = (iqs / 2) % 4;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *) bq8i->qs + q8_off;
        u[2*i + 0] = q8[0];
        u[2*i + 1] = q8[4];
        sumu[i] = ggml_cuda_dp4a(0x01010101, u[2*i + 1], ggml_cuda_dp4a(0x01010101, u[2*i + 0], 0));
    }
}

template <ggml_type type>
static __device__ __forceinline__ float mmvq_vec_dot_q45_K_u(
        const void * __restrict__ vbq, const int (&u)[2 * QR4_K], const int (&sumu)[QR4_K],
        const float (&d8)[QR4_K], const int kbx_abs, const int iqs) {
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q_off      = (iqs / 2) % 4;
    if constexpr (type == GGML_TYPE_Q4_K) {
        const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx_abs;
        const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * q_off);
        const int v0 = q4[0];
        const int v1 = q4[4];
        const uint16_t * scales = (const uint16_t *) bq4_K->scales;
        const int j  = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const int v0i  = (v0 >> (4 * i)) & 0x0F0F0F0F;
            const int v1i  = (v1 >> (4 * i)) & 0x0F0F0F0F;
            const int dot1 = ggml_cuda_dp4a(v1i, u[2*i + 1], ggml_cuda_dp4a(v0i, u[2*i + 0], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (sumu[i] * m[i]);
        }
        const float2 dm4f = __half22float2(bq4_K->dm);
        return dm4f.x * sumf_d - dm4f.y * sumf_m;
    } else {
        const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx_abs;
        const int * ql = (const int *) (bq5_K->qs + 16 * bq8_offset + 4 * q_off);
        const int * qh = (const int *) (bq5_K->qh + 4 * q_off);
        const int vl0 = ql[0];
        const int vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset;
        const int vh1 = qh[4] >> bq8_offset;
        const uint16_t * scales = (const uint16_t *) bq5_K->scales;
        const int j  = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m  = sc + 2;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const int v0i  = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            const int v1i  = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
            const int dot1 = ggml_cuda_dp4a(v0i, u[2*i + 0], ggml_cuda_dp4a(v1i, u[2*i + 1], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (sumu[i] * m[i]);
        }
        const float2 dm5f = __half22float2(bq5_K->dm);
        return dm5f.x * sumf_d - dm5f.y * sumf_m;
    }
}

// Stores v to element i of dst, a tensor of type type_dst (F32 or BF16).
static __device__ __forceinline__ void mmvq_store_dst(void * dst, const ggml_type type_dst, const int64_t i, const float v) {
    if (type_dst == GGML_TYPE_BF16) {
        ((nv_bfloat16 *) dst)[i] = ggml_cuda_cast<nv_bfloat16>(v);
    } else {
        ((float *) dst)[i] = v;
    }
}

// Loads element i of a fused bias, F32 or BF16 (only with a BF16 dst).
static __device__ __forceinline__ float mmvq_load_bias(const void * bias, const ggml_type type_bias, const int64_t i) {
    if (type_bias == GGML_TYPE_BF16) {
        return ggml_cuda_cast<float>(((const nv_bfloat16 *) bias)[i]);
    }
    return ((const float *) bias)[i];
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool smem_lut = false, bool half_warp = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps, half_warp);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int hw_unroll = (half_warp && small_k && ncols_dst == 1 && !has_fusion &&
                               rows_per_cuda_block == 2 * nwarps && warp_size == 32 && (qi / vdr <= 16) &&
                               (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) ? 2 : 1;
    constexpr int sk_unroll = (!half_warp && small_k && ncols_dst == 1 && !has_fusion &&
                               rows_per_cuda_block == nwarps && warp_size == 32 &&
                               type == GGML_TYPE_Q4_K) ? 4 : 1;
    constexpr int cta_rows  = rows_per_cuda_block * hw_unroll * sk_unroll;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = cta_rows*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0) {
                const uint32_t block_step = gridDim.x * cta_rows;
                for (uint32_t r0 = row0; r0 < nrows_dst; r0 += block_step) {
                    for (uint32_t i = threadIdx.x; i < cta_rows; i += warp_size) {
                        if (r0 + i < nrows_dst) {
                            mmvq_store_dst(dst, type_dst, sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + r0 + i, 0.0f);
                        }
                    }
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    // Half-warp-per-row fast path (16 threads/row, zero barriers):
    // When hw_unroll == 2 (!has_fusion for IQ* and Q4_K/Q5_K), each half-warp computes 2 contiguous rows
    // reusing hoisted Q8_1 activations in registers and writing float2, cutting y loads 2x while preserving full SM occupancy.
    constexpr int k_threads = qi / vdr;
    if constexpr (half_warp && small_k && ncols_dst == 1 && rows_per_cuda_block == 2 * nwarps && warp_size == 32 && k_threads <= 16) {
        constexpr int hw_size = 16;
        const int sub_warp = threadIdx.x / hw_size;
        const int sub_lane = threadIdx.x % hw_size;
        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        const int kbx = sub_lane / k_threads;
        const int kqs = vdr * (sub_lane % k_threads);

        if constexpr (hw_unroll == 2) {
            const int row_base = row0 + (2 * threadIdx.y + sub_warp) * 2;
            if (uint32_t(row_base) >= nrows_dst) {
                return;
            }
            const int kbx_base = sample_x*stride_sample_x + channel_x*stride_channel_x;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            if (kbx < blocks_per_row_x) {
                const int kby = kbx * (qk / QK8_1);
                if constexpr (mmvq_iq_smem_lut_words<type>() > 0) {
                    const uint32_t * lut_ptr = mmvq_iq_global_lut<type>();
                    int u[8];
                    float2 ds;
                    int sumy_iq1m[4];
                    mmvq_load_q8_1_for_iq<type>(y, kby, kqs, u, ds, sumy_iq1m);
                    acc0 = mmvq_vec_dot_iq_smem_u<type>(vx, u, ds, sumy_iq1m, kbx_base + row_base*stride_row_x + kbx, kqs, lut_ptr);
                    if (uint32_t(row_base + 1) < nrows_dst) {
                        acc1 = mmvq_vec_dot_iq_smem_u<type>(vx, u, ds, sumy_iq1m, kbx_base + (row_base + 1)*stride_row_x + kbx, kqs, lut_ptr);
                    }
                } else {
                    int   u[2 * QR4_K];
                    int   sumu[QR4_K];
                    float d8[QR4_K];
                    mmvq_load_q8_1_for_q45_K<type>(&y[kby], kqs, u, sumu, d8);
                    acc0 = mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + row_base*stride_row_x + kbx, kqs);
                    if (uint32_t(row_base + 1) < nrows_dst) {
                        acc1 = mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (row_base + 1)*stride_row_x + kbx, kqs);
                    }
                }
            }
            acc0 = warp_reduce_sum<hw_size, true>(acc0);
            acc1 = warp_reduce_sum<hw_size, true>(acc1);
            if (sub_lane == 0) {
                const int64_t i_p = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row_base;
                float * dst_p = (float *) dst + i_p;
                if (type_dst == GGML_TYPE_F32 && uint32_t(row_base + 1) < nrows_dst && ((((uintptr_t) dst_p) & 7) == 0)) {
                    *(float2 *) dst_p = make_float2(acc0, acc1);
                } else {
                    mmvq_store_dst(dst, type_dst, i_p, acc0);
                    if (uint32_t(row_base + 1) < nrows_dst) {
                        mmvq_store_dst(dst, type_dst, i_p + 1, acc1);
                    }
                }
            }
            GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst, use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale);
            return;
        }

        const int row = row0 + 2 * threadIdx.y + sub_warp;

        float x_bias_val     = 0.0f;
        float gate_bias_val  = 0.0f;
        float x_scale_val    = 1.0f;
        float gate_scale_val = 1.0f;
        if constexpr (has_fusion) {
            if (sub_lane == 0) {
                const uint32_t channel_bias = ids ? channel_x : channel_dst;
                if (use_bias) {
                    x_bias_val = mmvq_load_bias(fusion.x_bias, fusion.x_bias_type, sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row);
                }
                if (use_gate_bias) {
                    gate_bias_val = gate_bias[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row];
                }
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (use_scale) {
                        x_scale_val = x_scale[ids ? channel_x : 0];
                    }
                    if (use_gate_scale) {
                        gate_scale_val = gate_scale[ids ? channel_x : 0];
                    }
                }
            }
        }

        const int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;

        float acc = 0.0f;
        float acc_gate = 0.0f;
        if (kbx < blocks_per_row_x) {
            const int kby = kbx * (qk/QK8_1);
            acc = vec_dot_q_cuda(vx, &y[kby], kbx_row + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    acc_gate = vec_dot_q_cuda(vgate, &y[kby], kbx_row + kbx, kqs);
                }
            }
        }

        acc = warp_reduce_sum<hw_size, true>(acc);
        if constexpr (has_fusion) {
            if (use_gate) {
                acc_gate = warp_reduce_sum<hw_size, true>(acc_gate);
            }
        }

        if (sub_lane == 0) {
            float result = acc;
            if constexpr (has_fusion) {
                if constexpr (type == GGML_TYPE_NVFP4) {
                    result *= x_scale_val;
                }
                result += x_bias_val;
                if (use_gate) {
                    float gate_value = acc_gate;
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        gate_value *= gate_scale_val;
                    }
                    gate_value += gate_bias_val;
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            mmvq_store_dst(dst, type_dst, sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row, result);
        }
        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, acc_gate, x_bias_val, gate_bias_val, x_scale_val, gate_scale_val);
        }
        if constexpr (type != GGML_TYPE_NVFP4) {
            GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scale_val, gate_scale_val);
        }
        GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst);
        return;
    } else if constexpr (!has_fusion && !smem_lut && small_k && ncols_dst > 1 && warp_size == 32 && k_threads <= 16 &&
                         ((half_warp && rows_per_cuda_block == 2 * nwarps) || (!half_warp && rows_per_cuda_block == nwarps))) {
        // Zero-barrier multi-column short-K fast path (ncols_dst = 2..8):
        // half_warp=true assigns 16 lanes/row (2 rows/warp = 2*nwarps rows/block) when blocks_per_row_x * k_threads <= 16;
        // half_warp=false assigns 32 lanes/row (1 row/warp = nwarps rows/block) when blocks_per_row_x * k_threads <= 32.
        // Eliminates 50%-87.5% idle threads and 41%-56% __syncthreads() barrier stalls (e.g. Qwen4 hc_up Q4_K [256, 8192]
        // and ffn_down_shexp Q5_K [512, 2048] during MTP/DFlash speculative verification).
        constexpr int group_size = half_warp ? 16 : 32;
        const int sub_warp = half_warp ? (threadIdx.x / 16) : 0;
        const int sub_lane = half_warp ? (threadIdx.x % 16) : threadIdx.x;
        const int row      = row0 + (half_warp ? (2 * threadIdx.y + sub_warp) : threadIdx.y);

        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        const int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;
        const int kbx = sub_lane / k_threads;
        const int kqs = vdr * (sub_lane % k_threads);

        float acc[ncols_dst] = {0.0f};
        if (kbx < blocks_per_row_x) {
            const int kby = kbx * (qk/QK8_1);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                acc[j] = vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_row + kbx, kqs);
            }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] = warp_reduce_sum<group_size, true>(acc[j]);
        }

        if (sub_lane == 0) {
            const int64_t i_row = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                mmvq_store_dst(dst, type_dst, i_row + j*stride_col_dst, acc[j]);
            }
        }
        GGML_UNUSED_VARS(tid, blocks_per_iter, use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale);
        return;
    } else if constexpr (!has_fusion && small_k && ncols_dst > 1 && smem_lut &&
                         ((!half_warp && rows_per_cuda_block == nwarps) || (half_warp && ncols_dst == 2 && rows_per_cuda_block == 2 * nwarps)) &&
                         vdr * warp_size >= qi && mmvq_iq_smem_lut_words<type>() > 0) {
        // Multi-column IQ path: zero reduction barrier (warp-level reduction only) and single-decode weight reuse
        // across ncols_dst columns. Compact LUTs (<= 4 KB: IQ3_XXS/IQ2_XXS/IQ3_S/IQ2_XS) stage in SMEM; 8 KB LUTs
        // (IQ1_S/IQ1_M/IQ2_S) read L1TEX-cached global LUTs (0 B SMEM, no bank conflicts). When half_warp=true
        // (ncols_dst=2), each warp owns 2 rows and reuses preloaded Q8_1 activations u[2][8] across both rows,
        // halving y LDG pressure and eliminating small_k=0 CTA barrier stalls (e.g. K=5120: 20/4 = 5 exact warp iters).
        constexpr int  smem_lut_words = mmvq_iq_smem_lut_words<type>();
        constexpr bool stage_smem     = smem_lut_words <= 1024;
        [[maybe_unused]] __shared__ alignas(16) uint32_t s_lut[stage_smem ? smem_lut_words : 1];
        if constexpr (stage_smem) {
            mmvq_load_iq_smem_lut<type>(s_lut, tid, nwarps * warp_size);
        }
        const uint32_t * lut_ptr = stage_smem ? s_lut : mmvq_iq_global_lut<type>();

        const uint32_t row_limit = ids ? stride_channel_dst : stride_col_dst;
        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        constexpr int blocks_per_iter_warp = vdr * warp_size / qi;
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

        if constexpr (half_warp) {
            const int row = row0 + 2 * threadIdx.y;
            if (uint32_t(row) >= row_limit) {
                return;
            }
            const bool row1_valid = uint32_t(row + 1) < row_limit;
            const int kbx_row0 = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;
            float acc0[ncols_dst] = {0.0f};
            float acc1[ncols_dst] = {0.0f};
            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter_warp) {
                const int kby = kbx * (qk/QK8_1);
                int    u[ncols_dst][8];
                float2 ds[ncols_dst];
                int    sumy_iq1m[ncols_dst][4];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    mmvq_load_q8_1_for_iq<type>(&y[j*stride_col_y], kby, kqs, u[j], ds[j], sumy_iq1m[j]);
                }
                mmvq_vec_dot_iq_u_mcol<type, ncols_dst>(vx, u, ds, sumy_iq1m, kbx_row0 + kbx, kqs, lut_ptr, acc0);
                if (row1_valid) {
                    mmvq_vec_dot_iq_u_mcol<type, ncols_dst>(vx, u, ds, sumy_iq1m, kbx_row0 + stride_row_x + kbx, kqs, lut_ptr, acc1);
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                acc0[j] = warp_reduce_sum<warp_size, true>(acc0[j]);
                acc1[j] = warp_reduce_sum<warp_size, true>(acc1[j]);
            }
            if (threadIdx.x == 0) {
                const int64_t i_row = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    mmvq_store_dst(dst, type_dst, i_row + j*stride_col_dst, acc0[j]);
                    if (row1_valid) {
                        mmvq_store_dst(dst, type_dst, i_row + j*stride_col_dst + 1, acc1[j]);
                    }
                }
            }
        } else {
            const int row = row0 + threadIdx.y;
            if (rows_per_cuda_block > 1 && uint32_t(row) >= row_limit) {
                return;
            }
            const int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + row*stride_row_x;
            float acc[ncols_dst] = {0.0f};
            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter_warp) {
                const int kby = kbx * (qk/QK8_1);
                mmvq_vec_dot_iq_smem_mcol<type, ncols_dst>(vx, y, stride_col_y, kbx_row + kbx, kby, kqs, lut_ptr, acc);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                acc[j] = warp_reduce_sum<warp_size, true>(acc[j]);
            }
            if (threadIdx.x == 0) {
                const int64_t i_row = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    mmvq_store_dst(dst, type_dst, i_row + j*stride_col_dst, acc[j]);
                }
            }
        }
        GGML_UNUSED_VARS(tid, blocks_per_iter, use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale);
        return;
    } else if constexpr (!half_warp && small_k && ncols_dst == 1 && rows_per_cuda_block == nwarps && vdr * warp_size >= qi &&
                         (smem_lut ? (mmvq_iq_smem_lut_words<type>() > 0) :
                                     (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K ||
                                      type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                                      type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0))) {
        constexpr int smem_lut_words = smem_lut ? mmvq_iq_smem_lut_words<type>() : 0;
        [[maybe_unused]] __shared__ alignas(16) uint32_t s_lut[smem_lut_words > 0 ? smem_lut_words : 1];
        if constexpr (smem_lut_words > 0) {
            mmvq_load_iq_smem_lut<type>(s_lut, tid, nwarps * warp_size);
        }

        const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
        constexpr int blocks_per_iter_warp = vdr * warp_size / qi;
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

        if constexpr (sk_unroll == 4) {
            const uint32_t row_base = row0 + threadIdx.y * 4;
            if (row_base >= nrows_dst) {
                return;
            }
            const int kbx_base = sample_x*stride_sample_x + channel_x*stride_channel_x;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            const bool v1 = row_base + 1 < nrows_dst;
            const bool v2 = row_base + 2 < nrows_dst;
            const bool v3 = row_base + 3 < nrows_dst;
            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter_warp) {
                const int kby = kbx * (qk/QK8_1);
                int   u[2 * QR4_K];
                int   sumu[QR4_K];
                float d8[QR4_K];
                mmvq_load_q8_1_for_q45_K<type>(&y[kby], kqs, u, sumu, d8);
                acc0 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 0) * (int) stride_row_x + kbx, kqs);
                if (v1) {
                    acc1 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 1) * (int) stride_row_x + kbx, kqs);
                }
                if (v2) {
                    acc2 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 2) * (int) stride_row_x + kbx, kqs);
                }
                if (v3) {
                    acc3 += mmvq_vec_dot_q45_K_u<type>(vx, u, sumu, d8, kbx_base + (int) (row_base + 3) * (int) stride_row_x + kbx, kqs);
                }
            }
            acc0 = warp_reduce_sum<warp_size, true>(acc0);
            acc1 = warp_reduce_sum<warp_size, true>(acc1);
            acc2 = warp_reduce_sum<warp_size, true>(acc2);
            acc3 = warp_reduce_sum<warp_size, true>(acc3);
            if (threadIdx.x == 0) {
                const int64_t i_p = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row_base;
                float * dst_p = (float *) dst + i_p;
                if (type_dst == GGML_TYPE_F32 && v3 && ((((uintptr_t) dst_p) & 15) == 0)) {
                    *(float4 *) dst_p = make_float4(acc0, acc1, acc2, acc3);
                } else {
                    mmvq_store_dst(dst, type_dst, i_p, acc0);
                    if (v1) { mmvq_store_dst(dst, type_dst, i_p + 1, acc1); }
                    if (v2) { mmvq_store_dst(dst, type_dst, i_p + 2, acc2); }
                    if (v3) { mmvq_store_dst(dst, type_dst, i_p + 3, acc3); }
                }
            }
            GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst, use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale);
            return;
        }

        auto run_row = [&](const uint32_t row, const int kbx_row) {
            float acc = 0.0f;
            float acc_gate = 0.0f;

            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter_warp) {
                const int kby = kbx * (qk/QK8_1);
                if constexpr (smem_lut_words > 0) {
                    int u[8];
                    float2 ds;
                    int sumy_iq1m[4];
                    mmvq_load_q8_1_for_iq<type>(y, kby, kqs, u, ds, sumy_iq1m);
                    acc += mmvq_vec_dot_iq_smem_u<type>(vx, u, ds, sumy_iq1m, kbx_row + kbx, kqs, s_lut);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            acc_gate += mmvq_vec_dot_iq_smem_u<type>(vgate, u, ds, sumy_iq1m, kbx_row + kbx, kqs, s_lut);
                        }
                    }
                } else {
                    acc += vec_dot_q_cuda(vx, &y[kby], kbx_row + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            acc_gate += vec_dot_q_cuda(vgate, &y[kby], kbx_row + kbx, kqs);
                        }
                    }
                }
            }

            acc = warp_reduce_sum<warp_size, true>(acc);
            if constexpr (has_fusion) {
                if (use_gate) {
                    acc_gate = warp_reduce_sum<warp_size, true>(acc_gate);
                }
            }

            if (threadIdx.x == 0) {
                float result = acc;
                if constexpr (has_fusion) {
                    const uint32_t channel_bias = ids ? channel_x : channel_dst;
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (use_scale) {
                            result *= x_scale[ids ? channel_x : 0];
                        }
                    }
                    if (use_bias) {
                        result += mmvq_load_bias(fusion.x_bias, fusion.x_bias_type, sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row);
                    }
                    if (use_gate) {
                        float gate_value = acc_gate;
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            if (use_gate_scale) {
                                gate_value *= gate_scale[ids ? channel_x : 0];
                            }
                        }
                        if (use_gate_bias) {
                            gate_value += gate_bias[sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row];
                        }
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                mmvq_store_dst(dst, type_dst, sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row, result);
            }
        };

        if constexpr (smem_lut_words > 0 && (has_fusion || smem_lut_words >= 2048)) {
            uint32_t row = row0 + threadIdx.y;
            int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + (int) row * (int) stride_row_x;
            for (; row < nrows_dst; ) {
                run_row(row, kbx_row);
                const uint32_t step = gridDim.x * nwarps;
                row += step;
                kbx_row += (int) step * (int) stride_row_x;
            }
        } else {
            const uint32_t row = row0 + threadIdx.y;
            if (row < nrows_dst) {
                const int kbx_row = sample_x*stride_sample_x + channel_x*stride_channel_x + (int) row * (int) stride_row_x;
                run_row(row, kbx_row);
            }
        }
        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale);
        }
        if constexpr (type != GGML_TYPE_NVFP4) {
            GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
        }
        GGML_UNUSED_VARS(tid, blocks_per_iter, stride_col_dst);
        return;
    } else {

    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// Half-warp-per-row fires when blocks_per_row_x * (qi/vdr) <= 16 (2 rows in parallel per warp),
// and smem_lut stages IQ1/IQ2/IQ3 grids once per CTA for K >= 2048 with hoisted Q8_1 loads.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst, bool smem_lut = false, bool half_warp = false, int min_blocks_per_sm = 1>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), min_blocks_per_sm)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int smem_lut_words = smem_lut ? mmvq_iq_smem_lut_words<type>() : 0;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    [[maybe_unused]] __shared__ alignas(16) uint32_t s_lut[smem_lut_words > 0 ? smem_lut_words : 1];
    if constexpr (smem_lut_words > 0) {
        const int tid = threadIdx.y * warp_size + threadIdx.x;
        mmvq_load_iq_smem_lut<type>(s_lut, tid, blockDim.y * warp_size);
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;

    // Short-K half-warp-per-row fast path (16 lanes/row -> 2 rows computed in parallel per warp)
    constexpr int k_threads = qi / vdr;
    if constexpr (half_warp && (c_rows_per_block % 2 == 0) && warp_size == 32 && k_threads <= 16) {
        constexpr int pairs = c_rows_per_block / 2;
        const int sub_warp = threadIdx.x >> 4;
        const int sub_lane = threadIdx.x & 15;
        const int kbx = sub_lane / k_threads;
        const int kqs = vdr * (sub_lane % k_threads);

        float acc[pairs] = {0.0f};
        float acc_gate[pairs] = {0.0f};
        if (kbx < blocks_per_row_x) {
            const int kby = kbx * (qk/QK8_1);
            if constexpr (mmvq_iq_smem_lut_words<type>() > 0) {
                const uint32_t * lut_ptr = smem_lut_words > 0 ? s_lut : mmvq_iq_global_lut<type>();
                int u[8];
                float2 ds;
                int sumy_iq1m[4];
                mmvq_load_q8_1_for_iq<type>(y, kby, kqs, u, ds, sumy_iq1m);
#pragma unroll
                for (int p = 0; p < pairs; ++p) {
                    const int row = row0 + p * 2 + sub_warp;
                    if (uint32_t(row) < nrows_x) {
                        const int kbx_row = channel_x*stride_channel_x + row*stride_row_x;
                        acc[p] = mmvq_vec_dot_iq_smem_u<type>(vx, u, ds, sumy_iq1m, kbx_row + kbx, kqs, lut_ptr);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                acc_gate[p] = mmvq_vec_dot_iq_smem_u<type>(vgate, u, ds, sumy_iq1m, kbx_row + kbx, kqs, lut_ptr);
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int p = 0; p < pairs; ++p) {
                    const int row = row0 + p * 2 + sub_warp;
                    if (uint32_t(row) < nrows_x) {
                        const int kbx_row = channel_x*stride_channel_x + row*stride_row_x;
                        acc[p] = vec_dot_q_cuda(vx, &y[kby], kbx_row + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                acc_gate[p] = vec_dot_q_cuda(vgate, &y[kby], kbx_row + kbx, kqs);
                            }
                        }
                    }
                }
            }
        }

        ggml_cuda_pdl_lc();

#pragma unroll
        for (int p = 0; p < pairs; ++p) {
            acc[p] = warp_reduce_sum<16, true>(acc[p]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    acc_gate[p] = warp_reduce_sum<16, true>(acc_gate[p]);
                }
            }
        }

        if (sub_lane == 0) {
#pragma unroll
            for (int p = 0; p < pairs; ++p) {
                const int row = row0 + p * 2 + sub_warp;
                if (uint32_t(row) < nrows_x) {
                    float result = acc[p];
                    if constexpr (has_fusion) {
                        const uint32_t bias_idx = channel_x*stride_channel_dst + row;
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            if (x_scale) {
                                result *= x_scale[channel_x];
                            }
                        }
                        if (x_bias) {
                            result += x_bias[bias_idx];
                        }
                        if (use_gate) {
                            float gate_value = acc_gate[p];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                if (gate_scale) {
                                    gate_value *= gate_scale[channel_x];
                                }
                            }
                            if (gate_bias) {
                                gate_value += gate_bias[bias_idx];
                            }
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
        if constexpr (!has_fusion) {
            GGML_UNUSED_VARS(use_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
        } else if constexpr (type != GGML_TYPE_NVFP4) {
            GGML_UNUSED_VARS(x_scale, gate_scale);
        }
        GGML_UNUSED_VARS(blocks_per_iter);
        return;
    } else {

    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

        if constexpr (mmvq_iq_smem_lut_words<type>() > 0) {
            const uint32_t * lut_ptr = smem_lut_words > 0 ? s_lut : mmvq_iq_global_lut<type>();
            int u[8];
            float2 ds;
            int sumy_iq1m[4];
            mmvq_load_q8_1_for_iq<type>(y, kby, kqs, u, ds, sumy_iq1m);
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += mmvq_vec_dot_iq_smem_u<type>(vx, u, ds, sumy_iq1m, kbx_offset + i*stride_row_x + kbx, kqs, lut_ptr);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += mmvq_vec_dot_iq_smem_u<type>(vgate, u, ds, sumy_iq1m, kbx_offset + i*stride_row_x + kbx, kqs, lut_ptr);
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results (compile-time index selection avoids register-array local spills for c_rows_per_block > 2)
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = 0.0f;
        float gate_value = 0.0f;
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (threadIdx.x == i) {
                result = tmp[i];
                if constexpr (has_fusion) {
                    gate_value = tmp_gate[i];
                }
            }
        }
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false, const bool half_warp = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps, half_warp);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool smem_lut = false, bool half_warp = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, smem_lut, half_warp>, launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, smem_lut, half_warp>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type, int RPB, bool LUT, bool HW, int MIN_BLK, ggml_type type_dst>
static void mul_mat_vec_q_moe_dispatch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const dim3 & block_dims, const int nchannels_dst, const bool has_fusion, cudaStream_t stream) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    const dim3 g((nrows_x + RPB - 1) / RPB, nchannels_dst + (fusion.shared_up != nullptr));
    const ggml_cuda_kernel_launch_params lp(g, block_dims, 0, stream);
    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, RPB, true, type_dst, LUT, HW, MIN_BLK>, lp,
            vx, vy, ids, fusion, (dst_t *) dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, RPB, false, type_dst, LUT, HW, MIN_BLK>, lp,
            vx, vy, ids, fusion, (dst_t *) dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, const int cc, cudaStream_t stream) {

    const dim3 block_dims(warp_size, ncols_dst);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    // a BF16 result uses only the baseline kernel
    if (type_dst == GGML_TYPE_BF16) {
        mul_mat_vec_q_moe_dispatch<type, 2, false, false, 1, GGML_TYPE_BF16>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, block_dims, nchannels_dst, has_fusion, stream);
        return;
    }
    GGML_ASSERT(type_dst == GGML_TYPE_F32);

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int k_threads = qi / vdr;
    constexpr bool can_half_warp = k_threads <= 16;
    const int blocks_per_row_x = ncols_x / qk;

    constexpr int smem_lut_words = mmvq_iq_smem_lut_words<type>();
    constexpr bool has_iq_lut = smem_lut_words > 0 && smem_lut_words <= 2048;

    if constexpr (can_half_warp) {
        if (warp_size == 32 && blocks_per_row_x * k_threads <= 16) {
            if constexpr (has_iq_lut) {
                if (cc == GGML_CUDA_CC_ADA_LOVELACE && (nrows_x % 8 == 0) && nrows_x >= 512) {
                    mul_mat_vec_q_moe_dispatch<type, 8, false, true, 1, GGML_TYPE_F32>(
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                        stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        ncols_dst, ids_stride, block_dims, nchannels_dst, has_fusion, stream);
                    return;
                }
            }
            mul_mat_vec_q_moe_dispatch<type, 2, false, true, 1, GGML_TYPE_F32>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, block_dims, nchannels_dst, has_fusion, stream);
            return;
        }
    }

    const bool use_smem_lut = has_iq_lut && cc == GGML_CUDA_CC_ADA_LOVELACE && blocks_per_row_x >= 8;

    if constexpr (has_iq_lut) {
        if (use_smem_lut) {
            if ((nrows_x % 4 == 0) && nrows_x >= 256) {
                mul_mat_vec_q_moe_dispatch<type, 4, true, false, 4, GGML_TYPE_F32>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst,
                    ncols_dst, ids_stride, block_dims, nchannels_dst, has_fusion, stream);
                return;
            }
            mul_mat_vec_q_moe_dispatch<type, 2, true, false, 1, GGML_TYPE_F32>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, block_dims, nchannels_dst, has_fusion, stream);
            return;
        }
    }

    mul_mat_vec_q_moe_dispatch<type, 2, false, false, 1, GGML_TYPE_F32>(
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        ncols_dst, ids_stride, block_dims, nchannels_dst, has_fusion, stream);
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;
        if (!use && cc == GGML_CUDA_CC_ADA_LOVELACE && c_ncols_dst == 1 && nwarps > 1 && !has_ids &&
            vdr * warp_size >= qi && (int64_t) nrows_x * nchannels_dst >= 1024) {
            // Compact 256-weight superblocks (Q2_K, Q3_K and all IQ1/IQ2/IQ3 with shared-memory staged LUT grids)
            // where 1-warp-per-row eliminates barrier stalls and L1TEX LUT contention on Ada Lovelace (sm_89).
            constexpr bool is_low_bit_ada =
                type == GGML_TYPE_Q2_K    || type == GGML_TYPE_Q3_K    ||
                type == GGML_TYPE_IQ1_S   || type == GGML_TYPE_IQ1_M   ||
                type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS  ||
                type == GGML_TYPE_IQ2_S   || type == GGML_TYPE_IQ3_XXS ||
                type == GGML_TYPE_IQ3_S;
            if constexpr (is_low_bit_ada) {
                use = true;
            }
        }

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    !(cc == GGML_CUDA_CC_ADA_LOVELACE && !has_ids && blocks_per_row_x >= 16) &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        // Ada Lovelace (46 SMs): narrow-N long-K Q8_0 (e.g. Qwen4 HC down_inject [8192, 260])
        // has only ~5.6 CTAs/SM at nwarps=4 (41% active warps, 22% LG throttle); doubling to 8 warps lifts occupancy.
        if (cc == GGML_CUDA_CC_ADA_LOVELACE && type == GGML_TYPE_Q8_0 && !has_ids &&
            nrows_x <= 512 && blocks_per_row_x >= 64) {
            return true;
        }
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, cc, stream);
        return;
    }

    const auto launch_mcol = [&](auto ncols_tag) {
        constexpr int c_ncols_dst = decltype(ncols_tag)::value;
        constexpr int k_threads   = qi / vdr;
        constexpr bool can_short_k_mc = k_threads <= 16 && (
            type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
            type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_0 ||
            type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS ||
            mmvq_iq_smem_lut_words<type>() > 0);
        if constexpr (can_short_k_mc) {
            const int nwarps_mc = calc_nwarps(type, c_ncols_dst, table_id);
            if (cc == GGML_CUDA_CC_ADA_LOVELACE && warp_size == 32 && nwarps_mc > 1 &&
                (int64_t) nrows_x * nchannels_dst >= 256) {
                if (blocks_per_row_x * k_threads <= 16 && nrows_x % (2 * nwarps_mc) == 0) {
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true, false, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true, false, false, true>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    return;
                }
                if (blocks_per_row_x * k_threads <= 32 && nrows_x % nwarps_mc == 0) {
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true, false, false);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true, false, false, false>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                    return;
                }
                if constexpr (mmvq_iq_smem_lut_words<type>() > 0 && c_ncols_dst <= 3) {
                    if constexpr (c_ncols_dst == 2 && type != GGML_TYPE_IQ3_S) {
                        if (blocks_per_row_x >= 8 && nrows_x % (2 * nwarps_mc) == 0 && (int64_t) nrows_x * nchannels_dst >= 1024) {
                            const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true, false, true);
                            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true, false, true, true>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                                 dims.first, dims.second, 0, ids_stride, stream);
                            return;
                        }
                    }
                    if constexpr (mmvq_iq_smem_lut_words<type>() <= 1024) {
                        if (blocks_per_row_x >= 8 && nrows_x % nwarps_mc == 0 && (int64_t) nrows_x * nchannels_dst >= 512) {
                            const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true, false, false);
                            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true, false, true, false>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                                 dims.first, dims.second, 0, ids_stride, stream);
                            return;
                        }
                    }
                }
            }
        }
        std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
        mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
             channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
             sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
             dims.first, dims.second, 0, ids_stride, stream);
    };

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag, auto smem_lut_tag, auto half_warp_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;
                constexpr bool c_has_iq_lut  = mmvq_iq_smem_lut_words<type>() > 0;
                constexpr bool c_smem_lut    = decltype(smem_lut_tag)::value && c_small_k && c_has_iq_lut;
                constexpr bool c_half_warp   = decltype(half_warp_tag)::value && c_small_k && !c_smem_lut && (qi / vdr <= 16);

                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                      nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters, c_half_warp);
                if constexpr (c_half_warp && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
                    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
                    const int nwarps_hw = calc_nwarps(type, c_ncols_dst, table_id, c_small_k, c_halve_iters);
                    const int rpb_hw    = calc_rows_per_block(type, c_ncols_dst, table_id, c_small_k, nwarps_hw, c_half_warp);
                    if (!has_fusion && warp_size == 32 && rpb_hw == 2 * nwarps_hw) {
                        const int cta_rows = 2 * rpb_hw;
                        dims.first.x = (nrows_x + cta_rows - 1) / cta_rows;
                    }
                }
                if constexpr (!c_half_warp && c_small_k && type == GGML_TYPE_Q4_K) {
                    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
                    const int nwarps_sk = calc_nwarps(type, c_ncols_dst, table_id, c_small_k, c_halve_iters);
                    const int rpb_sk    = calc_rows_per_block(type, c_ncols_dst, table_id, c_small_k, nwarps_sk, c_half_warp);
                    if (!has_fusion && warp_size == 32 && rpb_sk == nwarps_sk) {
                        const int cta_rows = 4 * rpb_sk;
                        dims.first.x = (nrows_x + cta_rows - 1) / cta_rows;
                    }
                }
                if constexpr (c_smem_lut) {
                    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
                    if (cc == GGML_CUDA_CC_ADA_LOVELACE && (has_fusion || mmvq_iq_smem_lut_words<type>() >= 2048)) {
                        const int nsm = ggml_cuda_info().devices[device].nsm;
                        const int64_t nch = (int64_t) dims.first.y * dims.first.z;
                        const int target_ctas = 8 * nsm;
                        const int target_x = std::max(1, (int) ((target_ctas + nch - 1) / nch));
                        if ((int) dims.first.x > target_x) {
                            int iters = ((int) dims.first.x + target_x - 1) / target_x;
                            if ((int) dims.first.x >= 4096) {
                                iters = std::min(iters, 4);
                            }
                            dims.first.x = ((int) dims.first.x + iters - 1) / iters;
                        }
                    }
                }
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters, c_smem_lut, c_half_warp>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                const int nwarps_sk = calc_nwarps(type, c_ncols_dst, table_id, true, false);
                constexpr int k_threads = qi / vdr;
                const bool use_half_warp = cc == GGML_CUDA_CC_ADA_LOVELACE && warp_size == 32 && nwarps_sk > 1 &&
                    k_threads <= 16 && blocks_per_row_x * k_threads <= 16 &&
                    nrows_x % (2 * nwarps_sk) == 0 && (int64_t) nrows_x * nchannels_dst >= 512;
                const bool use_smem_lut = cc == GGML_CUDA_CC_ADA_LOVELACE &&
                    ((!has_ids && blocks_per_row_x >= 16) || (has_ids && blocks_per_row_x >= 8));
                if (use_half_warp) {
                    launch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
                } else if (use_smem_lut) {
                    launch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
                } else {
                    launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
                }
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            } else {
                launch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            }
        } break;
        case 2: launch_mcol(std::integral_constant<int, 2>{}); break;
        case 3: launch_mcol(std::integral_constant<int, 3>{}); break;
        case 4: launch_mcol(std::integral_constant<int, 4>{}); break;
        case 5: launch_mcol(std::integral_constant<int, 5>{}); break;
        case 6: launch_mcol(std::integral_constant<int, 6>{}); break;
        case 7: launch_mcol(std::integral_constant<int, 7>{}); break;
        case 8: launch_mcol(std::integral_constant<int, 8>{}); break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1_pool(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        size_t nbytes_key = 0;
        const ggml_cuda_q8_1_cache::key_t cache_key = ggml_cuda_q8_1_cache::make_mmvq_key(src1, nbytes_key);
        GGML_ASSERT(nbytes_key == nbytes_src1_q8_1);

        bool cache_hit = false;
        void * src1_q8_1_ptr = ctx.q8_1_cache.lookup_or_acquire(
            ggml_cuda_q8_1_cache::SLOT_MMVQ, ctx.device, src1, cache_key, nbytes_src1_q8_1, cache_hit);
        if (src1_q8_1_ptr == nullptr) {
            src1_q8_1_pool.alloc(nbytes_src1_q8_1);
            src1_q8_1_ptr = src1_q8_1_pool.get();
        }
        if (!cache_hit) {
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
        src1_q8_1_d = src1_q8_1_ptr;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
