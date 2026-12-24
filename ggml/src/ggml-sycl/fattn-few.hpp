#ifndef GGML_SYCL_FATTN_FEW_HPP
#define GGML_SYCL_FATTN_FEW_HPP

#include "common.hpp"

// Flash attention of up to 8 tokens on the systolic array in one launch, its time depends on the live cells and not on the size of the mask (fattn-few-kernels.hpp)

bool ggml_sycl_flash_attn_ext_few_supported(int device, const ggml_tensor * dst);

void ggml_sycl_flash_attn_ext_few(ggml_backend_sycl_context & ctx, const ggml_tensor * dst);

#endif  // GGML_SYCL_FATTN_FEW_HPP
