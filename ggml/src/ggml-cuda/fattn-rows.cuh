#pragma once

#include "common-context.cuh"

// Attention over the K/V rows that each query selects, for many queries at a time (a prompt) on RDNA3, see fattn-rows.cu
bool ggml_cuda_flash_attn_ext_shall_use_rows(int cc, const ggml_tensor * dst);

// K4 and V4: room for all of K and V as F16
void ggml_cuda_flash_attn_ext_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * K4, void * V4);
