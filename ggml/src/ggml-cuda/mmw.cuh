#pragma once

#include "common-context.cuh"

// Matrix products on the matrix unit of RDNA3 for many columns, GGML_CUDA_MMW=0 turns them off
bool ggml_cuda_mmw_available(int cc);

// BF16 weights, or packed ones for very many columns, see mmw.cu
bool ggml_cuda_should_use_mmw(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_w(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// packed weights, with ids those of the experts, see mmw-q.cu
bool ggml_cuda_should_use_mmw_q(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_w_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// the product mm and the SwiGLU of it and of another product that is there already, mm itself is not written
void ggml_cuda_mul_mat_w_q_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * glu);

// the product mm with the experts and the sum over the experts of each token times weights, mm holds F16 values after it
void ggml_cuda_mul_mat_w_q_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * weights, ggml_tensor * dst);
