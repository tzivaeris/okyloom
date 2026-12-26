#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

// the hyper-connection mix of qwen4exp for a few tokens in two kernels instead of nine nodes (fusion.cu matches them):
// xn = rms_norm(x)*gamma, inject = scale_inject*(w_inject*xn), lo = silu(scale_lo*(w_down*xn)), dst = hc_pre(xn, sigmoid(w_up*lo))
struct ggml_cuda_hc_mix {
    const ggml_tensor * x;         // F32  [n_embd, hc, n_tokens]
    const ggml_tensor * gamma;     // F32  [n_embd, hc]
    const ggml_tensor * w_inject;  // BF16 [n_embd*hc, hc], or null: then w_down has its rows as well, after its own, and inject the values of both
    const ggml_tensor * w_down;    // BF16 [n_embd*hc, n_lo]
    const ggml_tensor * w_up;      // BF16 [n_lo, n_embd*hc]
    ggml_tensor *       xn;        // its memory holds the norm of each stream
    ggml_tensor *       inject;
    ggml_tensor *       lo;
    ggml_tensor *       dst;
    float               eps;
    float               scale_inject;
    float               scale_lo;
};
bool ggml_cuda_op_hc_mix_supported(const ggml_cuda_hc_mix & m);
void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix & m);

// the same for many tokens, see mmw-hc.cu
bool ggml_cuda_op_hc_mix_many_supported(const ggml_cuda_hc_mix & m, int cc);
void ggml_cuda_op_hc_mix_many(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix & m);

// dst = base + y*sigmoid(w*x), one weight row, the gated shared expert of qwen3next and qwen4exp for a few tokens
void ggml_cuda_op_gated_add(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * y, const ggml_tensor * base, ggml_tensor * dst);
bool ggml_cuda_op_gated_add_supported(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y, const ggml_tensor * base, const ggml_tensor * dst);
