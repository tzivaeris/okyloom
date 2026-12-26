#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// The same without comb for many tokens and contiguous tensors, which the memory bounds: one token per block, 4 values at a time, x is read once
template <bool gated>
static __global__ void dsv4_hc_post_wide(
        const float * x, const float * residual, const float * post, float * dst, const int n_embd, const int hc, const int64_t sp1,
        const float gate_scale_in, const float gate_scale_out) {
    const int64_t it = blockIdx.x;
    const float4 * x4 = (const float4 *) (x + it*n_embd);
    const float4 * r4 = (const float4 *) (residual + it*n_embd*hc);
    float4 *       d4 = (float4 *) (dst + it*n_embd*hc);

    float p[8];
    for (int ih = 0; ih < hc; ++ih) {
        p[ih] = post[it*sp1 + ih];
        if constexpr (gated) {
            p[ih] = gate_scale_out/(1.0f + expf(-(gate_scale_in*p[ih])));
        }
    }
    for (int i = threadIdx.x; i < n_embd/4; i += blockDim.x) {
        const float4 a = x4[i];
        for (int ih = 0; ih < hc; ++ih) {
            const float4 r = r4[ih*(n_embd/4) + i];
            d4[ih*(n_embd/4) + i] = make_float4(r.x + a.x*p[ih], r.y + a.y*p[ih], r.z + a.z*p[ih], r.w + a.w*p[ih]);
        }
    }
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if constexpr (std::is_same_v<T, float>) {
        const auto aligned = [](const ggml_tensor * t) { return ggml_is_contiguous(t) && (uintptr_t) t->data % sizeof(float4) == 0; };
        if (!comb && n_tokens >= 64 && hc <= 8 && n_embd % 4 == 0 && post->nb[0] == sizeof(float) && aligned(x) && aligned(residual) && aligned(dst)) {
            ggml_cuda_kernel_launch(gated ? dsv4_hc_post_wide<true> : dsv4_hc_post_wide<false>,
                ggml_cuda_kernel_launch_params(dim3(n_tokens, 1, 1), dim3(128, 1, 1), 0, ctx.stream()),
                (const float *) x->data, (const float *) residual->data, (const float *) post->data, (float *) dst->data, (int) n_embd, (int) hc,
                (int64_t) (nbp1/sizeof(float)), gate_in, gate_out);
            return;
        }
    }

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

// 4 values per lane and load, so a warp reads 256 bytes of a BF16 row at a time
static constexpr int HC_VPT   = 4;
static constexpr int HC_STEP  = HC_VPT*WARP_SIZE;
static constexpr int HC_BLOCK = 256;
static constexpr int HC_UNROLL = 5;

static __device__ __forceinline__ float hc_bf16(const uint32_t bits) {
    return __uint_as_float(bits << 16);
}

static __device__ __forceinline__ float hc_dot4(const uint2 w, const float4 v) {
    return hc_bf16(w.x & 0xFFFF)*v.x + hc_bf16(w.x >> 16)*v.y + hc_bf16(w.y & 0xFFFF)*v.z + hc_bf16(w.y >> 16)*v.w;
}

// every warp computes ROWS rows of w_down, followed by the rows of w_inject
// the norm of a stream is one factor of its part of the dot products, so x is read only once
template <int ROWS, int hc>
static __global__ void hc_mix_down(
        const float * x_ptr, const float * gamma_ptr, const nv_bfloat16 * w_down, const nv_bfloat16 * w_inject,
        float * lo_ptr, float * inject_ptr, float * norm_ptr,
        const int n_embd, const int n_lo, const int64_t sx1, const int64_t sx2, const int64_t sg1,
        const int64_t sl1, const int64_t si1, const float eps, const float scale_lo, const float scale_inject) {
    ggml_cuda_pdl_lc();
    const int lane   = threadIdx.x % WARP_SIZE;
    const int row0   = (blockIdx.x*(HC_BLOCK/WARP_SIZE) + threadIdx.x/WARP_SIZE)*ROWS;
    const int n_rows = n_lo + hc;
    if (row0 >= n_rows) {
        return;
    }
    ggml_cuda_pdl_sync();

    const float * x = x_ptr + blockIdx.y*sx2;

    const uint2 * w[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        const int row = min(row0 + r, n_rows - 1);
        w[r] = (const uint2 *) (row < n_lo ? w_down + (int64_t) row*n_embd*hc : w_inject + (int64_t) (row - n_lo)*n_embd*hc);
    }

    float sum[ROWS] = {};
    for (int s = 0; s < hc; ++s) {
        const float4 * xs = (const float4 *) (x + s*sx1);
        const float4 * gs = (const float4 *) (gamma_ptr + s*sg1);

        float acc[ROWS] = {};
        float sq = 0.0f;
        for (int i = lane; i < n_embd/HC_VPT; i += HC_UNROLL*WARP_SIZE) {
            // all loads first: the time is the latency of the memory, not its bandwidth, if a warp waits for each of them
            uint2  wv[HC_UNROLL][ROWS];
            float4 v[HC_UNROLL];
            float4 g[HC_UNROLL];
            for (int u = 0; u < HC_UNROLL; ++u) {
                for (int r = 0; r < ROWS; ++r) {
                    wv[u][r] = w[r][i + u*WARP_SIZE];
                }
                v[u] = xs[i + u*WARP_SIZE];
                g[u] = gs[i + u*WARP_SIZE];
            }
            for (int u = 0; u < HC_UNROLL; ++u) {
                sq += v[u].x*v[u].x + v[u].y*v[u].y + v[u].z*v[u].z + v[u].w*v[u].w;
                const float4 vg = make_float4(v[u].x*g[u].x, v[u].y*g[u].y, v[u].z*g[u].z, v[u].w*g[u].w);
                for (int r = 0; r < ROWS; ++r) {
                    acc[r] += hc_dot4(wv[u][r], vg);
                }
            }
        }
        const float norm = rsqrtf(warp_reduce_sum(sq)/n_embd + eps);
        for (int r = 0; r < ROWS; ++r) {
            sum[r] += norm*warp_reduce_sum(acc[r]);
            w[r]   += n_embd/HC_VPT;
        }
        if (row0 == 0 && lane == 0) {
            norm_ptr[blockIdx.y*hc + s] = norm;
        }
    }

    if (lane < ROWS && row0 + lane < n_rows) {
        const int row = row0 + lane;
        if (row < n_lo) {
            const float v = scale_lo*sum[lane];
            lo_ptr[blockIdx.y*sl1 + row] = v/(1.0f + expf(-v));
        } else {
            inject_ptr[blockIdx.y*si1 + row - n_lo] = scale_inject*sum[lane];
        }
    }
}

// every warp computes n_embd/n_warps values of dst: per stream one row of w_up, the sigmoid of its product with lo gates xn
template <int hc, int n_loads>
static __global__ void hc_mix_up(
        const float * x_ptr, const float * gamma_ptr, const nv_bfloat16 * w_up, const float * lo_ptr, const float * norm_ptr, float * dst_ptr,
        const int n_embd, const int64_t sx1, const int64_t sx2, const int64_t sg1,
        const int64_t sl1, const int64_t sd1, const float scale) {
    constexpr int n_lo = n_loads*2*WARP_SIZE;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int lane    = threadIdx.x % WARP_SIZE;
    const int warp    = blockIdx.x*(HC_BLOCK/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int n_warps = gridDim.x*(HC_BLOCK/WARP_SIZE);

    const float * x    = x_ptr    + blockIdx.y*sx2;
    const float * norm = norm_ptr + blockIdx.y*hc;

    float2 lo[n_loads];
    for (int l = 0; l < n_loads; ++l) {
        lo[l] = ((const float2 *) (lo_ptr + blockIdx.y*sl1))[l*WARP_SIZE + lane];
    }

    for (int i0 = warp; i0 < n_embd; i0 += n_warps) {
        uint32_t w[hc][n_loads];
        float    xv[hc];
        for (int s = 0; s < hc; ++s) {
            const uint32_t * row = (const uint32_t *) (w_up + (int64_t) (s*n_embd + i0)*n_lo) + lane;
            for (int l = 0; l < n_loads; ++l) {
                w[s][l] = row[l*WARP_SIZE];
            }
            xv[s] = x[s*sx1 + i0]*gamma_ptr[s*sg1 + i0];
        }
        float sum = 0.0f;
        for (int s = 0; s < hc; ++s) {
            float acc = 0.0f;
            for (int l = 0; l < n_loads; ++l) {
                acc += hc_bf16(w[s][l] & 0xFFFF)*lo[l].x + hc_bf16(w[s][l] >> 16)*lo[l].y;
            }
            sum += xv[s]*norm[s]/(1.0f + expf(-warp_reduce_sum(acc)));
        }
        if (lane == 0) {
            dst_ptr[blockIdx.y*sd1 + i0] = scale*sum;
        }
    }
}

void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix & m) {
    const int n_embd   = m.x->ne[0];
    const int hc       = m.x->ne[1];
    const int n_tokens = m.x->ne[2];
    const int n_lo     = m.w_down->ne[1];

    constexpr int rows    = 2;
    constexpr int n_warps = HC_BLOCK/WARP_SIZE;

    const int64_t sx1 = m.x->nb[1]/sizeof(float);
    const int64_t sx2 = m.x->nb[2]/sizeof(float);
    const int64_t sg1 = m.gamma->nb[1]/sizeof(float);
    const int64_t sl1 = m.lo->nb[1]/sizeof(float);

    const dim3 block_dims(HC_BLOCK, 1, 1);
    const dim3 grid_down((n_lo + hc + rows*n_warps - 1)/(rows*n_warps), n_tokens, 1);
    const dim3 grid_up((n_embd + 8*n_warps - 1)/(8*n_warps), n_tokens, 1);

    ggml_cuda_kernel_launch(hc_mix_down<rows, DSV4_HC>, ggml_cuda_kernel_launch_params(grid_down, block_dims, 0, ctx.stream()),
            (const float *) m.x->data, (const float *) m.gamma->data, (const nv_bfloat16 *) m.w_down->data, (const nv_bfloat16 *) m.w_inject->data,
            (float *) m.lo->data, (float *) m.inject->data, (float *) m.xn->data,
            n_embd, n_lo, sx1, sx2, sg1, sl1, (int64_t) (m.inject->nb[1]/sizeof(float)), m.eps, m.scale_lo, m.scale_inject);
    ggml_cuda_kernel_launch(hc_mix_up<DSV4_HC, 5>, ggml_cuda_kernel_launch_params(grid_up, block_dims, 0, ctx.stream()),
            (const float *) m.x->data, (const float *) m.gamma->data, (const nv_bfloat16 *) m.w_up->data, (const float *) m.lo->data,
            (const float *) m.xn->data, (float *) m.dst->data,
            n_embd, sx1, sx2, sg1, sl1, (int64_t) (m.dst->nb[1]/sizeof(float)), ggml_get_op_params_f32(m.dst, 0));
}

static __global__ void gated_add(
        const nv_bfloat16 * w_ptr, const float * x_ptr, const float * y_ptr, const float * base_ptr, float * dst_ptr,
        const int n_x, const int n, const int64_t sx1, const int64_t sy1, const int64_t sb1, const int64_t sd1) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int      lane = threadIdx.x % WARP_SIZE;
    const uint2  * w    = (const uint2 *) w_ptr;
    const float4 * x    = (const float4 *) (x_ptr + blockIdx.y*sx1);

    float acc = 0.0f;
    for (int i = lane; i < n_x/HC_VPT; i += HC_UNROLL*WARP_SIZE) {
        uint2  wv[HC_UNROLL];
        float4 xv[HC_UNROLL];
        for (int u = 0; u < HC_UNROLL; ++u) {
            wv[u] = w[i + u*WARP_SIZE];
            xv[u] = x[i + u*WARP_SIZE];
        }
        for (int u = 0; u < HC_UNROLL; ++u) {
            acc += hc_dot4(wv[u], xv[u]);
        }
    }
    const float gate = 1.0f/(1.0f + expf(-warp_reduce_sum(acc)));

    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        dst_ptr[blockIdx.y*sd1 + i] = base_ptr[blockIdx.y*sb1 + i] + y_ptr[blockIdx.y*sy1 + i]*gate;
    }
}

void ggml_cuda_op_gated_add(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * y, const ggml_tensor * base, ggml_tensor * dst) {
    const int n = dst->ne[0];
    const dim3 grid_dims((n + HC_BLOCK - 1)/HC_BLOCK, dst->ne[1], 1);
    ggml_cuda_kernel_launch(gated_add, ggml_cuda_kernel_launch_params(grid_dims, dim3(HC_BLOCK, 1, 1), 0, ctx.stream()),
            (const nv_bfloat16 *) w->data, (const float *) x->data, (const float *) y->data, (const float *) base->data, (float *) dst->data,
            (int) x->ne[0], n, (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (y->nb[1]/sizeof(float)),
            (int64_t) (base->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
}

bool ggml_cuda_op_hc_mix_supported(const ggml_cuda_hc_mix & m) {
    const int64_t n_embd = m.x->ne[0];
    const int64_t hc     = m.x->ne[1];
    const int64_t n_lo   = m.w_down->ne[1];
    for (const ggml_tensor * t : { m.x, m.gamma, (const ggml_tensor *) m.xn, (const ggml_tensor *) m.inject, (const ggml_tensor *) m.lo, (const ggml_tensor *) m.dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    for (const ggml_tensor * t : { m.w_inject, m.w_down, m.w_up }) {
        if (t->type != GGML_TYPE_BF16 || !ggml_is_contiguous(t) || !ggml_is_matrix(t)) {
            return false;
        }
    }
    return hc == DSV4_HC && m.x->ne[3] == 1 && n_embd % (HC_UNROLL*HC_STEP) == 0 && n_lo == 5*2*WARP_SIZE &&
        m.gamma->ne[0] == n_embd && m.gamma->ne[1] == hc && ggml_nelements(m.gamma) == n_embd*hc &&
        m.w_down->ne[0] == n_embd*hc && m.w_inject->ne[0] == n_embd*hc && m.w_inject->ne[1] == hc &&
        m.w_up->ne[0] == n_lo && m.w_up->ne[1] == n_embd*hc;
}

bool ggml_cuda_op_gated_add_supported(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y, const ggml_tensor * base, const ggml_tensor * dst) {
    for (const ggml_tensor * t : { x, y, base, dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_is_matrix(t)) {
            return false;
        }
    }
    return w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w) && ggml_nelements(w) == x->ne[0] && x->ne[0] % (HC_UNROLL*HC_STEP) == 0 &&
        ggml_are_same_shape(y, dst) && ggml_are_same_shape(base, dst) && x->ne[1] == dst->ne[1];
}
