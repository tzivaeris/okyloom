#include "common-arch.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "mmw.cuh"

#include <algorithm>
#include <cstdlib>

// The hyper-connection mix of qwen4exp for many tokens (reading a prompt), from its RMS_NORM to HC_PRE, on the matrix unit of RDNA3.
// Step by step it is bound by the memory: the normed streams and the gate are as large as the residual and are written and read again.
// Here the normed streams are written once, as F16, and the gate is applied where it is computed.

static constexpr int HCM_HC    = 4;
static constexpr int HCM_K     = 64;       // values of a row or column per step
static constexpr int HCM_JG    = 8;        // groups of 16 columns (tokens) per block at most
static constexpr int HCM_J     = HCM_JG*16;
static constexpr int HCM_WAVES = 12;       // per SIMD, see mmw.cu
static constexpr float HCM_W_SCALE = 64.0f; // of the down projections as F16

// the models: values of a stream, rows of the down projection of the gate, and the blocks and their warps (16 rows each) for the rows of both
template <int embd, int lo, int blocks, int warps> struct hcm_dims {
    static constexpr int EMBD   = embd;
    static constexpr int DIM    = embd*HCM_HC;
    static constexpr int LO     = lo;
    static constexpr int DOWN   = blocks;
    static constexpr int DOWN_W = warps;
    static constexpr int UP_W   = 8;       // warps of a block of the gate, 4 values of all streams each
    static_assert(blocks*warps*16 >= lo + HCM_HC && lo % HCM_K == 0 && DIM % HCM_K == 0 && embd % (UP_W*4) == 0 && embd % 256 == 0);
};
#define HCM_MODELS(X) X(2560, 320, 3, 7) X(2048, 256, 2, 9)

#if defined(GGML_USE_HIP) && defined(RDNA3)
typedef short    hcm_b8  __attribute__((ext_vector_type(8))); // 8 BF16 values
typedef short    hcm_b16 __attribute__((ext_vector_type(16)));
typedef _Float16 hcm_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 hcm_h16 __attribute__((ext_vector_type(16)));
typedef float    hcm_f8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ hcm_f8 hcm_wmma(const hcm_b8 a0, const hcm_b8 a1, const hcm_b8 b0, const hcm_b8 b1, const hcm_f8 c) {
    hcm_b16 a, b;
    a.lo = a0; a.hi = a1;
    b.lo = b0; b.hi = b1;
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

static __device__ __forceinline__ hcm_f8 hcm_wmma(const hcm_h8 a0, const hcm_h8 a1, const hcm_h8 b0, const hcm_h8 b1, const hcm_f8 c) {
    hcm_h16 a, b;
    a.lo = a0; a.hi = a1;
    b.lo = b0; b.hi = b1;
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// The products of a block. weights(k, i) loads values 8*i to 8*i + 7 of step k of the row of the lane (lanes 16 to 31 the same as 0 to 15),
// columns(k, q) the same of group q/128 of the columns, with i = q/16%8 and the column q%16
template <int JG, int n_warps, typename T8, typename W, typename C>
static __device__ __forceinline__ void hcm_products(hcm_f8 (&c)[JG], const int steps, const W & weights, const C & columns) {
    extern __shared__ __align__(16) char hcm_shared[]; // [JG][HCM_K/8][16]: the 16 lanes read 16 neighbouring values
    T8 * shared = (T8 *) hcm_shared;
    constexpr int n8 = HCM_K/8;
    constexpr int nq = JG*n8*16;
    constexpr int nt = n_warps*32;
    const int l16 = threadIdx.x % 16;

#pragma nounroll
    for (int k = 0; k < steps; ++k) {
        T8 a[n8];
#pragma unroll
        for (int i = 0; i < n8; ++i) {
            a[i] = weights(k, i);
        }
#pragma unroll
        for (int q0 = 0; q0 < nq; q0 += nt) {
            const int q = q0 + threadIdx.x;
            if (q < nq) {
                shared[q] = columns(k, q);
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < n8; i += 2) {
#pragma unroll
            for (int j = 0; j < JG; ++j) {
                c[j] = hcm_wmma(a[i], a[i + 1], shared[(j*n8 + i)*16 + l16], shared[(j*n8 + i + 1)*16 + l16], c[j]);
            }
        }
        // all lanes take part in a product: the compiler must not move the last ones into a branch that only some lanes take
#pragma unroll
        for (int j = 0; j < JG; ++j) {
            __asm__ volatile("" : "+v" (c[j]));
        }
        __syncthreads();
    }
}

// rows 0 to LO - 1: silu(scale_lo*w_down*xn) as BF16, the HCM_HC rows after them: scale_inject*w_inject*xn
template <typename D, int JG>
static __device__ __forceinline__ void hcm_down_tile(
        const half * w, const half * xn, nv_bfloat16 * lo, float * inject, const int s_inject, const int row0, const int col0, const int n_cols, const float scale_lo,
        const float scale_inject) {
    const int lane = threadIdx.x % 32;
    const int l16  = lane % 16;
    const int row  = row0 + (threadIdx.x/32)*16;
    const hcm_h8 * a = (const hcm_h8 *) w  + row*(D::DIM/8) + l16;
    const hcm_h8 * b = (const hcm_h8 *) xn + (int64_t) col0*(D::DIM/8);

    hcm_f8 c[JG] = {};
    hcm_products<JG, D::DOWN_W, hcm_h8>(c, D::DIM/HCM_K, [&](const int k, const int i) { return a[(k*(HCM_K/8) + i)*16]; },
        [&](const int k, const int q) { return b[min(q/128*16 + q%16, n_cols - 1 - col0)*(D::DIM/8) + k*(HCM_K/8) + q/16%8]; });

    // value e of a lane is row 2*e + lane/16 and column lane%16
#pragma unroll
    for (int j = 0; j < JG; ++j) {
        const int col = col0 + j*16 + l16;
        if (col < n_cols) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = row + 2*e + lane/16;
                if (r < D::LO) {
                    const float v = c[j][e]*scale_lo;
                    ((uint16_t *) lo)[(int64_t) col*D::LO + r] = (__float_as_uint(v/(1.0f + expf(-v))) + 0x8000u) >> 16;
                } else if (r < D::LO + HCM_HC) {
                    inject[(int64_t) col*s_inject + r - D::LO] = c[j][e]*scale_inject;
                }
            }
        }
    }
}

// The rows of a warp are 4 values of the 4 streams, so that every lane gets all the streams of its 2 values.
template <typename D, int JG>
static __device__ __forceinline__ void hcm_up_tile(
        const nv_bfloat16 * w, const nv_bfloat16 * lo, const half * xn, float * dst, const int e0, const int col0, const int n_cols, const float scale) {
    const int lane = threadIdx.x % 32;
    const int l16  = lane % 16;
    const int ew   = e0 + (threadIdx.x/32)*4;
    const hcm_b8 * a = (const hcm_b8 *) (w + (int64_t) (((l16/2) % HCM_HC)*D::EMBD + ew + (l16/8)*2 + l16%2)*D::LO);
    const hcm_b8 * b = (const hcm_b8 *) (lo + (int64_t) col0*D::LO);

    hcm_f8 c[JG] = {};
    hcm_products<JG, D::UP_W, hcm_b8>(c, D::LO/HCM_K, [&](const int k, const int i) { return a[k*(HCM_K/8) + i]; },
        [&](const int k, const int q) { return b[min(q/128*16 + q%16, n_cols - 1 - col0)*(D::LO/8) + k*(HCM_K/8) + q/16%8]; });

#pragma unroll
    for (int j = 0; j < JG; ++j) {
        const int col = col0 + j*16 + l16;
        if (col < n_cols) {
            float s[2] = {};
#pragma unroll
            for (int h = 0; h < HCM_HC; ++h) {
                const half * p = xn + (int64_t) col*D::DIM + h*D::EMBD + ew;
#pragma unroll
                for (int v = 0; v < 2; ++v) {
                    s[v] += (float) p[2*v + lane/16]/(1.0f + expf(-c[j][4*v + h]));
                }
            }
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                dst[(int64_t) col*D::EMBD + ew + 2*v + lane/16] = s[v]*scale;
            }
        }
    }
}
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

// one token per block, one stream per warp: the normed values times gamma as F16
template <typename D>
__launch_bounds__(HCM_HC*32, 8)
static __global__ void hcm_norm(const float * x, const float * gamma, half * xn, const float eps) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    constexpr int n = D::EMBD/(8*32);
    const int lane  = threadIdx.x % 32;
    const int h     = threadIdx.x / 32;
    const int token = blockIdx.x;
    const float4 * p = (const float4 *) (x + ((int64_t) token*HCM_HC + h)*D::EMBD) + 2*lane;

    float4 v[2*n];
    float  sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2*n; ++i) {
        v[i] = p[i/2*64 + i%2];
        sum += v[i].x*v[i].x + v[i].y*v[i].y + v[i].z*v[i].z + v[i].w*v[i].w;
    }
    const float f = rsqrtf(warp_reduce_sum<32>(sum)/D::EMBD + eps);

    const float4 * g = (const float4 *) (gamma + h*D::EMBD) + 2*lane;
    hcm_h8 * out = (hcm_h8 *) (xn + ((int64_t) token*HCM_HC + h)*D::EMBD) + lane;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const float4 g0 = g[i*64];
        const float4 g1 = g[i*64 + 1];
        hcm_h8 r;
        r[0] = (_Float16) (f*v[2*i].x*g0.x);
        r[1] = (_Float16) (f*v[2*i].y*g0.y);
        r[2] = (_Float16) (f*v[2*i].z*g0.z);
        r[3] = (_Float16) (f*v[2*i].w*g0.w);
        r[4] = (_Float16) (f*v[2*i + 1].x*g1.x);
        r[5] = (_Float16) (f*v[2*i + 1].y*g1.y);
        r[6] = (_Float16) (f*v[2*i + 1].z*g1.z);
        r[7] = (_Float16) (f*v[2*i + 1].w*g1.w);
        out[i*32] = r;
    }
#else
    GGML_UNUSED_VARS(x, gamma, xn, eps);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

// The rows of both down projections as F16, in groups of 16: parts of 8 values, [DIM/8][16 rows]
template <typename D>
static __global__ void hcm_weights(const nv_bfloat16 * w_down, const nv_bfloat16 * w_inject, half * out) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    const int part = blockIdx.x*(blockDim.x/16) + threadIdx.x/16;
    const int row  = blockIdx.y*16 + threadIdx.x%16;
    const uint4 v = row < D::LO ? ((const uint4 *) w_down)[row*(D::DIM/8) + part] :
        row < D::LO + HCM_HC ? ((const uint4 *) w_inject)[(row - D::LO)*(D::DIM/8) + part] : make_uint4(0, 0, 0, 0);
    const uint32_t u[4] = { v.x, v.y, v.z, v.w };
    hcm_h8 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[2*i]     = (_Float16) (__uint_as_float(u[i] << 16)*HCM_W_SCALE);
        r[2*i + 1] = (_Float16) (__uint_as_float(u[i] & 0xFFFF0000u)*HCM_W_SCALE);
    }
    ((hcm_h8 *) out)[(blockIdx.y*(D::DIM/8) + part)*16 + threadIdx.x%16] = r;
#else
    GGML_UNUSED_VARS(w_down, w_inject, out);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

static_assert(HCM_JG == 8);
#define HCM_TILE(n, tile, ...) case n: tile<D, n>(__VA_ARGS__); break;
#define HCM_TILES(tile, ...) \
    switch ((min(n_cols - col0, width) + 15)/16) { \
        HCM_TILE(1, tile, __VA_ARGS__) \
        HCM_TILE(2, tile, __VA_ARGS__) \
        HCM_TILE(3, tile, __VA_ARGS__) \
        HCM_TILE(4, tile, __VA_ARGS__) \
        HCM_TILE(5, tile, __VA_ARGS__) \
        HCM_TILE(6, tile, __VA_ARGS__) \
        HCM_TILE(7, tile, __VA_ARGS__) \
        HCM_TILE(8, tile, __VA_ARGS__) \
    }

template <typename D>
__launch_bounds__(D::DOWN_W*32, HCM_WAVES)
static __global__ void hcm_down(
        const half * w, const half * xn, nv_bfloat16 * lo, float * inject, const int s_inject, const int n_cols, const int width,
        const float scale_lo, const float scale_inject) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    const int col0 = blockIdx.y*width;
    HCM_TILES(hcm_down_tile, w, xn, lo, inject, s_inject, blockIdx.x*D::DOWN_W*16, col0, n_cols, scale_lo, scale_inject);
#else
    GGML_UNUSED_VARS(w, xn, lo, inject, s_inject, n_cols, width, scale_lo, scale_inject);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

template <typename D>
__launch_bounds__(D::UP_W*32, HCM_WAVES)
static __global__ void hcm_up(const nv_bfloat16 * w_up, const nv_bfloat16 * lo, const half * xn, float * dst, const int n_cols, const int width,
        const float scale) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    const int col0 = blockIdx.y*width;
    HCM_TILES(hcm_up_tile, w_up, lo, xn, dst, blockIdx.x*D::UP_W*4, col0, n_cols, scale);
#else
    GGML_UNUSED_VARS(w_up, lo, xn, dst, n_cols, width, scale);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

bool ggml_cuda_op_hc_mix_many_supported(const ggml_cuda_hc_mix & m, const int cc) {
    static const int64_t min_tokens = [] {
        const char * env = getenv("GGML_CUDA_MMW_HC");
        return env != nullptr ? (int64_t) atoll(env) : (int64_t) 9;
    }();
    const int64_t n_embd   = m.x->ne[0];
    const int64_t n_tokens = m.x->ne[2];
    if (min_tokens <= 0 || n_tokens < min_tokens || !ggml_cuda_mmw_available(cc) || m.x->ne[1] != HCM_HC || m.x->ne[3] != 1) {
        return false;
    }
    for (const ggml_tensor * t : { m.x, m.gamma, (const ggml_tensor *) m.xn, (const ggml_tensor *) m.inject, (const ggml_tensor *) m.lo, (const ggml_tensor *) m.dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    for (const ggml_tensor * t : { m.w_down, m.w_up, m.w_inject ? m.w_inject : m.w_up }) {
        if (t->type != GGML_TYPE_BF16 || !ggml_is_contiguous(t) || !ggml_is_matrix(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    const int64_t n_lo   = m.lo->ne[0];
    const int64_t n_dim  = n_embd*HCM_HC;
    const int64_t n_both = m.w_inject ? HCM_HC : n_lo + HCM_HC; // values of a token in inject
    bool known = false;
#define X(embd, low, blocks, warps) known = known || (n_embd == embd && n_lo == low);
    HCM_MODELS(X)
#undef X
    return known && ggml_nelements(m.gamma) == n_dim && m.gamma->ne[0] == n_embd && m.w_down->ne[0] == n_dim &&
        m.w_down->ne[1] == (m.w_inject ? n_lo : n_both) && (!m.w_inject || (m.w_inject->ne[0] == n_dim && m.w_inject->ne[1] == HCM_HC)) &&
        m.w_up->ne[0] == n_lo && m.w_up->ne[1] == n_dim && ggml_nelements(m.xn) == n_dim*n_tokens && m.lo->ne[1] == n_tokens &&
        m.inject->ne[0] == n_both && m.inject->ne[1] == n_tokens && m.dst->ne[0] == n_embd && ggml_nelements(m.dst) == n_embd*n_tokens;
}

template <typename D>
static void hcm_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix & m) {
    cudaStream_t  stream   = ctx.stream();
    const int64_t n_tokens = m.x->ne[2];

    // xn and lo are not used by anything else, their memory (for F32 values) holds F16 and BF16 values
    half *        xn = (half *) m.xn->data;
    nv_bfloat16 * lo = (nv_bfloat16 *) m.lo->data;
    ggml_cuda_pool_alloc<half> w(ctx.pool(), D::DOWN*D::DOWN_W*16*D::DIM);

    // without w_inject its rows follow those of w_down, and its products those of the gate, which are not written
    const nv_bfloat16 * w_down   = (const nv_bfloat16 *) m.w_down->data;
    const nv_bfloat16 * w_inject = m.w_inject ? (const nv_bfloat16 *) m.w_inject->data : w_down + D::LO*D::DIM;
    float *             inject   = (float *) m.inject->data + (m.w_inject ? 0 : D::LO);

    ggml_cuda_kernel_launch(hcm_norm<D>, ggml_cuda_kernel_launch_params(dim3(n_tokens, 1, 1), dim3(HCM_HC*32, 1, 1), 0, stream),
        (const float *) m.x->data, (const float *) m.gamma->data, xn, m.eps);
    ggml_cuda_kernel_launch(hcm_weights<D>, ggml_cuda_kernel_launch_params(dim3(D::DIM/8/16, D::DOWN*D::DOWN_W, 1), dim3(256, 1, 1), 0, stream),
        w_down, w_inject, w.get());

    // The rows of the down projections are few and long: with few tokens narrow blocks, so that all units have one.
    const size_t shared = HCM_J*HCM_K*sizeof(half);
    const int    width  = n_tokens <= 512 ? 16 : n_tokens <= 4096 ? 32 : HCM_J;
    ggml_cuda_kernel_launch(hcm_down<D>,
        ggml_cuda_kernel_launch_params(dim3(D::DOWN, (n_tokens + width - 1)/width, 1), dim3(D::DOWN_W*32, 1, 1), shared, stream),
        (const half *) w.get(), (const half *) xn, lo, inject, (int) m.inject->ne[0], (int) n_tokens, width, m.scale_lo/HCM_W_SCALE,
        m.scale_inject/HCM_W_SCALE);
    ggml_cuda_kernel_launch(hcm_up<D>,
        ggml_cuda_kernel_launch_params(dim3(D::EMBD/(D::UP_W*4), (n_tokens + HCM_J - 1)/HCM_J, 1), dim3(D::UP_W*32, 1, 1), shared, stream),
        (const nv_bfloat16 *) m.w_up->data, (const nv_bfloat16 *) lo, (const half *) xn, (float *) m.dst->data, (int) n_tokens, HCM_J,
        ggml_get_op_params_f32(m.dst, 0));
}

void ggml_cuda_op_hc_mix_many(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix & m) {
#define X(embd, low, blocks, warps) if (m.x->ne[0] == embd && m.lo->ne[0] == low) { hcm_launch<hcm_dims<embd, low, blocks, warps>>(ctx, m); return; }
    HCM_MODELS(X)
#undef X
    GGML_ABORT("fatal error");
}
