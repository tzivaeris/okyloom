#include "common-arch.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "fattn-common.cuh"
#include "fattn-rows.cuh"

#include <algorithm>
#include <cstdlib>

// Sparse attention while a prompt is read: every query selects its own few thousand rows of the cache, and even neighbouring queries differ
// too much to share them. The Q heads of a K/V head (up to 16) do share them, so they are the columns of the matrix unit: a block has one query
// and one K/V head and reads each of its rows once.
//
// The rows are kept in groups of 4 (attention that selects whole blocks of tokens picks neighbouring rows), in the order the products need:
//   K4: [K/V head][group][16 parts][4 rows][16 values], V4: [K/V head][group][256 values][4 rows]
// A wave takes 4 groups at a time. The scores of its 16 rows are 16 products over the values of Q and K, then V4 times their exponentials adds to
// the sums of all heads. The exponentials are taken relative to a reference near the largest score so far, which is moved only when a score is
// far above it. At the end the waves of a block bring their sums to the same reference and add them up.

static constexpr int FATTN_ROWS_D     = 256; // values of a K, V and Q row
static constexpr int FATTN_ROWS_T     = FATTN_ROWS_D/16;
static constexpr int FATTN_ROWS_WARPS = 4;   // of a block
static constexpr int FATTN_ROWS_WAVES = 6;   // per SIMD

#if defined(GGML_USE_HIP) && defined(RDNA3)
typedef _Float16 far_h2  __attribute__((ext_vector_type(2)));
typedef _Float16 far_h4  __attribute__((ext_vector_type(4)));
typedef _Float16 far_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 far_h16 __attribute__((ext_vector_type(16)));
typedef float    far_f4  __attribute__((ext_vector_type(4)));
typedef float    far_f8  __attribute__((ext_vector_type(8)));
typedef uint32_t far_u2  __attribute__((ext_vector_type(2)));
typedef uint32_t far_u4  __attribute__((ext_vector_type(4)));

// the value of lane + 16 or lane - 16
static __device__ __forceinline__ uint32_t far_swap(const uint32_t v) {
    return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xFEDCBA98u, true, false);
}
static __device__ __forceinline__ float far_swap(const float v) {
    return __builtin_bit_cast(float, far_swap(__builtin_bit_cast(uint32_t, v)));
}
// keeps the compiler from moving shared memory accesses of a wave past each other, the unit runs them in order
static __device__ __forceinline__ void far_fence() {
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

// n values of a row from value i on, i and n within a block of the type
template <ggml_type type, int n>
static __device__ __forceinline__ void far_values(const char * row, const int i, half * v) {
    if constexpr (type == GGML_TYPE_F16) {
        const half * p = (const half *) row + i;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            v[j] = p[j];
        }
    } else {
        static_assert(type == GGML_TYPE_Q8_0 && n % 4 == 0);
        const block_q8_0 * b = (const block_q8_0 *) row + i/QK8_0;
        const float d = b->d;
        uint32_t q[n/4];
        memcpy(q, b->qs + i%QK8_0, n);
#pragma unroll
        for (int j = 0; j < n; ++j) {
            v[j] = (float) (int8_t) (q[j/4] >> (8*(j%4)))*d;
        }
    }
}

template <ggml_type type>
static __global__ void fattn_rows_pack_k(const char * K, half * K4, const int n_kv, const int n_head, const int64_t nb_row, const int64_t nb_head) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) n_head*n_kv*FATTN_ROWS_T; i += (int64_t) gridDim.x*blockDim.x) {
        const int t = i % FATTN_ROWS_T;
        const int r = i / FATTN_ROWS_T % n_kv;
        const int h = i / FATTN_ROWS_T / n_kv;
        __align__(16) half v[16];
        far_values<type, 16>(K + r*nb_row + h*nb_head, 16*t, v);
        memcpy(K4 + ((int64_t) h*n_kv + r/4*4)*FATTN_ROWS_D + t*64 + r%4*16, v, sizeof(v));
    }
}

template <ggml_type type>
static __global__ void fattn_rows_pack_v(const char * V, half * V4, const int n_kv, const int n_head, const int64_t nb_row, const int64_t nb_head) {
    constexpr int n = 8; // values of 4 rows per thread
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < (int64_t) n_head*(n_kv/4)*(FATTN_ROWS_D/n); i += (int64_t) gridDim.x*blockDim.x) {
        const int p = i % (FATTN_ROWS_D/n);
        const int g = i / (FATTN_ROWS_D/n) % (n_kv/4);
        const int h = i / (FATTN_ROWS_D/n) / (n_kv/4);
        half v[4][n];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            far_values<type, n>(V + (int64_t) (4*g + r)*nb_row + h*nb_head, n*p, v[r]);
        }
        __align__(16) half w[4*n];
#pragma unroll
        for (int j = 0; j < 4*n; ++j) {
            w[j] = v[j%4][j/4];
        }
        memcpy(V4 + ((int64_t) h*n_kv + 4*g)*FATTN_ROWS_D + 4*n*p, w, sizeof(w));
    }
}

// The groups with rows that a query can see: number*16 + a bit for each row. The count has FATTN_ROWS_BIAS added if a value of the mask is not 0.
static constexpr int FATTN_ROWS_BIAS = 1 << 30;

__launch_bounds__(256)
static __global__ void fattn_rows_lists(const half * mask, const int64_t stride_mask, const int n_kv, int32_t * lists, int32_t * counts, const int stride) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = 256/warp_size;
    constexpr int n         = 8; // groups per thread at a time
    __shared__ int warp_counts[nwarps];
    __shared__ int biased;

    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const uint4 * m = (const uint4 *) (mask + blockIdx.x*stride_mask); // 2 groups each
    int32_t * list = lists + (int64_t) blockIdx.x*stride;

    if (tid == 0) {
        biased = 0;
    }
    int  count = 0;
    bool bias  = false;
    for (int g0 = 0; g0 < n_kv/4; g0 += 256*n) {
        const int g = g0 + tid*n;
        int32_t e[n];
        int found = 0;
        uint4 w[n/2];
#pragma unroll
        for (int j = 0; j < n/2; ++j) {
            w[j] = g + 2*j < n_kv/4 ? m[g/2 + j] : make_uint4(0x7C007C00, 0x7C007C00, 0x7C007C00, 0x7C007C00);
        }
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const uint32_t a = j%2 ? w[j/2].z : w[j/2].x;
            const uint32_t b = j%2 ? w[j/2].w : w[j/2].y;
            // -inf has all bits of the exponent set
            const uint32_t v = ((a & 0x7C00u) != 0x7C00u) | ((a & 0x7C000000u) != 0x7C000000u) << 1 |
                ((b & 0x7C00u) != 0x7C00u) << 2 | ((b & 0x7C000000u) != 0x7C000000u) << 3;
            bias |= ((v & 1) && (a & 0x7FFFu)) || ((v & 2) && (a & 0x7FFF0000u)) || ((v & 4) && (b & 0x7FFFu)) || ((v & 8) && (b & 0x7FFF0000u));
            e[j]   = v ? (g + j)*16 + v : 0;
            found += v != 0;
        }
        const int upto = warp_prefix_inclusive_sum<int, warp_size>(found);
        if (tid % warp_size == warp_size - 1) {
            warp_counts[warp] = upto;
        }
        __syncthreads();
        int at = count + upto - found;
#pragma unroll
        for (int i = 0; i < nwarps; ++i) {
            at    += i < warp ? warp_counts[i] : 0;
            count += warp_counts[i];
        }
#pragma unroll
        for (int j = 0; j < n; ++j) {
            if (e[j] && at < stride) {
                list[at++] = e[j];
            }
        }
        __syncthreads();
    }
    if (bias) {
        biased = 1;
    }
    __syncthreads();
    if (tid == 0) {
        counts[blockIdx.x] = min(count, stride) + (biased ? FATTN_ROWS_BIAS : 0);
    }
}

// max_heads: Q heads of a K/V head that there is room for
template <int max_heads>
__launch_bounds__(FATTN_ROWS_WARPS*32, FATTN_ROWS_WAVES)
static __global__ void fattn_rows(
        const float * Q, const int64_t sq1, const int64_t sq2, const half * K4, const half * V4, const half * mask, const int64_t stride_mask,
        const int32_t * lists, const int32_t * counts, const int stride, const int n_kv, const int n_gqa, const float scale, float * dst,
        const int64_t sd1, const int64_t sd2) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    constexpr int D  = FATTN_ROWS_D;
    constexpr int T  = FATTN_ROWS_T;
    constexpr int NW = FATTN_ROWS_WARPS;
    // Q: [2*T parts of 8 values][heads], then for every wave 64 values of its 16 rows. At the end [waves][waves][32 lanes][8] sums.
    constexpr int size_q = 2*T*max_heads*sizeof(far_h8);
    constexpr int size   = size_q + NW*2048 > NW*NW*1024 ? size_q + NW*2048 : NW*NW*1024;
    __shared__ __align__(16) char shared[size];
    far_h8 * qs = (far_h8 *) shared;

    const int lane  = threadIdx.x % 32;
    const int warp  = threadIdx.x / 32;
    const int l16   = lane % 16;
    const int odd   = lane / 16;
    const int query = blockIdx.x;
    const int head  = blockIdx.y; // of K and V
    far_h8 * rows = (far_h8 *) (shared + size_q) + warp*128;

    for (int i = threadIdx.x; i < 2*T*n_gqa; i += NW*32) {
        const int c = i / (2*T);
        const int p = i % (2*T);
        const far_f4 * q = (const far_f4 *) (Q + query*sq1 + (head*n_gqa + c)*sq2 + 8*p);
        const far_f4 a = q[0];
        const far_f4 b = q[1];
        far_h8 h;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h[j + 0] = (_Float16) a[j];
            h[j + 4] = (_Float16) b[j];
        }
        qs[p*max_heads + c] = h;
    }
    __syncthreads();

    const int col = l16 < n_gqa ? l16 : 0;
    const int32_t * list = lists + (int64_t) query*stride;
    const int  n    = counts[query] & (FATTN_ROWS_BIAS - 1);
    const bool bias = counts[query] & FATTN_ROWS_BIAS;
    const half * row_mask = mask + query*stride_mask;
    K4 += (int64_t) head*n_kv*D;
    V4 += (int64_t) head*n_kv*D;

    far_f8 acc[T] = {};         // values 16*t + 2*i + odd of head l16
    float  ref    = -INFINITY;  // of head l16
    float  sum    = 0.0f;       // of this lane's rows

    for (int g0 = warp*4; g0 < n; g0 += NW*4) {
        int e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            e[j] = g0 + j < n ? list[g0 + j] : 0;
        }

        // the scores of rows 2*i + odd for head l16
        far_f8 s = {};
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += 4) {
            // 32 lanes load 64 values of 4 neighbouring rows, every byte once
            far_h8 x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = ((const far_h8 *) (K4 + (int64_t) (e[j]/16)*4*D + t0*64))[lane];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rows[(lane/8*2 + lane%2)*16 + 4*j + lane/2%4] = x[j]; // [part][half][row]
            }
            far_fence();
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                far_h16 A;
                far_h16 B;
                A.lo = rows[(2*p + 0)*16 + l16];
                A.hi = rows[(2*p + 1)*16 + l16];
                B.lo = qs[(2*(t0 + p) + 0)*max_heads + col];
                B.hi = qs[(2*(t0 + p) + 1)*max_heads + col];
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, s);
            }
            far_fence();
        }

        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 2*i + odd;
            s[i] = (e[r/4] >> (r%4)) & 1 ? s[i]*scale : -INFINITY;
        }
        if (__builtin_expect(bias, 0)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = 2*i + odd;
                s[i] += (float) row_mask[e[r/4]/16*4 + r%4];
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m = fmaxf(m, s[i]);
        }
        m = fmaxf(m, far_swap(m));
        if (__builtin_expect(m > ref + 8.0f, 0)) { // F16 ends at exp(11)
            const float f = ref == -INFINITY ? 0.0f : expf(ref - m);
            sum *= f;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] *= f;
            }
            ref = m;
        }

        // the exponentials of all 16 rows: half of them are in the lane 16 further
        far_h8 h;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = s[i] == -INFINITY ? 0.0f : expf(s[i] - ref);
            sum += p;
            h[i] = (_Float16) p;
        }
        far_h16 P;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = __builtin_bit_cast(uint32_t, (far_h2) { h[2*i], h[2*i + 1] });
            const uint32_t b = far_swap(a);
            const far_h2 even  = __builtin_bit_cast(far_h2, odd ? b : a);
            const far_h2 other = __builtin_bit_cast(far_h2, odd ? a : b);
            P[4*i + 0] = even[0];
            P[4*i + 1] = other[0];
            P[4*i + 2] = even[1];
            P[4*i + 3] = other[1];
        }

#pragma unroll
        for (int t0 = 0; t0 < T; t0 += 4) {
            far_h8 x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = ((const far_h8 *) (V4 + (int64_t) (e[j]/16)*4*D + t0*64))[lane];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rows[j*32 + lane] = x[j]; // [group][64 values][4 rows]
            }
            far_fence();
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const far_h4 * v = (const far_h4 *) rows + 16*p + l16;
                far_h16 A;
                A.lo.lo = v[0];
                A.lo.hi = v[64];
                A.hi.lo = v[128];
                A.hi.hi = v[192];
                acc[t0 + p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, P, acc[t0 + p]);
            }
            far_fence();
        }
    }
    sum += far_swap(sum);

    // all waves to the largest reference
    float * refs = (float *) shared;
    __syncthreads();
    refs[warp*64 + lane]      = ref;
    refs[warp*64 + 32 + lane] = sum;
    __syncthreads();
    float ref_all = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        ref_all = fmaxf(ref_all, refs[w*64 + lane]);
    }
    float sum_all = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        const float r = refs[w*64 + lane];
        sum_all += r == -INFINITY ? 0.0f : refs[w*64 + 32 + lane]*expf(r - ref_all);
    }
    const float f    = ref == -INFINITY ? 0.0f : expf(ref - ref_all);
    const float norm = sum_all > 0.0f ? 1.0f/sum_all : 0.0f; // a query that sees nothing gets zeros
    __syncthreads();

    // wave w adds up the parts t with t % waves == w
    float  * out   = dst + (head*n_gqa + l16)*sd1 + query*sd2;
    far_f8 * parts = (far_f8 *) shared;
#pragma unroll
    for (int t0 = 0; t0 < T; t0 += NW) {
        far_f8 r = {};
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w == warp) {
                r = acc[t0 + w]*f;
            } else {
                parts[(warp*NW + w)*32 + lane] = acc[t0 + w]*f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w != warp) {
                r += parts[(w*NW + warp)*32 + lane];
            }
        }
        if (l16 < n_gqa) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[16*(t0 + warp) + 2*i + odd] = r[i]*norm;
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(Q, sq1, sq2, K4, V4, mask, stride_mask, lists, counts, stride, n_kv, n_gqa, scale, dst, sd1, sd2);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

bool ggml_cuda_flash_attn_ext_shall_use_rows(const int cc, const ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    static const int64_t min_queries = [] {
        const char * env = getenv("GGML_CUDA_FA_ROWS"); // 0: off, else from how many queries on
        return env == nullptr ? (int64_t) 64 : atoll(env) == 0 ? INT64_MAX : (int64_t) atoll(env);
    }();
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!GGML_CUDA_CC_IS_RDNA3(cc) || Q->ne[1] < min_queries || Q->ne[3] != 1 || Q->ne[0] != FATTN_ROWS_D || V->ne[0] != FATTN_ROWS_D ||
            Q->type != GGML_TYPE_F32 || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || V->type != K->type || dst->type != GGML_TYPE_F32) {
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const int64_t n_kv     = K->ne[1];
    const int64_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    return Q->ne[2] <= 16*K->ne[2] && max_bias == 0.0f && logit_softcap == 0.0f && dst->src[4] == nullptr && dst->src[5] == nullptr &&
        !ggml_flash_attn_ext_has_bias(dst) && mask != nullptr && mask->type == GGML_TYPE_F16 && mask->ne[0] == n_kv && mask->ne[1] >= Q->ne[1] &&
        mask->ne[2] == 1 && mask->ne[3] == 1 && mask->nb[1] % 16 == 0 && n_kv_max > 0 && 2*n_kv_max <= n_kv && n_kv % 256 == 0;
#else
    GGML_UNUSED_VARS(cc, dst);
    return false;
#endif // GGML_USE_HIP
}

template <ggml_type type>
static void fattn_rows_pack(const ggml_tensor * K, const ggml_tensor * V, void * K4, void * V4, cudaStream_t stream) {
    const int64_t n_kv   = K->ne[1];
    const int64_t n_head = K->ne[2];
    const auto params = [&](const int64_t n) {
        return ggml_cuda_kernel_launch_params(dim3(std::min<int64_t>(768, (n + 255)/256), 1, 1), dim3(256, 1, 1), 0, stream);
    };
    ggml_cuda_kernel_launch(fattn_rows_pack_k<type>, params(n_head*n_kv*FATTN_ROWS_T),
        (const char *) K->data, (half *) K4, (int) n_kv, (int) n_head, (int64_t) K->nb[1], (int64_t) K->nb[2]);
    ggml_cuda_kernel_launch(fattn_rows_pack_v<type>, params(n_head*n_kv/4*FATTN_ROWS_D/8),
        (const char *) V->data, (half *) V4, (int) n_kv, (int) n_head, (int64_t) V->nb[1], (int64_t) V->nb[2]);
}

void ggml_cuda_flash_attn_ext_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * K4, void * V4) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    cudaStream_t stream = ctx.stream();

    if (K->type == GGML_TYPE_Q8_0) {
        fattn_rows_pack<GGML_TYPE_Q8_0>(K, V, K4, V4, stream);
    } else {
        fattn_rows_pack<GGML_TYPE_F16>(K, V, K4, V4, stream);
    }

    const int64_t n_queries = Q->ne[1];
    const int64_t n_kv      = K->ne[1];
    const int     n_gqa     = Q->ne[2]/K->ne[2];
    const int     stride    = std::min<int64_t>(n_kv/4, ggml_get_op_params_i32(dst, 4) + 64); // a group for every row at worst
    ggml_cuda_pool_alloc<int32_t> lists(ctx.pool(), n_queries*stride);
    ggml_cuda_pool_alloc<int32_t> counts(ctx.pool(), n_queries);
    ggml_cuda_kernel_launch(fattn_rows_lists, ggml_cuda_kernel_launch_params(dim3(n_queries, 1, 1), dim3(256, 1, 1), 0, stream),
        (const half *) mask->data, (int64_t) (mask->nb[1]/sizeof(half)), (int) n_kv, lists.get(), counts.get(), stride);

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const auto launch = [&](auto * kernel) {
        ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(dim3(n_queries, K->ne[2], 1), dim3(FATTN_ROWS_WARPS*32, 1, 1), 0, stream),
            (const float *) Q->data, (int64_t) (Q->nb[1]/sizeof(float)), (int64_t) (Q->nb[2]/sizeof(float)), (const half *) K4, (const half *) V4,
            (const half *) mask->data, (int64_t) (mask->nb[1]/sizeof(half)), (const int32_t *) lists.get(), (const int32_t *) counts.get(), stride,
            (int) n_kv, n_gqa, scale, (float *) dst->data, (int64_t) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)));
    };
    if (n_gqa <= 12) {
        launch(fattn_rows<12>);
    } else {
        launch(fattn_rows<16>);
    }
    CUDA_CHECK(cudaGetLastError());
}
