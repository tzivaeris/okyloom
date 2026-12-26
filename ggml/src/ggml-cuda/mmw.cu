#include "common-arch.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "mmw.cuh"

#include <algorithm>
#include <cstdlib>

// Matrix products in BF16 on the matrix unit of RDNA3, for many columns (reading a prompt). The columns are rounded to BF16 as they are loaded:
// it has the range of F32, so they need no scale. BF16 weights are read where they are. Packed weights are unpacked to BF16 first, which pays
// from a few thousand columns on, with fewer the products of mmw-q.cu are faster.

static constexpr int MMW_K     = 64;        // values of a row or column per step
static constexpr int MMW_WARPS = 8;         // of a block, 16 rows each
static constexpr int MMW_I     = MMW_WARPS*16;
static constexpr int MMW_JG    = 6;         // groups of 16 columns per block
static constexpr int MMW_J     = MMW_JG*16;
static constexpr size_t MMW_UNPACKED_MAX = 32*1024*1024; // bytes of BF16 weights at a time
static constexpr int MMW_WAVES = 12;        // per SIMD: with fewer the units wait for the memory, so the compiler must use few registers

#if defined(GGML_USE_HIP) && defined(RDNA3)
typedef short    mmw_b8  __attribute__((ext_vector_type(8)));  // 8 BF16 values
typedef short    mmw_b16 __attribute__((ext_vector_type(16)));
typedef float    mmw_f8  __attribute__((ext_vector_type(8)));
typedef uint32_t mmw_u4  __attribute__((ext_vector_type(4)));

// two F32 values rounded to BF16: their upper halves
static __device__ __forceinline__ uint32_t mmw_bf16x2(const uint32_t a, const uint32_t b) {
    return __builtin_amdgcn_perm(b + 0x8000u, a + 0x8000u, 0x07060302u);
}

// The first JG groups of columns of a tile. A lane holds a row of A and a column of B, lanes 16 to 31 the same ones as lanes 0 to 15.
template <int JG>
static __device__ __forceinline__ void mmw_tile(
        const mmw_b8 * x, const float * y, float * dst, const int row0, const int col0, const int n_rows, const int n_cols, const int k,
        const int64_t sy, const int64_t sd) {
    extern __shared__ __align__(16) mmw_b8 mmw_shared[]; // [JG][MMW_K/8][16]: the 16 lanes read 16 neighbouring values
    constexpr int n8 = MMW_K/8;

    const int lane = threadIdx.x % 32;
    const int l16  = lane % 16;
    const int row  = row0 + (threadIdx.x/32)*16;

    x += (int64_t) min(row + l16, n_rows - 1)*(k/8);

    mmw_f8 c[JG] = {};

    for (int k0 = 0; k0 < k; k0 += MMW_K) {
        // the weights and the columns of a step are asked for together, so their latency is waited for once
        mmw_b8 a[n8];
#pragma unroll
        for (int i = 0; i < n8; ++i) {
            a[i] = x[k0/8 + i];
        }
#pragma unroll
        for (int q0 = 0; q0 < JG*n8*16; q0 += MMW_WARPS*32) {
            const int q = q0 + threadIdx.x;
            if (q >= JG*n8*16) {
                break;
            }
            const int j = min(col0 + q/(n8*16)*16 + q%16, n_cols - 1);
            const mmw_u4 * p = (const mmw_u4 *) (y + j*sy + k0 + (q/16)%n8*8);
            const mmw_u4 u = p[0];
            const mmw_u4 v = p[1];
            mmw_u4 r;
            r[0] = mmw_bf16x2(u[0], u[1]);
            r[1] = mmw_bf16x2(u[2], u[3]);
            r[2] = mmw_bf16x2(v[0], v[1]);
            r[3] = mmw_bf16x2(v[2], v[3]);
            *(mmw_u4 *) &mmw_shared[q] = r;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < n8; i += 2) {
            mmw_b16 A;
            A.lo = a[i];
            A.hi = a[i + 1];
#pragma unroll
            for (int j = 0; j < JG; ++j) {
                mmw_b16 B;
                B.lo = mmw_shared[(j*n8 + i    )*16 + l16];
                B.hi = mmw_shared[(j*n8 + i + 1)*16 + l16];
                c[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, c[j]);
            }
        }
        __syncthreads();
    }
    // all lanes take part in a product: the compiler must not move the last ones into a branch that only some lanes take
#pragma unroll
    for (int j = 0; j < JG; ++j) {
        __asm__ volatile("" : "+v" (c[j]));
    }

    // value e of a lane is row 2*e + lane/16 and column lane%16
#pragma unroll
    for (int j = 0; j < JG; ++j) {
        const int col = col0 + j*16 + l16;
        if (col < n_cols) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = row + 2*e + lane/16;
                if (r < n_rows) {
                    dst[col*sd + r] = c[j][e];
                }
            }
        }
    }
}
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

__launch_bounds__(MMW_WARPS*32, MMW_WAVES)
static __global__ void mmw_product(
        const nv_bfloat16 * x, const float * y, float * dst, const int n_rows, const int n_cols, const int k, const int64_t sy, const int64_t sd) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    const mmw_b8 * w = (const mmw_b8 *) x;
    const int row0 = blockIdx.x*MMW_I;
    const int col0 = blockIdx.y*MMW_J;
    // chosen once per tile: a check in the innermost loop is slower than computing the empty columns
    switch ((min(n_cols - col0, MMW_J) + 15)/16) {
        case 1:  mmw_tile<1>(w, y, dst, row0, col0, n_rows, n_cols, k, sy, sd); break;
        case 2:  mmw_tile<2>(w, y, dst, row0, col0, n_rows, n_cols, k, sy, sd); break;
        case 3:  mmw_tile<3>(w, y, dst, row0, col0, n_rows, n_cols, k, sy, sd); break;
        case 4:  mmw_tile<4>(w, y, dst, row0, col0, n_rows, n_cols, k, sy, sd); break;
        case 5:  mmw_tile<5>(w, y, dst, row0, col0, n_rows, n_cols, k, sy, sd); break;
        default: mmw_tile<6>(w, y, dst, row0, col0, n_rows, n_cols, k, sy, sd); break;
    }
#else
    GGML_UNUSED_VARS(x, y, dst, n_rows, n_cols, k, sy, sd);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

bool ggml_cuda_mmw_available(const int cc) {
#ifdef GGML_USE_HIP
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MMW");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_RDNA3(cc);
#else
    GGML_UNUSED(cc);
    return false;
#endif // GGML_USE_HIP
}

bool ggml_cuda_should_use_mmw(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const int64_t min_cols = [] {
        const char * env = getenv("GGML_CUDA_MMW_MIN_COLS");
        return env != nullptr ? (int64_t) atoll(env) : (int64_t) 0;
    }();
    const bool    unpack = src0->type != GGML_TYPE_BF16;
    const int64_t least  = min_cols ? min_cols : unpack ? 4096 : 2048;
    return ggml_cuda_mmw_available(cc) && src1->ne[1] >= least && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_matrix(src0) && ggml_is_matrix(src1) && src0->ne[0] % MMW_K == 0 && src0->ne[1] >= 64 && (min_cols || src0->ne[0] >= 1024) &&
        ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && ggml_get_src_scale(dst, 0) == NULL &&
        (uintptr_t) src1->data % 16 == 0 && src1->nb[1] % 16 == 0 && // read 16 bytes at a time
        (unpack ? ggml_is_quantized(src0->type) && ggml_get_to_bf16_cuda(src0->type) != nullptr : (uintptr_t) src0->data % 16 == 0);
}

void ggml_cuda_mul_mat_w(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t k      = src0->ne[0];
    const int64_t n_rows = src0->ne[1];
    const int64_t n_cols = src1->ne[1];
    const bool    unpack = src0->type != GGML_TYPE_BF16;

    // the rows in parts, so that the unpacked weights take little room
    const int64_t step = !unpack ? n_rows :
        std::min<int64_t>(n_rows, std::max<int64_t>(1, (int64_t) (MMW_UNPACKED_MAX/(k*sizeof(nv_bfloat16)))/MMW_I)*MMW_I);
    ggml_cuda_pool_alloc<nv_bfloat16> x(ctx.pool());
    if (unpack) {
        x.alloc(step*k);
    }

    for (int64_t row = 0; row < n_rows; row += step) {
        const int64_t n = std::min(step, n_rows - row);
        const char * w = (const char *) src0->data + row*src0->nb[1];
        if (unpack) {
            ggml_get_to_bf16_cuda(src0->type)(w, x.get(), n*k, ctx.stream());
            w = (const char *) x.get();
        }
        const dim3 grid((n + MMW_I - 1)/MMW_I, (n_cols + MMW_J - 1)/MMW_J, 1);
        ggml_cuda_kernel_launch(mmw_product, ggml_cuda_kernel_launch_params(grid, dim3(MMW_WARPS*32, 1, 1), MMW_J*MMW_K*sizeof(nv_bfloat16), ctx.stream()),
            (const nv_bfloat16 *) w, (const float *) src1->data, (float *) dst->data + row, (int) n, (int) n_cols, (int) k,
            (int64_t) (src1->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
    }
}
