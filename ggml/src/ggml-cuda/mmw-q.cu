#include "common-arch.cuh"
#include "common-launch.cuh"
#include "mmid.cuh"
#include "mmw.cuh"
#include "mmw-weights.cuh"

#include <algorithm>
#include <cstdlib>
#include <type_traits>

// Matrix products of packed weights in F16 on the matrix unit of RDNA3, for many columns (reading a prompt).
// The integer product (mmq.cu) stops every 32 values of a row to turn its 32-bit sums into floats and multiply them by the scales of both
// blocks, which takes about as long as the products. Here every tile unpacks its rows to F16 and the columns are F16 too, so the matrix unit
// adds up a whole row in F32 without a stop. Both kinds of product have the same rate on RDNA3 (512 operations a clock and unit). A column
// keeps 11 bits of every value instead of 8 for 32 values with one scale, so the result is also closer to the exact one.
// For MUL_MAT_ID a tile has the columns of one expert. All experts unpacked would be far too large, so nothing is unpacked ahead.

static constexpr int MMW_Q_WARPS = 8;  // of a block, 16 rows each
static constexpr int MMW_Q_I     = MMW_Q_WARPS*16;
static constexpr int MMW_Q_JG    = 10; // groups of 16 columns per block at most
static constexpr int MMW_Q_J     = MMW_Q_JG*16;
static constexpr int MMW_Q_K     = 64; // values of a row or column per step
static constexpr int MMW_Q_WAVES = 10;  // per SIMD: with fewer the units wait for the memory, so the compiler must use few registers

// what becomes of the values of a product
enum mmw_q_out {
    MMW_Q_OUT_F32,
    MMW_Q_OUT_F16,      // times MMW_Q_F16_SCALE
    MMW_Q_OUT_UP,       // silu(other)*value: other is the gate that was computed before
    MMW_Q_OUT_GATE,     // silu(value)*other
};
static constexpr float MMW_Q_F16_SCALE = 1.0f/8.0f;

// A sixteenth of the values as F16, which ends at 65504: larger ones are cut off there.
static __global__ void mmw_q_columns(const float4 * x, half * y, const int64_t n4) {
    constexpr int n = 4; // loads of a thread at a time
    for (int64_t i0 = (int64_t) blockIdx.x*blockDim.x*n + threadIdx.x; i0 < n4; i0 += (int64_t) gridDim.x*blockDim.x*n) {
        float4 v[n];
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const int64_t j = i0 + i*(int) blockDim.x;
            v[i] = j < n4 ? x[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const int64_t j = i0 + i*(int) blockDim.x;
            const auto h = [](const float f) { return (half) fminf(fmaxf(f*(1.0f/16.0f), -65504.0f), 65504.0f); };
            if (j < n4) {
                const half2 r[2] = { make_half2(h(v[i].x), h(v[i].y)), make_half2(h(v[i].z), h(v[i].w)) };
                ((uint2 *) y)[j] = *(const uint2 *) r;
            }
        }
    }
}

// Splits the columns of every expert evenly into tiles. The places for the tiles of a range begin at its number plus the number of full tiles
// before it, so there are always enough of them, and the ones left over get empty tiles.
static __global__ void mmw_q_tiles(const ggml_cuda_mm_id_tile_spec * ranges, const int n, ggml_cuda_mm_id_tile_spec * tiles, const int n_tiles) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const ggml_cuda_mm_id_tile_spec r = ranges[i];
        const int end   = i + 1 < n ? i + 1 + ranges[i + 1].col_low/MMW_Q_J : n_tiles;
        const int cols  = r.col_high - r.col_low;
        const int parts = max(1, (cols + MMW_Q_J - 1)/MMW_Q_J);
        const int width = ((cols + parts - 1)/parts + 15)/16*16;
        int c = r.col_low;
        for (int t = i + r.col_low/MMW_Q_J; t < end; ++t) {
            const int c1 = min(c + width, r.col_high);
            tiles[t] = {r.expert, c, max(c, c1), 0};
            c = max(c, c1);
        }
    }
}

#if defined(GGML_USE_HIP) && defined(RDNA3)
typedef float mmw_f8 __attribute__((ext_vector_type(8)));

// f with the constants 0 to n - 1: the compiler keeps an array in registers only if it knows all places early enough
template <int n, typename F, int i = 0>
static __device__ __forceinline__ void mmw_for(const F & f) {
    if constexpr (i < n) {
        f(std::integral_constant<int, i>{});
        mmw_for<n, F, i + 1>(f);
    }
}

// Place of the values [8*k8, 8*k8 + 8) of a column in shared memory. 8 lanes that load neighbouring values of a column and 16 lanes that
// read the same values of neighbouring columns both hit all banks.
static __device__ __forceinline__ int mmw_q_place(const int col, const int k8) {
    return (col/16*(MMW_Q_K/8) + k8)*16 + (col + k8)%16;
}

template <ggml_type type, int JG>
static __device__ __forceinline__ void mmw_q_tile(
        const char * x, const _Float16 * y, const int32_t * ids_src1, const int32_t * ids_dst, float * dst, const int row0, const int n_cols,
        const int n_rows, const int k, const int64_t row_size, const int64_t sy, const int64_t sd, const float * other, const int out) {
    extern __shared__ __align__(16) char mmw_q_shared[]; // the table of the type, then the columns: [JG][MMW_Q_K/8][16]
    constexpr int n8 = MMW_Q_K/8;
    constexpr int nq = JG*n8*16;       // groups of 8 values of the columns per step
    constexpr int nt = MMW_Q_WARPS*32;

    typedef mmw_weights<type> weights;
    weights::table(mmw_q_shared);
    mmw_h8 * ys = (mmw_h8 *) (mmw_q_shared + mmw_table_size(type));

    const int lane = threadIdx.x % 32;
    const int l16  = lane % 16;
    const int row  = row0 + (threadIdx.x/32)*16;

    // places in x and y as 32-bit offsets in bytes, that takes fewer registers and instructions than pointers
    const uint32_t xl = min(row + l16, n_rows - 1)*(uint32_t) row_size;

    // the parts of the columns that this lane loads in every step
    constexpr int nl = (nq + nt - 1)/nt;
    uint32_t yl[nl];
#pragma unroll
    for (int i = 0; i < nl; ++i) {
        const int q = i*nt + threadIdx.x;
        const int col = min(q/n8, n_cols - 1);
        yl[i] = ((ids_src1 ? ids_src1[col] : col)*(uint32_t) sy + q%n8*8)*sizeof(half);
    }

    mmw_f8 c[JG] = {};

    for (int kx = 0; kx < k; kx += weights::values) {
        mmw_raw<weights::size> w;
        w.load(x + (xl + (uint32_t) (kx/weights::values*weights::size)));
        mmw_for<weights::values/MMW_Q_K>([&](auto part) {
#pragma unroll
            for (int i = 0; i < nl; ++i) {
                const int q = i*nt + threadIdx.x;
                if (q >= nq) {
                    break;
                }
                ys[mmw_q_place(q/n8, q%n8)] =
                    *(const mmw_h8 *) ((const char *) y + (yl[i] + (uint32_t) ((kx + part()*MMW_Q_K)*sizeof(half))));
            }
            __syncthreads();
            mmw_for<MMW_Q_K/16>([&](auto i) {
                const mmw_h16 A = weights::get(w, part(), i(), mmw_q_shared);
#pragma unroll
                for (int j = 0; j < JG; ++j) {
                    mmw_h16 B;
                    B.lo = ys[mmw_q_place(j*16 + l16, 2*i())];
                    B.hi = ys[mmw_q_place(j*16 + l16, 2*i() + 1)];
                    c[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, c[j]);
                }
            });
            // the compiler would put the products of a part off until the next ones and keep all their columns in registers
#pragma unroll
            for (int j = 0; j < JG; ++j) {
                __asm__ volatile("" : "+v" (c[j]));
            }
            __syncthreads();
        });
    }

    // value e of a lane is row 2*e + lane/16 and column lane%16
#pragma unroll
    for (int j = 0; j < JG; ++j) {
        const int col = j*16 + l16;
        if (col < n_cols) {
            const int64_t at = (ids_dst ? ids_dst[col] : col)*sd + row + lane/16;
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = c[j][e]*(16.0f/MMW_X_SCALE);
            }
            if (out == MMW_Q_OUT_F16) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (row + 2*e + lane/16 < n_rows) {
                        ((half *) dst)[at + 2*e] = (half) fminf(fmaxf(v[e]*MMW_Q_F16_SCALE, -65504.0f), 65504.0f);
                    }
                }
                continue;
            }
            if (out != MMW_Q_OUT_F32) {
                float o[8] = {};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (row + 2*e + lane/16 < n_rows) {
                        o[e] = other[at + 2*e];
                    }
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float gate = out == MMW_Q_OUT_UP ? o[e] : v[e];
                    const float up   = out == MMW_Q_OUT_UP ? v[e] : o[e];
                    v[e] = up*gate/(1.0f + expf(-gate));
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (row + 2*e + lane/16 < n_rows) {
                    dst[at + 2*e] = v[e];
                }
            }
        }
    }
}
#endif // defined(GGML_USE_HIP) && defined(RDNA3)

template <ggml_type type>
__launch_bounds__(MMW_Q_WARPS*32, MMW_Q_WAVES)
static __global__ void mmw_q_product(
        const char * x, const half * y, const int32_t * ids_src1, const int32_t * ids_dst, const ggml_cuda_mm_id_tile_spec * tiles, float * dst,
        const int cols, const int width, const int n_rows, const int k, const int64_t row_size, const int64_t expert_size, const int64_t sy, const int64_t sd,
        const float * other, const int out) {
#if defined(GGML_USE_HIP) && defined(RDNA3)
    // without ids the tiles are neighbouring columns, width of them each
    ggml_cuda_mm_id_tile_spec t = { 0, (int) blockIdx.y*width, min((int) blockIdx.y*width + width, cols), 0 };
    if (tiles) {
        t = tiles[blockIdx.y];
        ids_src1 += t.col_low;
        ids_dst  += t.col_low;
    } else {
        y     += t.col_low*sy;
        dst   += t.col_low*sd;
        other += t.col_low*sd;
    }
    const int n_cols = t.col_high - t.col_low;
    if (n_cols <= 0) {
        GGML_CUDA_EXIT_BLOCK;
    }
    x += t.expert*expert_size;
    const int row0 = blockIdx.x*MMW_Q_I;
    const _Float16 * ys = (const _Float16 *) y;
#define X(n) case n: mmw_q_tile<type, n>(x, ys, ids_src1, ids_dst, dst, row0, n_cols, n_rows, k, row_size, sy, sd, other, out); break;
    static_assert(MMW_Q_JG == 10);
    switch ((n_cols + 15)/16) {
        X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10)
    }
#undef X
#else
    GGML_UNUSED_VARS(x, y, ids_src1, ids_dst, tiles, dst, cols, width, n_rows, k, row_size, expert_size, sy, sd, other, out);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
}

#ifdef GGML_USE_HIP
#define MMW_Q_TYPES(X) X(Q2_0) X(Q4_0) X(Q8_0) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) \
    X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS)
#else
#define MMW_Q_TYPES(X)
#endif // GGML_USE_HIP

bool ggml_cuda_should_use_mmw_q(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
#define X(t) || src0->type == GGML_TYPE_##t
    const bool type_ok = false MMW_Q_TYPES(X);
#undef X
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MMW_Q");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || !type_ok || !ggml_cuda_mmw_available(cc) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src0->ne[0] % MMW_Q_K != 0 || src0->ne[1] < 64 || src0->ne[3] != 1 || src1->ne[3] != 1 ||
            src0->nb[2] != src0->nb[1]*src0->ne[1] || !ggml_is_contiguous(src1) || (uintptr_t) src1->data % 16 != 0 || // read 16 bytes at a time
            dst->nb[0] != sizeof(float) || dst->nb[2] != dst->nb[1]*dst->ne[1] || ggml_get_src_scale(dst, 0) != NULL) {
        return false;
    }
    static const int64_t min_cols = [] {
        const char * env = getenv("GGML_CUDA_MMW_Q_MIN_COLS");
        return env != nullptr ? (int64_t) atoll(env) : (int64_t) 0;
    }();
    if (!ids) {
        return src0->ne[2] == 1 && src1->ne[2] == 1 && src1->ne[1] >= (min_cols ? min_cols : 256);
    }
    // Every tile unpacks its weights again, so an expert needs some columns. The integer product is quick for the types of 2 and 3 bits.
    const int64_t cols_per_expert = min_cols ? 1 : src0->type == GGML_TYPE_Q2_0 ? 20 : src0->type == GGML_TYPE_IQ3_S ? 10 : 1;
    return dst->ne[1] == ids->ne[0] && src1->ne[2] >= (min_cols ? min_cols : 64) && src1->ne[2]*ids->ne[0] > cols_per_expert*src0->ne[2] + 1;
}

static void mmw_q_launch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        void * dst_data, const void * other, const mmw_q_out out) {
    const int64_t n_cols = dst->ne[1]*dst->ne[2];
    cudaStream_t  stream = ctx.stream();

    int n_tiles = (n_cols + MMW_Q_J - 1)/MMW_Q_J;
    int width   = ((n_cols + n_tiles - 1)/n_tiles + 15)/16*16;
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> ranges(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool());
    if (ids) {
        const int64_t n_experts = src0->ne[2];
        const int64_t n_tokens  = src1->ne[2];
        const int64_t n_used    = ids->ne[0];
        // the columns sorted by expert: with tiles as wide as all columns the helper writes the columns of every expert
        GGML_ASSERT(!ggml_cuda_mm_ids_tiles_by_col(n_experts, n_cols, n_cols));
        const int n_ranges = ggml_cuda_mm_ids_n_tiles(n_experts, n_cols, n_cols);
        n_tiles += n_ranges;
        ids_src1.alloc(n_cols);
        ids_dst.alloc(n_cols);
        ranges.alloc(n_ranges);
        tiles.alloc(n_tiles);
        {
            ggml_cuda_pool_alloc<int32_t> tmp(ctx.pool());
            if (const int64_t n_tmp = ggml_cuda_mm_ids_n_tmp(n_experts, n_tokens, n_used); n_tmp > 0) {
                tmp.alloc(n_tmp);
            }
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), ranges.get(),
                n_experts, n_tokens, n_used, src1->ne[1], n_cols, ids->nb[1]/sizeof(int32_t), src1->nb[2]/src1->nb[1], /*write_inverse =*/ false,
                dst_data, dst->ne[0], dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                out == MMW_Q_OUT_F16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, tmp.ptr, stream); // it writes zeros, the same bits for F16 and BF16
            CUDA_CHECK(cudaGetLastError());
        }
        ggml_cuda_kernel_launch(mmw_q_tiles, ggml_cuda_kernel_launch_params(dim3((n_ranges + 255)/256, 1, 1), dim3(256, 1, 1), 0, stream),
            (const ggml_cuda_mm_id_tile_spec *) ranges.get(), n_ranges, tiles.get(), n_tiles);
    }

    const int64_t n4 = ggml_nelements(src1)/4;
    ggml_cuda_pool_alloc<half> y(ctx.pool(), 4*n4);
    ggml_cuda_kernel_launch(mmw_q_columns, ggml_cuda_kernel_launch_params(dim3(std::min<int64_t>(768, (n4 + 1023)/1024), 1, 1), dim3(256, 1, 1), 0, stream),
        (const float4 *) src1->data, y.get(), n4);

    const dim3 grid((src0->ne[1] + MMW_Q_I - 1)/MMW_Q_I, n_tiles, 1);
    switch (src0->type) {
#define X(t) case GGML_TYPE_##t: { \
            const int table = mmw_table_size(GGML_TYPE_##t); \
            ggml_cuda_kernel_launch(mmw_q_product<GGML_TYPE_##t>, \
                ggml_cuda_kernel_launch_params(grid, dim3(MMW_Q_WARPS*32, 1, 1), table + MMW_Q_J*MMW_Q_K*sizeof(half), stream), \
                (const char *) src0->data, (const half *) y.get(), (const int32_t *) ids_src1.ptr, (const int32_t *) ids_dst.ptr, \
                (const ggml_cuda_mm_id_tile_spec *) tiles.ptr, (float *) dst_data, (int) n_cols, width, (int) src0->ne[1], (int) src0->ne[0], \
                (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src1->ne[0], (int64_t) (dst->nb[1]/sizeof(float)), \
                (const float *) other, (int) out); \
        } break;
        MMW_Q_TYPES(X)
#undef X
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_w_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    mmw_q_launch(ctx, src0, src1, ids, dst, dst->data, nullptr, MMW_Q_OUT_F32);
}

void ggml_cuda_mul_mat_w_q_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * glu) {
    const bool is_up = glu->src[1] == mm;
    mmw_q_launch(ctx, mm->src[0], mm->src[1], mm->op == GGML_OP_MUL_MAT_ID ? mm->src[2] : nullptr, glu, glu->data,
        glu->src[is_up ? 0 : 1]->data, is_up ? MMW_Q_OUT_UP : MMW_Q_OUT_GATE);
}

// every token: the sum of its experts' outputs times their weights
static __global__ void mmw_q_reduce(const half * experts, const float * weights, float * dst, const int n_embd, const int n_used, const int n_tokens) {
    const int token = blockIdx.x;
    float w[16];
    for (int e = 0; e < n_used; ++e) {
        w[e] = weights[(int64_t) token*n_used + e]*(1.0f/MMW_Q_F16_SCALE);
    }
    for (int i = threadIdx.x*2; i < n_embd; i += 2*blockDim.x) {
        float a = 0.0f;
        float b = 0.0f;
        for (int e = 0; e < n_used; ++e) {
            const half2 v = *(const half2 *) (experts + ((int64_t) token*n_used + e)*n_embd + i);
            a += (float) v.x*w[e];
            b += (float) v.y*w[e];
        }
        *(float2 *) (dst + (int64_t) token*n_embd + i) = make_float2(a, b);
    }
    GGML_UNUSED(n_tokens);
}

void ggml_cuda_mul_mat_w_q_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * weights, ggml_tensor * dst) {
    // the outputs of the experts go to the first half of the memory of mm, as F16: this is the largest tensor of the layer
    mmw_q_launch(ctx, mm->src[0], mm->src[1], mm->src[2], mm, mm->data, nullptr, MMW_Q_OUT_F16);
    ggml_cuda_kernel_launch(mmw_q_reduce, ggml_cuda_kernel_launch_params(dim3(mm->ne[2], 1, 1), dim3(256, 1, 1), 0, ctx.stream()),
        (const half *) mm->data, (const float *) weights->data, (float *) dst->data, (int) mm->ne[0], (int) mm->ne[1], (int) mm->ne[2]);
}
