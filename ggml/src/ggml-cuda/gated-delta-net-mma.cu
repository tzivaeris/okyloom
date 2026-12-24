#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
template <typename T, int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                    return;
                }
            }
            q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                            ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
            k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                            ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

// Four tokens at a time without matrix instructions, for cards where gdn_single waits on its barriers.
// With S the state before the chunk, e_i the decay of token i, D_i = e_1 ... e_i and E_ij = e_j+1 ... e_i:
//   delta_i = beta_i * (v_i - D_i * (S^T k_i) - sum_j<i E_ij * (k_i k_j) * delta_j)
//   out_i   = D_i * (S^T q_i) + sum_j<=i E_ij * (q_i k_j) * delta_j
//   S      <- D_4 * S + sum_j E_4j * k_j * delta_j
// The columns of a head share all but S, v and delta, so the coefficients are computed once per head and chunk.
constexpr int CHUNK = 4;

struct gdn_coefs {
    float decay[4]; // D_i
    float beta[4];
    float last[4];  // E_4j
    float kk[6];    // E_ij * (k_i k_j) for (i, j) = 10 20 21 30 31 32
    float qk[10];   // E_ij * (q_i k_j) for (i, j) = 00 10 11 20 21 22 30 31 32 33
};
static_assert(sizeof(gdn_coefs) == 28 * sizeof(float), "gdn_coefs is loaded as a whole");

static __global__ __launch_bounds__(32, 1) void gdn_chunk_coefs(ggml_cuda_gdn_mma_args<float> a, gdn_coefs * coefs) {
    const int     lane  = threadIdx.x;
    const int     hk    = blockIdx.x;
    const int64_t t0    = (int64_t) blockIdx.y * CHUNK;
    const int     seq   = blockIdx.z;
    const int     valid = min((int64_t) CHUNK, a.n_tokens - t0);

    float4 q[CHUNK];
    float4 k[CHUNK];
#pragma unroll
    for (int i = 0; i < CHUNK; ++i) {
        const int64_t off = (seq / a.rq3) * a.sq3 + (t0 + min(i, valid - 1)) * a.sq2 + hk * a.sq1 + 4 * lane;
        q[i] = *(const float4 *) (a.q + off);
        k[i] = *(const float4 *) (a.k + off);
    }

    const auto dot = [](const float4 & x, const float4 & y) {
        return warp_reduce_sum<32>(x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w);
    };
    float kk[6];
    float qk[10];
#pragma unroll
    for (int i = 0, n = 0, m = 0; i < CHUNK; ++i) {
#pragma unroll
        for (int j = 0; j <= i; ++j) {
            const bool used = i < valid;
            qk[m++] = used ? dot(q[i], k[j]) : 0.0f;
            if (j < i) {
                kk[n++] = used ? dot(k[i], k[j]) : 0.0f;
            }
        }
    }

    for (int h = hk; h < a.H; h += a.H_k) {
        float e[CHUNK];
        gdn_coefs c;
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            const int64_t off = seq * a.sb3 + (t0 + min(i, valid - 1)) * a.sb2 + h * a.sb1;
            e[i]      = i < valid ? expf(a.g[off]) : 1.0f;
            c.beta[i] = i < valid ? a.beta[off]    : 0.0f;
        }
#pragma unroll
        for (int i = 0, n = 0, m = 0; i < CHUNK; ++i) {
            c.decay[i] = i == 0 ? e[0] : c.decay[i - 1] * e[i];
#pragma unroll
            for (int j = 0; j <= i; ++j) {
                float E = 1.0f;
#pragma unroll
                for (int l = j + 1; l <= i; ++l) {
                    E *= e[l];
                }
                c.qk[m] = E * qk[m];
                m++;
                if (j < i) {
                    c.kk[n] = E * kk[n];
                    n++;
                }
                if (i == CHUNK - 1) {
                    c.last[j] = E;
                }
            }
        }
        if (lane < int(sizeof(gdn_coefs) / sizeof(float4))) {
            ((float4 *) &coefs[(seq * a.H + h) * ((a.n_tokens + CHUNK - 1) / CHUNK) + blockIdx.y])[lane] = ((const float4 *) &c)[lane];
        }
    }
}

// a wave holds COLS columns of the state, a lane 4 * ROWS4 rows of one of them
template <int COLS>
static __global__ __launch_bounds__(128, 1) void gdn_chunk(ggml_cuda_gdn_mma_args<float> a, const gdn_coefs * coefs) {
    constexpr int lanes = 32 / COLS; // lanes per column
    constexpr int ROWS4 = D / 4 / lanes;

    const int     lane     = threadIdx.x % lanes;
    const int     col      = (blockIdx.y * blockDim.y + threadIdx.y) * COLS + threadIdx.x / lanes;
    const int     h        = blockIdx.x % a.H;
    const int     seq      = blockIdx.x / a.H;
    const int64_t n_chunks = (a.n_tokens + CHUNK - 1) / CHUNK;
    const int64_t soff     = (((int64_t) seq * a.H + h) * D + col) * D;

    const float * q     = a.q + (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const float * k     = a.k + (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const float * v     = a.v + seq * a.sv3 + h * a.sv1 + col;
    float       * out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + col;
    coefs += ((int64_t) seq * a.H + h) * n_chunks;

    float4 S[ROWS4];
#pragma unroll
    for (int r = 0; r < ROWS4; ++r) {
        S[r] = ((const float4 *) (a.state + soff))[r * lanes + lane];
    }

    for (int64_t ic = 0; ic < n_chunks; ++ic) {
        const int64_t t0    = ic * CHUNK;
        const int     valid = min((int64_t) CHUNK, a.n_tokens - t0);

        // all loads first, then the products
        gdn_coefs c;
#pragma unroll
        for (int i = 0; i < int(sizeof(gdn_coefs) / sizeof(float4)); ++i) {
            ((float4 *) &c)[i] = ((const float4 *) &coefs[ic])[i];
        }
        float4 kt[CHUNK][ROWS4];
        float4 qt[CHUNK][ROWS4];
        float  vt[CHUNK];
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            const int64_t t = t0 + min(i, valid - 1);
            vt[i] = v[t * a.sv2];
#pragma unroll
            for (int r = 0; r < ROWS4; ++r) {
                kt[i][r] = ((const float4 *) (k + t * a.sq2))[r * lanes + lane];
                qt[i][r] = ((const float4 *) (q + t * a.sq2))[r * lanes + lane];
            }
        }

        float sk[CHUNK] = {};
        float sq[CHUNK] = {};
#pragma unroll
        for (int r = 0; r < ROWS4; ++r) {
#pragma unroll
            for (int i = 0; i < CHUNK; ++i) {
                sk[i] = fmaf(S[r].x, kt[i][r].x, sk[i]);
                sq[i] = fmaf(S[r].x, qt[i][r].x, sq[i]);
            }
#pragma unroll
            for (int i = 0; i < CHUNK; ++i) {
                sk[i] = fmaf(S[r].y, kt[i][r].y, sk[i]);
                sq[i] = fmaf(S[r].y, qt[i][r].y, sq[i]);
            }
#pragma unroll
            for (int i = 0; i < CHUNK; ++i) {
                sk[i] = fmaf(S[r].z, kt[i][r].z, sk[i]);
                sq[i] = fmaf(S[r].z, qt[i][r].z, sq[i]);
            }
#pragma unroll
            for (int i = 0; i < CHUNK; ++i) {
                sk[i] = fmaf(S[r].w, kt[i][r].w, sk[i]);
                sq[i] = fmaf(S[r].w, qt[i][r].w, sq[i]);
            }
        }

        float delta[CHUNK];
#pragma unroll
        for (int i = 0, n = 0, m = 0; i < CHUNK; ++i) {
            float x = c.decay[i] * warp_reduce_sum<lanes>(sk[i]);
#pragma unroll
            for (int j = 0; j < i; ++j) {
                x = fmaf(c.kk[n++], delta[j], x);
            }
            delta[i] = c.beta[i] * (vt[i] - x);

            float y = c.decay[i] * warp_reduce_sum<lanes>(sq[i]);
#pragma unroll
            for (int j = 0; j <= i; ++j) {
                y = fmaf(c.qk[m++], delta[j], y);
            }
            if (lane == 0 && i < valid) {
                out[(t0 + i) * a.H * D] = y * a.scale;
            }
        }

#pragma unroll
        for (int i = 0; i < CHUNK - 1; ++i) {
            delta[i] *= c.last[i];
        }
#pragma unroll
        for (int r = 0; r < ROWS4; ++r) {
            S[r].x *= c.decay[CHUNK - 1];
            S[r].y *= c.decay[CHUNK - 1];
            S[r].z *= c.decay[CHUNK - 1];
            S[r].w *= c.decay[CHUNK - 1];
        }
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
#pragma unroll
            for (int r = 0; r < ROWS4; ++r) {
                S[r].x = fmaf(kt[i][r].x, delta[i], S[r].x);
                S[r].y = fmaf(kt[i][r].y, delta[i], S[r].y);
                S[r].z = fmaf(kt[i][r].z, delta[i], S[r].z);
                S[r].w = fmaf(kt[i][r].w, delta[i], S[r].w);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS4; ++r) {
        ((float4 *) (a.state_out + soff))[r * lanes + lane] = S[r];
    }
}

template <typename T, int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    chunk4,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head
};

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_0(info.cc)) {
        const auto aligned = [](const void * p) { return (uintptr_t) p % sizeof(float4) == 0; };
        const bool ok = std::is_same_v<T, float> && a.n_tokens >= 64 && aligned(a.q) && aligned(a.k) && aligned(a.state) && aligned(a.state_out) &&
            a.sq1 % 4 == 0 && a.sq2 % 4 == 0 && a.sq3 % 4 == 0 && a.n_tokens / CHUNK < 65535;
        return ok ? gdn_path::chunk4 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    const int device = ctx.device;
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    if constexpr (std::is_same_v<T, float>) {
        if (path == gdn_path::chunk4) {
            constexpr int COLS = 4;
            const int64_t n_chunks = (a.n_tokens + CHUNK - 1) / CHUNK;
            ggml_cuda_pool_alloc<gdn_coefs> coefs(ctx.pool(), a.H * a.n_seqs * n_chunks);
            gdn_chunk_coefs<<<dim3(a.H_k, n_chunks, a.n_seqs), 32, 0, stream>>>(a, coefs.get());
            gdn_chunk<COLS><<<dim3(a.H * a.n_seqs, D / (COLS * 4)), dim3(32, 4), 0, stream>>>(a, coefs.get());
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<T, 16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(ggml_backend_cuda_context &, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(ggml_backend_cuda_context &, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);
