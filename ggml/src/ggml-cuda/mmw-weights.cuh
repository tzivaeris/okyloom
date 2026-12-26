#pragma once

#include "common.cuh"

// Packed weights of a row as F16 for the matrix unit of RDNA3 (mmw-q.cu), multiplied by MMW_X_SCALE.
// A lane loads the bytes of a chunk of its row at once, get<c, i>() turns the 16 values from 64*c + 16*i into F16. A byte becomes the mantissa
// of a number with the exponent of 1024, so four bytes take two instructions, and one subtraction then removes 1024 and the bias of the type.
// Types with a grid or a list of values read them from a table that the block keeps in shared memory.

static constexpr float MMW_X_SCALE = 64.0f; // F16 loses bits below 6e-5

// bytes of shared memory for the table of a type
static constexpr __host__ __device__ int mmw_table_size(const ggml_type type) {
    return type == GGML_TYPE_Q2_0 ? 256*8 : type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS ? 256*4 :
        type == GGML_TYPE_IQ2_XXS ? 256*16 : type == GGML_TYPE_IQ2_XS ? 512*16 : type == GGML_TYPE_IQ2_S ? 1024*16 :
        type == GGML_TYPE_IQ3_XXS ? 256*8 : type == GGML_TYPE_IQ3_S ? 512*8 : 0;
}

#if defined(GGML_USE_HIP) && defined(RDNA3)
typedef _Float16 mmw_h2  __attribute__((ext_vector_type(2)));
typedef _Float16 mmw_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 mmw_h16 __attribute__((ext_vector_type(16)));
typedef uint32_t mmw_u2  __attribute__((ext_vector_type(2)));
typedef uint32_t mmw_u4  __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ mmw_h2 mmw_as_h2(const uint32_t v) { return __builtin_bit_cast(mmw_h2, v); }
static __device__ __forceinline__ float  mmw_half(const uint32_t v)  { return (float) __builtin_bit_cast(_Float16, (uint16_t) v); }

// n bytes in registers: a few wide loads take the memory less time than many small ones
template <int n>
struct mmw_raw {
    uint32_t w[(n + 3)/4];

    template <typename T, int words>
    static __device__ __forceinline__ void get(uint32_t * w, const char * p) {
        typedef T U __attribute__((aligned(1)));
        const T v = *(const U *) p;
#pragma unroll
        for (int i = 0; i < words; ++i) {
            w[i] = ((const uint32_t *) &v)[i];
        }
    }
    __device__ __forceinline__ void load(const char * p) {
#pragma unroll
        for (int i = 0; i + 16 <= n; i += 16) {
            get<mmw_u4, 4>(w + i/4, p + i);
        }
        constexpr int i8 = n/16*16;
        constexpr int i4 = i8 + (n - i8)/8*8;
        constexpr int i2 = i4 + (n - i4)/4*4;
        if constexpr (i4 > i8) {
            get<mmw_u2, 2>(w + i8/4, p + i8);
        }
        if constexpr (i2 > i4) {
            get<uint32_t, 1>(w + i4/4, p + i4);
        }
        if constexpr (n > i2) {
            static_assert(n - i2 == 2);
            typedef uint16_t U __attribute__((aligned(1)));
            w[i2/4] = *(const U *) (p + i2);
        }
    }
    // the places are known when compiling
    __device__ __forceinline__ uint32_t u32(const int i) const {
        return i%4 == 0 ? w[i/4] : __builtin_amdgcn_alignbyte(w[i/4 + 1], w[i/4], i%4);
    }
    __device__ __forceinline__ uint32_t u16(const int i) const { return i%4 == 3 ? u32(i) & 65535 : (w[i/4] >> (8*(i%4))) & 65535; }
    __device__ __forceinline__ uint32_t u8(const int i)  const { return (w[i/4] >> (8*(i%4))) & 255; }
};

// bytes 0 and 1 (or 2 and 3) of v as 1024 + byte
template <int hi>
static __device__ __forceinline__ mmw_h2 mmw_bytes(const uint32_t v) {
    return mmw_as_h2(__builtin_amdgcn_perm(0x64646464u, v, hi ? 0x04030402u : 0x04010400u));
}

// 16 bytes q as (q - bias)*s - m
template <bool has_min>
static __device__ __forceinline__ mmw_h16 mmw_linear(const uint32_t * v, const float bias, const float s, const float m) {
    const mmw_h2 off = (_Float16) (-1024.0f - bias);
    const mmw_h2 sh  = (_Float16) (s*MMW_X_SCALE);
    const mmw_h2 mh  = (_Float16) (m*MMW_X_SCALE);
    mmw_h16 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const mmw_h2 a = has_min ? (mmw_bytes<0>(v[i]) + off)*sh - mh : (mmw_bytes<0>(v[i]) + off)*sh;
        const mmw_h2 b = has_min ? (mmw_bytes<1>(v[i]) + off)*sh - mh : (mmw_bytes<1>(v[i]) + off)*sh;
        r[4*i + 0] = a[0];
        r[4*i + 1] = a[1];
        r[4*i + 2] = b[0];
        r[4*i + 3] = b[1];
    }
    return r;
}

// 16 values from a table times s
static __device__ __forceinline__ mmw_h16 mmw_scaled(const mmw_u4 a, const mmw_u4 b, const float s) {
    const mmw_h2 sh = (_Float16) (s*MMW_X_SCALE);
    mmw_h16 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const mmw_h2 x = mmw_as_h2(a[i])*sh;
        const mmw_h2 y = mmw_as_h2(b[i])*sh;
        r[2*i + 0] = x[0];
        r[2*i + 1] = x[1];
        r[2*i + 8] = y[0];
        r[2*i + 9] = y[1];
    }
    return r;
}

// IQ4: the values of 16 nibbles, the table has the two values of a byte
static __device__ __forceinline__ mmw_h16 mmw_iq4(const uint32_t * v, const float s, const char * t) {
    const uint32_t * u = (const uint32_t *) t;
    mmw_u4 r[2];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t w = v[l] | (v[l] >> 4); // the nibbles of bytes 0 and 1 in byte 0, those of bytes 2 and 3 in byte 2
        r[l/2][2*(l%2) + 0] = u[w & 255];
        r[l/2][2*(l%2) + 1] = u[(w >> 16) & 255];
    }
    return mmw_scaled(r[0], r[1], s);
}
static __device__ void mmw_table_iq4(char * t) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        ((_Float16 *) t)[2*i + 0] = (_Float16) (float) kvalues_iq4nl[i & 15];
        ((_Float16 *) t)[2*i + 1] = (_Float16) (float) kvalues_iq4nl[i >> 4];
    }
}

// IQ2 and IQ3: the values of the grid
template <typename T>
static __device__ void mmw_table_grid(char * t, const T * grid, const int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const T g = grid[i];
#pragma unroll
        for (int j = 0; j < (int) sizeof(T); ++j) {
            ((_Float16 *) t)[sizeof(T)*i + j] = (_Float16) (float) ((g >> (8*j)) & 255);
        }
    }
}
// 8 values with the sign bits n, a table of the signs is slower: the lanes would read it all over the place
static __device__ __forceinline__ mmw_u4 mmw_signed(mmw_u4 v, const uint32_t n) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] ^= ((n << (15 - 2*j)) & 0x8000u) | ((n << (30 - 2*j)) & 0x80000000u);
    }
    return v;
}
static __device__ __forceinline__ mmw_u4 mmw_pair(const mmw_u2 a, const mmw_u2 b) {
    mmw_u4 r;
    r.lo = a;
    r.hi = b;
    return r;
}
// 7 sign bits from bit i of v, the eighth makes their sum even
static __device__ __forceinline__ uint32_t mmw_signs7(const uint32_t v, const int i) {
    const uint32_t n = (v >> i) & 127;
    return n | (__builtin_popcount(n) << 7);
}

// the scale and the minimum of 32 values j (0 to 7) of a K-quant, 12 bytes from i on have them with 6 bits each
template <int n>
static __device__ __forceinline__ void mmw_k4(const mmw_raw<n> & r, const int i, const int j, float & d, float & m) {
    uint32_t a;
    uint32_t b;
    if (j < 4) {
        a = r.u8(i + j) & 63;
        b = r.u8(i + 4 + j) & 63;
    } else {
        const uint32_t v = r.u8(i + 4 + j);
        a = (v & 15) | ((r.u8(i - 4 + j) >> 6) << 4);
        b = (v >> 4) | ((r.u8(i + j)     >> 6) << 4);
    }
    d = (float) a;
    m = (float) b;
}

// values and size: of a chunk
template <ggml_type type> struct mmw_weights;

template <> struct mmw_weights<GGML_TYPE_Q4_0> {
    static constexpr int values = 64;
    static constexpr int size   = 2*sizeof(block_q4_0);
    static __device__ void table(char *) {}
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int, const int i, const char *) {
        const int b = i/2*sizeof(block_q4_0);
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = (r.u32(b + 2 + 4*l) >> (4*(i%2))) & 0x0F0F0F0Fu;
        }
        return mmw_linear<false>(v, 8.0f, mmw_half(r.u16(b)), 0.0f);
    }
};

template <> struct mmw_weights<GGML_TYPE_Q8_0> {
    static constexpr int values = 64;
    static constexpr int size   = 2*sizeof(block_q8_0);
    static __device__ void table(char *) {}
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int, const int i, const char *) {
        const int b = i/2*sizeof(block_q8_0);
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = r.u32(b + 2 + 16*(i%2) + 4*l) ^ 0x80808080u;
        }
        return mmw_linear<false>(v, 128.0f, mmw_half(r.u16(b)), 0.0f);
    }
};

template <> struct mmw_weights<GGML_TYPE_Q3_K> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_q3_K);
    static __device__ void table(char *) {}
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char *) {
        constexpr int qs = QK_K/8;
        constexpr int sc = qs + QK_K/4;
        const int plane = 2*(c%2) + i/2;
        const int g     = 4*c + i;
        const uint32_t us = ((r.u8(sc + g%8) >> (4*(g/8))) & 15) | (((r.u8(sc + 8 + g%4) >> (2*(g/4))) & 3) << 4);
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = ((r.u32(qs + 32*(c/2) + 16*(i%2) + 4*l) >> (2*plane)) & 0x03030303u) |
                (((r.u32(16*(i%2) + 4*l) >> (4*(c/2) + plane)) & 0x01010101u) << 2);
        }
        return mmw_linear<false>(v, 4.0f, mmw_half(r.u16(sc + 12))*((float) us - 32.0f), 0.0f);
    }
};

template <> struct mmw_weights<GGML_TYPE_Q4_K> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_q4_K);
    static __device__ void table(char *) {}
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char *) {
        float d;
        float m;
        mmw_k4(r, 4, 2*c + i/2, d, m);
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = (r.u32(4 + K_SCALE_SIZE + 32*c + 16*(i%2) + 4*l) >> (4*(i/2))) & 0x0F0F0F0Fu;
        }
        return mmw_linear<true>(v, 0.0f, d*mmw_half(r.u16(0)), m*mmw_half(r.u16(2)));
    }
};

template <> struct mmw_weights<GGML_TYPE_Q5_K> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_q5_K);
    static __device__ void table(char *) {}
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char *) {
        constexpr int qh = 4 + K_SCALE_SIZE;
        const int j = 2*c + i/2;
        float d;
        float m;
        mmw_k4(r, 4, j, d, m);
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = ((r.u32(qh + QK_K/8 + 32*c + 16*(i%2) + 4*l) >> (4*(i/2))) & 0x0F0F0F0Fu) |
                (((r.u32(qh + 16*(i%2) + 4*l) >> j) & 0x01010101u) << 4);
        }
        return mmw_linear<true>(v, 0.0f, d*mmw_half(r.u16(0)), m*mmw_half(r.u16(2)));
    }
};

template <> struct mmw_weights<GGML_TYPE_Q6_K> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_q6_K);
    static __device__ void table(char *) {}
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char *) {
        const int plane = 2*(c%2) + i/2;
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = ((r.u32(64*(c/2) + 16*i + 4*l) >> (4*(c%2))) & 0x0F0F0F0Fu) |
                (((r.u32(QK_K/2 + 32*(c/2) + 16*(i%2) + 4*l) >> (2*plane)) & 0x03030303u) << 4);
        }
        return mmw_linear<false>(v, 32.0f, mmw_half(r.u16(size - 2))*(float) (int8_t) r.u8(3*QK_K/4 + 4*c + i), 0.0f);
    }
};

template <> struct mmw_weights<GGML_TYPE_Q2_0> {
    static constexpr int values = 64;
    static constexpr int size   = sizeof(block_q2_0);
    // the 4 values of a byte
    static __device__ void table(char * t) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ((_Float16 *) t)[4*i + j] = (_Float16) (float) (((i >> (2*j)) & 3) - 1);
            }
        }
    }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int, const int i, const char * t) {
        const mmw_u2 * u = (const mmw_u2 *) t;
        const int b = 2 + 4*i;
        return mmw_scaled(mmw_pair(u[r.u8(b)], u[r.u8(b + 1)]), mmw_pair(u[r.u8(b + 2)], u[r.u8(b + 3)]), mmw_half(r.u16(0)));
    }
};

template <> struct mmw_weights<GGML_TYPE_IQ4_NL> {
    static constexpr int values = 64;
    static constexpr int size   = 2*sizeof(block_iq4_nl);
    static __device__ void table(char * t) { mmw_table_iq4(t); }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int, const int i, const char * t) {
        const int b = i/2*sizeof(block_iq4_nl);
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = (r.u32(b + 2 + 4*l) >> (4*(i%2))) & 0x0F0F0F0Fu;
        }
        return mmw_iq4(v, mmw_half(r.u16(b)), t);
    }
};

template <> struct mmw_weights<GGML_TYPE_IQ4_XS> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_iq4_xs);
    static __device__ void table(char * t) { mmw_table_iq4(t); }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char * t) {
        const int j = 2*c + i/2;
        const uint32_t ls = ((r.u8(4 + j/2) >> (4*(j%2))) & 15) | (((r.u16(2) >> (2*j)) & 3) << 4);
        uint32_t v[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            v[l] = (r.u32(8 + 16*j + 4*l) >> (4*(i%2))) & 0x0F0F0F0Fu;
        }
        return mmw_iq4(v, mmw_half(r.u16(0))*((float) ls - 32.0f), t);
    }
};

template <> struct mmw_weights<GGML_TYPE_IQ2_XXS> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_iq2_xxs);
    static __device__ void table(char * t) { mmw_table_grid(t, iq2xxs_grid, 256); }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char * t) {
        const mmw_u4 * g = (const mmw_u4 *) t;
        const int b = 2 + 16*c + i/2*8;
        const int j = i%2;
        const uint32_t a = r.u32(b + 4);
        return mmw_scaled(
            mmw_signed(g[r.u8(b + 2*j)],     mmw_signs7(a, 14*j)),
            mmw_signed(g[r.u8(b + 2*j + 1)], mmw_signs7(a, 14*j + 7)), mmw_half(r.u16(0))*(0.5f + (float) (a >> 28))*0.25f);
    }
};

template <> struct mmw_weights<GGML_TYPE_IQ2_XS> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_iq2_xs);
    static __device__ void table(char * t) { mmw_table_grid(t, iq2xs_grid, 512); }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char * t) {
        const mmw_u4 * g = (const mmw_u4 *) t;
        const uint32_t a = r.u16(2 + 16*c + 4*i);
        const uint32_t b = r.u16(4 + 16*c + 4*i);
        const uint32_t s = r.u8(2 + QK_K/4 + 2*c + i/2) >> (4*(i%2));
        return mmw_scaled(
            mmw_signed(g[a & 511], mmw_signs7(a, 9)),
            mmw_signed(g[b & 511], mmw_signs7(b, 9)), mmw_half(r.u16(0))*(0.5f + (float) (s & 15))*0.25f);
    }
};

template <> struct mmw_weights<GGML_TYPE_IQ2_S> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_iq2_s);
    static __device__ void table(char * t) { mmw_table_grid(t, iq2s_grid, 1024); }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char * t) {
        const mmw_u4 * g = (const mmw_u4 *) t;
        const int b = 2 + 8*c + 2*i;
        const uint32_t h = r.u8(2 + QK_K/4 + 2*c + i/2) >> (4*(i%2));
        const uint32_t s = r.u8(2 + QK_K/4 + QK_K/32 + 2*c + i/2) >> (4*(i%2));
        return mmw_scaled(
            mmw_signed(g[r.u8(b)     | ((h &  3) << 8)], r.u8(b + QK_K/8)),
            mmw_signed(g[r.u8(b + 1) | ((h & 12) << 6)], r.u8(b + QK_K/8 + 1)), mmw_half(r.u16(0))*(0.5f + (float) (s & 15))*0.25f);
    }
};

template <> struct mmw_weights<GGML_TYPE_IQ3_XXS> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_iq3_xxs);
    static __device__ void table(char * t) { mmw_table_grid(t, iq3xxs_grid, 256); }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char * t) {
        const mmw_u2 * g = (const mmw_u2 *) t;
        const int b = 2 + 16*c + 4*i;
        const uint32_t a = r.u32(2 + QK_K/4 + 8*c + i/2*4);
        return mmw_scaled(
            mmw_signed(mmw_pair(g[r.u8(b)],     g[r.u8(b + 1)]), mmw_signs7(a, 14*(i%2))),
            mmw_signed(mmw_pair(g[r.u8(b + 2)], g[r.u8(b + 3)]), mmw_signs7(a, 14*(i%2) + 7)), mmw_half(r.u16(0))*(0.5f + (float) (a >> 28))*0.5f);
    }
};

template <> struct mmw_weights<GGML_TYPE_IQ3_S> {
    static constexpr int values = QK_K;
    static constexpr int size   = sizeof(block_iq3_s);
    static __device__ void table(char * t) { mmw_table_grid(t, iq3s_grid, 512); }
    static __device__ __forceinline__ mmw_h16 get(const mmw_raw<size> & r, const int c, const int i, const char * t) {
        constexpr int qh = 2 + QK_K/4;
        const mmw_u2 * g = (const mmw_u2 *) t;
        const int b = 2 + 16*c + 4*i;
        const int n = qh + QK_K/32 + 8*c + 2*i;
        const uint32_t h = r.u8(qh + 2*c + i/2) >> (4*(i%2));
        const uint32_t s = r.u8(qh + QK_K/32 + QK_K/8 + c) >> (4*(i/2));
        return mmw_scaled(
            mmw_signed(mmw_pair(g[r.u8(b)     | ((h & 1) << 8)], g[r.u8(b + 1) | ((h & 2) << 7)]), r.u8(n)),
            mmw_signed(mmw_pair(g[r.u8(b + 2) | ((h & 4) << 6)], g[r.u8(b + 3) | ((h & 8) << 5)]), r.u8(n + 1)),
            mmw_half(r.u16(0))*(1.0f + 2.0f*(float) (s & 15)));
    }
};
#endif // defined(GGML_USE_HIP) && defined(RDNA3)
