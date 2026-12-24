#include "common-context.cuh"
#include "common-launch.cuh"
#include "internal-ops.cuh"
#include "ggml-backend-impl.h"
#include "top-k-mask.cuh"

#include <algorithm>
#include <chrono>
#include <thread>
#include <type_traits>

#ifdef GGML_USE_HIP
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <condition_variable>
#include <dlfcn.h>
#include <mutex>
#endif // GGML_USE_HIP

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

#define CUDA_SAXPY_BLOCK_SIZE 256

static bool ggml_cuda_env_flag(const char * name, bool def) {
    const char * env = getenv(name);
    return env != nullptr ? atoi(env) != 0 : def;
}

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
// HIP: on RDNA, where a warp has 32 lanes (wave32), without the host calls of a CPU share
#if !defined(GGML_USE_MUSA)
#define GGML_CUDA_INTERNAL_CACHE_OPS

#ifdef GGML_USE_HIP
#define CUDA_CACHE_WARP_MASK 0xffffffffffffffffull // HIP takes the mask of 64 lanes, and uses the part of the warp
#else
#define CUDA_CACHE_WARP_MASK 0xffffffff
#endif // GGML_USE_HIP

#define CUDA_CACHE_BLOCK_SIZE 256
#ifdef GGML_USE_HIP
#define CUDA_CACHE_FILL_BLOCKS 8 // RDNA needs more loads in flight to fill the bus
#else
#define CUDA_CACHE_FILL_BLOCKS 2
#endif // GGML_USE_HIP
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops, the last one for the host calls
#define CUDA_CACHE_MAX_SMEM (32*1024)
#define CUDA_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share

static_assert(CUDA_CACHE_FILL_STREAMS + 2 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

// true if the warps of all the devices have the 32 lanes that the kernels need
static bool cache_ops_supported() {
#ifdef GGML_USE_HIP
    static const bool supported = [] {
        const ggml_cuda_device_info & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            cudaDeviceProp prop;
            if (!GGML_CUDA_CC_IS_RDNA(info.devices[id].cc) || cudaGetDeviceProperties(&prop, id) != cudaSuccess || prop.warpSize != WARP_SIZE) {
                return false;
            }
        }
        return info.device_count > 0;
    }();
    return supported;
#else
    return true;
#endif // GGML_USE_HIP
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    if (!cache_ops_supported()) {
        return false;
    }
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = (unsigned int) __ballot_sync(CUDA_CACHE_WARP_MASK, empty);
    if (m != 0) {
        return __shfl_sync(CUDA_CACHE_WARP_MASK, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(CUDA_CACHE_WARP_MASK, (long long) score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(CUDA_CACHE_WARP_MASK, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(CUDA_CACHE_WARP_MASK, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const int il, const int n_ids, const int n_tokens, const uint32_t share_q, const int n_zero) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;
    __shared__ int n_host; // the misses left to the host are the first ones of s_miss

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
#ifndef GGML_USE_HIP
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
#endif // GGML_USE_HIP
    }

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        // with a share, part of the misses is left to the host once the cache is full, the carry keeps the share right on average
        int n_keep = 0;
        if (carry != nullptr) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
        }
        if (n_keep > 0) {
            // the misses with the lowest CRF, all the misses are used at the same clock
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            for (int i = 1; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j = s_uniq[s_miss[j - 1]];
                    if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
            // each gets one of the n_zero slots after the cached ones that its tokens do not use yet, a miss that gets none is copied
            const int n_used = n_ids/n_tokens;
            uint64_t token_zero[CUDA_CACHE_SHARE_MAX_TOKENS] = { 0 };
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        // the copied misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
        if (carry != nullptr) {
            dst[4*n_ids + i] = host ? e : -1;
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
    }
}

static __device__ __forceinline__ void cache_book_run(const cache_state & st, const int il) {
    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    cache_book_run(st, il);
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != st.n_layer ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > CUDA_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    const ggml_tensor * carry = dst->src[7];
    const int32_t       il    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, il,
        (int) ggml_nelements(ids), (int) ggml_nrows(ids),
        (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4]);
}

// the same missing rows of several tensors in one kernel: each kernel waits for the first bytes over the bus anew
struct cache_fill_banks {
    static constexpr int max = 4;
    int          n;
    const char * host[max];
    char       * dst[max];
    int64_t      row_size[max];
};

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(const int32_t * fills_ptr, const cache_fill_banks banks, const int n) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const int32_t dst_row = fills[k];
        for (int b = 0; b < banks.n; ++b) {
            const int64_t row_size = banks.row_size[b];
            const char * GGML_CUDA_RESTRICT s = banks.host[b] + src_row*row_size;
            char       * GGML_CUDA_RESTRICT d = banks.dst[b]  + dst_row*row_size;

            int64_t n_vec = 0;
            if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
                const int4 * s4 = (const int4 *) s;
                int4       * d4 = (int4 *) d;
                n_vec = row_size/16;
                int64_t i = i0;
                // several loads in flight
                for (; i + 3*di < n_vec; i += 4*di) {
                    const int4 a0 = s4[i + 0*di];
                    const int4 a1 = s4[i + 1*di];
                    const int4 a2 = s4[i + 2*di];
                    const int4 a3 = s4[i + 3*di];
                    d4[i + 0*di] = a0;
                    d4[i + 1*di] = a1;
                    d4[i + 2*di] = a2;
                    d4[i + 3*di] = a3;
                }
                for (; i < n_vec; i += di) {
                    d4[i] = s4[i];
                }
            }
            for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
                d[i] = s[i];
            }
        }
    }
}

// ggml_backend_cuda_gather_rows: the rows of a tensor that a batch reads, from rows of a tensor on the device and from host memory
// two kernels instead of a copy per run of rows: a batch of some hundred tokens needs more than a hundred runs of a tensor
constexpr int GATHER_ROWS_MAX = 960; // the list is a kernel argument, at most 4 KiB with the others
constexpr int GATHER_ROWS_PAD = 512; // MMQ reads past the end of a row: the start of the next row follows it

struct gather_rows_list {
    int     n;
    int16_t dst[GATHER_ROWS_MAX];
    int16_t src[GATHER_ROWS_MAX]; // -1: only the padding of the row before
};

static __global__ void gather_rows(const gather_rows_list list, const char * src, char * dst, const int64_t row_size) {
    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < list.n; ++k) {
        const bool    pad   = list.src[k] < 0;
        const int4  * s     = (const int4 *) (src + (pad ? list.dst[k] : list.src[k])*row_size);
        int4        * d     = (int4 *)       (dst + list.dst[k]*row_size);
        const int64_t n_vec = (pad ? GATHER_ROWS_PAD : row_size)/16;

        int64_t i = i0;
        for (; i + 3*di < n_vec; i += 4*di) {
            const int4 a0 = s[i + 0*di];
            const int4 a1 = s[i + 1*di];
            const int4 a2 = s[i + 2*di];
            const int4 a3 = s[i + 3*di];
            d[i + 0*di] = a0;
            d[i + 1*di] = a1;
            d[i + 2*di] = a2;
            d[i + 3*di] = a3;
        }
        for (; i < n_vec; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// true if the device reads and writes the host memory at its host address
static bool ggml_cuda_internal_host_mapped(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
}

// rows[e]: the row of bank with row e of dst, -1 to read it at host, -2 if it is not needed, -3 if dst has it already
// bank may be nullptr without rows from it
// false if nothing was queued: the caller copies the rows itself
bool ggml_backend_cuda_gather_rows(ggml_backend_t backend, ggml_tensor * dst, const ggml_tensor * bank, const void * host, const int32_t * rows) {
    const int64_t n        = dst->ne[2];
    const int64_t row_size = dst->nb[2];
    if (!ggml_backend_is_cuda(backend) || !cache_ops_supported() || n > GATHER_ROWS_MAX || row_size % 16 != 0 || row_size < GATHER_ROWS_PAD ||
            ((uintptr_t) host | (uintptr_t) dst->data | (bank ? (uintptr_t) bank->data : 0)) % 16 != 0 ||
            (bank && bank->nb[2] != dst->nb[2]) || !ggml_cuda_internal_host_mapped(host)) {
        return false;
    }

    gather_rows_list from_bank = {};
    gather_rows_list from_host = {};
    for (int64_t e = 0; e < n; ++e) {
        gather_rows_list & l = rows[e] >= 0 ? from_bank : from_host;
        if (rows[e] >= 0) {
            if (rows[e] > INT16_MAX) {
                return false;
            }
            l.src[l.n] = (int16_t) rows[e];
        } else if (rows[e] == -1) {
            l.src[l.n] = (int16_t) e;
        } else if (e > 0 && rows[e - 1] >= -1) {
            l.src[l.n] = -1;
        } else {
            continue;
        }
        l.dst[l.n++] = (int16_t) e;
    }

    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    if (from_bank.n > 0) {
        gather_rows<<<128, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>(from_bank, (const char *) bank->data, (char *) dst->data, row_size);
    }
    if (from_host.n > 0) {
        gather_rows<<<CUDA_CACHE_FILL_BLOCKS, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>(from_host, (const char *) host, (char *) dst->data, row_size);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (!cache_ops_supported() || fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    return host == nullptr || ggml_cuda_internal_host_mapped(host);
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

// true if the copies and the book ops run on side streams
// a wait between two streams costs more than these small kernels with the HIP runtime, there they run on the stream of the graph
static bool cache_uses_side_streams() {
#ifdef GGML_USE_HIP
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_CACHE_SIDE_STREAMS", false);
    return enabled;
#else
    return true;
#endif // GGML_USE_HIP
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

static void cache_fill_add_bank(cache_fill_banks & banks, const ggml_tensor * op) {
    const ggml_tensor * rows = op->src[1];
    const char        * host = ggml_cuda_internal_cache_fill_host(op);
    GGML_ASSERT(host != nullptr && banks.n < cache_fill_banks::max);
    banks.host[banks.n]     = host;
    banks.dst[banks.n]      = (char *) rows->data;
    banks.row_size[banks.n] = rows->nb[op->op_params[GGML_INTERNAL_OP_PARAMS + 2]];
    banks.n++;
}

static void cache_fill_launch(const cache_fill_banks & banks, const ggml_tensor * fills, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, stream);
    ggml_cuda_kernel_launch(cache_fill, launch_params, (const int32_t *) fills->data, banks, (int) fills->ne[0]);
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    cache_fill_banks    banks = {};
    cache_fill_add_bank(banks, dst);

    if (!cache_uses_side_streams()) {
        cache_fill_launch(banks, dst, ctx.stream());
        return;
    }

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back(dst);

    // the result is the list, in place
    cache_fill_launch(banks, dst, side);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    if (!cache_uses_side_streams()) {
        const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
        ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
        return;
    }

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// ggml_internal_cache_ahead: the missing experts of a layer are copied over the bus while the device computes the layer before it
//
// The router of the next layer already gives most of its experts when it reads the residual of the layer before (for Qwen3.8-Flash-Next
// two thirds of the misses). Three parts:
//   cache_ask     on the stream of the graph: estimates the experts of a layer and asks for those that are not cached
//   the thread    on the host, while such a graph runs: has the copy engine of the device (SDMA) copy them to a few staging slots
//   cache_take    in place of cache_fill: a missing expert comes from its staging slot, and over the bus if it is not there
// cache_ask, cache_take of the layer before and its ggml_internal_cache_book are the blocks of one kernel, cache_step: what is left to copy over
// the bus keeps the device waiting anyway.
// The estimate learns: an expert that was taken and not named gets a little more the next time, one that was named and not taken a little
// less. That spares a fifth of the copies nobody needs.
// A wrong guess costs time on the bus, never a wrong result: the slots are filled with the experts that the lookup asks for.
// The device and the host talk through a box in host memory, where each word has one side that writes it. The device reads one word per
// expert there: a read takes long while the bus is busy. No side waits for the other without a time limit.
// The copies must not run on the shader cores: a kernel that reads host memory next to the graph slows it down by a fifth, the copy engine by
// a twentieth.
#ifdef GGML_USE_HIP
#define GGML_CUDA_INTERNAL_CACHE_AHEAD

#define CUDA_AHEAD_SLOTS       64   // staging slots, a power of 2
#define CUDA_AHEAD_MAX         24   // experts asked for per layer: two layers fit in the slots
#define CUDA_AHEAD_BLOCKS      64
#define CUDA_AHEAD_FILL_BLOCKS 64   // they copy from the staging slots, the first CUDA_CACHE_FILL_BLOCKS of them over the bus
// each step of a kernel here issues all its loads before it uses the first one: a kernel this small is bound by the latency of the memory
#define CUDA_AHEAD_COPIES      1    // tensors that the copy engine has at a time: a layer that needs the bus waits for no more than these, and more are no faster
#define CUDA_AHEAD_MAX_TOKENS  8
#define CUDA_AHEAD_MAX_STREAMS 4
#define CUDA_AHEAD_MAX_USED    16
#define CUDA_AHEAD_MAX_EMBD    4096
#define CUDA_AHEAD_MAX_EXPERT  1024
#define CUDA_AHEAD_NO_LAYER    0xffffu
#define CUDA_AHEAD_MAX_LAYERS  256
#define CUDA_AHEAD_LEARN       0.01f // of the distance from the mean to the largest logit
#define CUDA_AHEAD_COPY_TICKS   (200*1000LL) // of the 100 MHz clock: the longest wait for a copy that has started
#define CUDA_AHEAD_GRAPH_MS     250          // the longest time that the thread serves a graph

// in host memory that both sides see at once
struct ahead_box {
    // written by the device
    uint32_t head;      // requests made
    uint32_t first;     // the requests before this one are not needed any more
    uint32_t n_fill;    // layers filled
    uint32_t hold;      // a fill copies over the bus: no new copies meanwhile
    uint32_t key[CUDA_AHEAD_SLOTS]; // request r has slot r % CUDA_AHEAD_SLOTS: the layer in the thread's list << 16 | the expert
    // written by the host
    alignas(128) uint32_t state[CUDA_AHEAD_SLOTS]; // 2*r + 1 while request r is copied, 2*r + 2 when it is there
};

// in device memory
struct ahead_scratch {
    uint32_t n_block;   // blocks of cache_ask that are done
    uint32_t n_fill;
    uint32_t head;
    uint32_t first;     // the first request of the last layer that was asked for
    uint32_t key[CUDA_AHEAD_SLOTS]; // of the requests that no fill has looked for yet
    uint32_t req[CUDA_AHEAD_SLOTS];
    uint32_t found;     // the first block of cache_take has written from and want
    uint32_t n_done;    // blocks of cache_take that have read them
    uint32_t may_ask;   // cache_take has read the requests of its layer: cache_ask may add those of the next one
    int32_t  from[CUDA_CACHE_BLOCK_SIZE]; // slot of each expert, -1: host memory
    uint32_t want[CUDA_CACHE_BLOCK_SIZE]; // state of the slot once the expert is there
    float    logits[CUDA_AHEAD_MAX_TOKENS*CUDA_AHEAD_MAX_EXPERT];
    // the experts named for each token of an even and of an odd layer, one bit per token, and the number of tokens
    uint32_t named[2][CUDA_AHEAD_MAX_EXPERT];
    int32_t  n_named[2];
    float    learned[CUDA_AHEAD_MAX_LAYERS][CUDA_AHEAD_MAX_EXPERT]; // added to the logits, in units of the distance from the mean to the largest one
};

static __device__ uint32_t ahead_load(const uint32_t * p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

template <int n_load>
static __device__ __forceinline__ void ahead_copy(char * d, const char * s, const int64_t size, const int64_t i0, const int64_t di) {
    const int4  * s4 = (const int4 *) s;
    int4        * d4 = (int4 *) d;
    const int64_t n  = size/16;
    int64_t i = i0;
    for (; i + (n_load - 1)*di < n; i += n_load*di) {
        int4 a[n_load];
        for (int k = 0; k < n_load; ++k) {
            a[k] = s4[i + k*di];
        }
        for (int k = 0; k < n_load; ++k) {
            d4[i + k*di] = a[k];
        }
    }
    for (; i < n; i += di) {
        d4[i] = s4[i];
    }
}

// v of lane (lane ^ mask) of a warp of 32: __shfl_xor goes through the shared memory, which takes much longer
template <int mask, typename V>
static __device__ __forceinline__ V ahead_shfl(const V v) {
    static_assert(sizeof(V) == 4, "32 bits only");
    uint32_t u;
    memcpy(&u, &v, 4);
    if constexpr (mask == 16) {
        u = __builtin_amdgcn_permlanex16(u, u, 0x76543210, 0xfedcba98, false, false);
    } else {
        u = __builtin_amdgcn_update_dpp(u, u, 0x160 + mask, 0xf, 0xf, false); // row_xmask
    }
    V res;
    memcpy(&res, &u, 4);
    return res;
}

// the sum of v over the warp
static __device__ __forceinline__ float ahead_warp_sum(float v) {
    v += ahead_shfl<16>(v);
    v += ahead_shfl<8>(v);
    v += ahead_shfl<4>(v);
    v += ahead_shfl<2>(v);
    v += ahead_shfl<1>(v);
    return v;
}

// the logits of the router for the mean of the normed streams, then the n_used largest ones of each token
// each block has some of the experts, the last block to end takes them all and makes the requests
struct ahead_ask {
    const float   * x;
    const float   * norm;
    const void    * gate;
    const int32_t * map;
    uint32_t        layer;
    int             n_embd;
    int             n_stream;
    int             n_tokens;
    int             n_expert;
    int             n_used;
    float           eps;
};

// n_own: vectors of 4 elements per thread. One token at a time, and arrays with constant indices only (after unrolling): what does not fit in
// the registers goes to the scratch memory, which makes the kernel several times slower
template <typename T, int n_own>
static __device__ __forceinline__ void cache_ask(const ahead_ask & ask, const int block, ahead_box * box, ahead_scratch * tmp) {
    constexpr int n_warp   = CUDA_CACHE_BLOCK_SIZE/32;
    constexpr int n_burst  = 8;   // experts
    constexpr int n_stream = CUDA_AHEAD_MAX_STREAMS;
    constexpr int n_bin    = 64;
    constexpr int n_cell   = CUDA_AHEAD_MAX_EXPERT/CUDA_CACHE_BLOCK_SIZE;
    constexpr int n_max    = 128; // experts taken, more than that are left out

    using T4 = std::conditional_t<std::is_same_v<T, float>, float4, uint2>;

    __shared__ float part[n_warp][n_burst > n_stream ? n_burst : n_stream];
    __shared__ int   count[n_bin];
    __shared__ int   limit;
    __shared__ int   last;
    __shared__ int   n_sel;
    __shared__ int   sel[n_max];
    __shared__ int   rank[n_max];
    __shared__ int   keep[n_max];

    const int tid      = threadIdx.x;
    const int warp     = tid/32;
    const int lane     = tid%32;
    const int n4       = ask.n_embd/4;
    const int n_expert = ask.n_expert;

    const int per_block = (n_expert + CUDA_AHEAD_BLOCKS - 1)/CUDA_AHEAD_BLOCKS;
    const int e0        = min(block*per_block, n_expert);
    const int e1        = min(e0 + per_block, n_expert);

    for (int t = 0; t < ask.n_tokens && e0 < e1; ++t) {
        // the loads are never conditional: a branch around each would make the kernel wait for it. The elements past the end count as 0
        float4 v[n_stream][n_own];
        float4 m[n_own];
#pragma unroll
        for (int c = 0; c < n_stream; ++c) {
#pragma unroll
            for (int k = 0; k < n_own; ++k) {
                v[c][k] = ((const float4 *) ask.x)[(t*ask.n_stream + min(c, ask.n_stream - 1))*(int64_t) n4 + min(tid + k*CUDA_CACHE_BLOCK_SIZE, n4 - 1)];
            }
        }
        // the scale of each stream, as the RMS norm of the model
#pragma unroll
        for (int c = 0; c < n_stream; ++c) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < n_own; ++k) {
                const float4 f = v[c][k];
                sum += tid + k*CUDA_CACHE_BLOCK_SIZE < n4 ? f.x*f.x + f.y*f.y + f.z*f.z + f.w*f.w : 0.0f;
            }
            sum = ahead_warp_sum(sum);
            if (lane == 0) {
                part[warp][c] = sum;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < n_own; ++k) {
            m[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int c = 0; c < n_stream; ++c) {
            float sum = 0.0f;
#pragma unroll
            for (int p = 0; p < n_warp; ++p) {
                sum += part[p][c];
            }
            const float rms = c < ask.n_stream ? 1.0f/sqrtf(sum/ask.n_embd + ask.eps) : 0.0f;
            float4 w[n_own];
#pragma unroll
            for (int k = 0; k < n_own; ++k) {
                w[k] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            }
            if (ask.norm != nullptr) {
#pragma unroll
                for (int k = 0; k < n_own; ++k) {
                    w[k] = ((const float4 *) ask.norm)[min(c, ask.n_stream - 1)*n4 + min(tid + k*CUDA_CACHE_BLOCK_SIZE, n4 - 1)];
                }
            }
#pragma unroll
            for (int k = 0; k < n_own; ++k) {
                const float scale = tid + k*CUDA_CACHE_BLOCK_SIZE < n4 ? rms : 0.0f;
                m[k].x += v[c][k].x*w[k].x*scale;
                m[k].y += v[c][k].y*w[k].y*scale;
                m[k].z += v[c][k].z*w[k].z*scale;
                m[k].w += v[c][k].w*w[k].w*scale;
            }
        }
        __syncthreads();

        for (int eb = e0; eb < e1; eb += n_burst) {
            T4 g[n_burst][n_own];
#pragma unroll
            for (int b = 0; b < n_burst; ++b) {
#pragma unroll
                for (int k = 0; k < n_own; ++k) {
                    g[b][k] = ((const T4 *) ask.gate)[min(eb + b, e1 - 1)*(int64_t) n4 + min(tid + k*CUDA_CACHE_BLOCK_SIZE, n4 - 1)];
                }
            }
#pragma unroll
            for (int b = 0; b < n_burst; ++b) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < n_own; ++k) {
                    float4 f;
                    if constexpr (std::is_same_v<T, float>) {
                        f = g[b][k];
                    } else { // BF16
                        f = make_float4(__uint_as_float(g[b][k].x << 16), __uint_as_float(g[b][k].x & 0xffff0000u),
                                        __uint_as_float(g[b][k].y << 16), __uint_as_float(g[b][k].y & 0xffff0000u));
                    }
                    sum += f.x*m[k].x + f.y*m[k].y + f.z*m[k].z + f.w*m[k].w;
                }
                sum = ahead_warp_sum(sum);
                if (lane == 0) {
                    part[warp][b] = sum;
                }
            }
            __syncthreads();
            if (tid < n_burst && eb + tid < e1) {
                float sum = 0.0f;
                for (int p = 0; p < n_warp; ++p) {
                    sum += part[p][tid];
                }
                tmp->logits[t*n_expert + eb + tid] = sum;
            }
            __syncthreads();
        }
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __syncthreads();

    if (tid == 0) {
        last = __atomic_fetch_add(&tmp->n_block, 1u, __ATOMIC_ACQ_REL) == CUDA_AHEAD_BLOCKS - 1;
        if (last) {
            __atomic_store_n(&tmp->n_block, 0u, __ATOMIC_RELAXED);
        }
        n_sel = 0;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // the experts above the n_used largest logits of each token, to the width of a bin: the bins go from the mean to the largest logit
    int      best[n_cell]; // the bin of each expert of the thread, the smallest one of all tokens
    float    more[n_cell];
    uint32_t named[n_cell];
#pragma unroll
    for (int k = 0; k < n_cell; ++k) {
        best[k]  = n_bin;
        named[k] = 0;
        more[k]  = tmp->learned[ask.layer][min(tid + k*CUDA_CACHE_BLOCK_SIZE, n_expert - 1)];
    }
    for (int t = 0; t < ask.n_tokens; ++t) {
        float own[n_cell];
        int   bin[n_cell];
#pragma unroll
        for (int k = 0; k < n_cell; ++k) {
            own[k] = tmp->logits[t*n_expert + min(tid + k*CUDA_CACHE_BLOCK_SIZE, n_expert - 1)];
        }
        float top = -INFINITY;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < n_cell; ++k) {
            top  = fmaxf(top, own[k]);
            sum += tid + k*CUDA_CACHE_BLOCK_SIZE < n_expert ? own[k] : 0.0f;
        }
        top = fmaxf(top, ahead_shfl<16>(top));
        top = fmaxf(top, ahead_shfl<8>(top));
        top = fmaxf(top, ahead_shfl<4>(top));
        top = fmaxf(top, ahead_shfl<2>(top));
        top = fmaxf(top, ahead_shfl<1>(top));
        sum = ahead_warp_sum(sum);
        if (lane == 0) {
            part[warp][0] = top;
            part[warp][1] = sum;
        }
        if (tid < n_bin) {
            count[tid] = 0;
        }
        __syncthreads();
        sum = 0.0f;
#pragma unroll
        for (int p = 0; p < n_warp; ++p) {
            top  = fmaxf(top, part[p][0]);
            sum += part[p][1];
        }
        // what was learned may lift an expert above the largest logit
        const float mean  = sum/n_expert;
        const float scale = 1.0f/fmaxf(top - mean, 1e-6f);
        constexpr float z_max = 1.25f;
#pragma unroll
        for (int k = 0; k < n_cell; ++k) {
            const float b = fmaxf(z_max - (own[k] - mean)*scale - more[k], 0.0f)*(n_bin/z_max);
            bin[k] = b < n_bin && tid + k*CUDA_CACHE_BLOCK_SIZE < n_expert ? (int) b : n_bin;
            if (bin[k] < n_bin) {
                atomicAdd(&count[bin[k]], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int b = 0;
            for (int n = count[0]; n < ask.n_used && b < n_bin - 1; ) {
                n += count[++b];
            }
            limit = b;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < n_cell; ++k) {
            best[k]   = bin[k] <= limit ? min(best[k], bin[k]) : best[k];
            named[k] |= bin[k] <= limit ? 1u << t : 0u;
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < n_cell; ++k) {
        if (tid + k*CUDA_CACHE_BLOCK_SIZE < n_expert) {
            tmp->named[ask.layer & 1][tid + k*CUDA_CACHE_BLOCK_SIZE] = named[k];
        }
        if (best[k] < n_bin) {
            const int i = atomicAdd(&n_sel, 1);
            if (i < n_max) {
                sel[i]  = tid + k*CUDA_CACHE_BLOCK_SIZE;
                rank[i] = best[k];
            }
        }
    }
    __syncthreads();

    // those that are not cached
    const int n = min(n_sel, n_max);
    if (tid < n) {
        keep[tid] = ask.map[sel[tid]] < 0;
    }
    if (tid == 0) {
        while (ahead_load(&tmp->may_ask) == 0) {
        }
        __atomic_store_n(&tmp->may_ask, 0u, __ATOMIC_RELAXED);
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    // the largest logits first
    const uint32_t head = tmp->head;
    int n_keep = 0;
    int place  = 0;
    for (int k = 0; k < n; ++k) {
        n_keep += keep[k];
        place  += tid < n && keep[k] && (rank[k] < rank[tid] || (rank[k] == rank[tid] && k < tid));
    }
    if (tid < n && keep[tid] && place < CUDA_AHEAD_MAX) {
        const uint32_t req = head + place;
        const int      s   = req % CUDA_AHEAD_SLOTS;
        // an older request that is still copied to this slot is in front of this one in the queue of the copy engine
        const uint32_t key = ask.layer << 16 | sel[tid];
        box->key[s] = key;
        tmp->key[s] = key;
        tmp->req[s] = req;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __syncthreads();
    if (tid == 0) {
        tmp->n_named[ask.layer & 1] = ask.n_tokens;
        tmp->first = head;
        tmp->head  = head + min(n_keep, CUDA_AHEAD_MAX);
        __atomic_store_n(&box->head, head + min(n_keep, CUDA_AHEAD_MAX), __ATOMIC_RELEASE);
    }
}

// the first block finds the source of each expert for all of them: a copy may end while the kernel starts, and two blocks that see another
// state would each leave a part of the expert to the other
static __device__ __forceinline__ void cache_take(const int32_t * GGML_CUDA_RESTRICT fills, const cache_fill_banks & banks, const int n,
        const uint32_t layer, const bool more, const int block, ahead_box * box, ahead_scratch * tmp, const char * slots, const int64_t slot_size) {
    __shared__ int      from[CUDA_CACHE_BLOCK_SIZE];
    __shared__ uint32_t want[CUDA_CACHE_BLOCK_SIZE];
    __shared__ uint32_t keys[CUDA_AHEAD_SLOTS];
    __shared__ uint32_t reqs[CUDA_AHEAD_SLOTS];
    __shared__ int      ready;
    __shared__ int      n_bus;

    const int tid = threadIdx.x;
    if (block == 0) {
        const uint32_t first = tmp->first;
        if (tid < CUDA_AHEAD_SLOTS) {
            const uint32_t key = tmp->key[tid];
            const uint32_t req = tmp->req[tid];
            // the slots of older requests may be written at any time
            keys[tid] = (int32_t) (req - first) >= 0 ? key : ~0u;
            reqs[tid] = req;
        }
        __syncthreads();
        if (tid < n) {
            int           s_from  = -1;
            uint32_t      s_want  = 0;
            const int32_t src_row = fills[n + tid];
            if (src_row >= 0 && layer != CUDA_AHEAD_NO_LAYER) {
                const uint32_t key = layer << 16 | src_row;
                for (int s = 0; s < CUDA_AHEAD_SLOTS && s_from < 0; ++s) {
                    if (keys[s] == key && ahead_load(&box->state[s]) - 2*reqs[s] - 1 <= 1) { // copied now or there
                        s_from = s;
                        s_want = 2*reqs[s] + 2;
                    }
                }
            }
            tmp->from[tid] = s_from;
            tmp->want[tid] = s_want;
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __syncthreads();
        if (tid == 0) {
            // nobody needs the requests made so far any more
            __atomic_store_n(&box->first, tmp->head, __ATOMIC_RELAXED);
            if (layer != CUDA_AHEAD_NO_LAYER) {
                tmp->n_fill++;
                __atomic_store_n(&box->n_fill, tmp->n_fill, __ATOMIC_RELEASE);
            }
            __atomic_store_n(&tmp->found, 1u, __ATOMIC_RELEASE);
            if (more) {
                __atomic_store_n(&tmp->may_ask, 1u, __ATOMIC_RELEASE);
            }
        }
    }
    // the blocks start in order: the first one runs when another one does
    if (tid == 0) {
        while (ahead_load(&tmp->found) == 0) {
        }
        n_bus = 0;
    }
    __syncthreads();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (tid < n) {
        const int      s_from = tmp->from[tid];
        const uint32_t s_want = tmp->want[tid];
        from[tid] = s_from;
        want[tid] = s_want;
        if (fills[n + tid] >= 0 && s_from < 0) {
            atomicAdd(&n_bus, 1);
        }
    }
    __syncthreads();
    if (tid == 0 && __atomic_fetch_add(&tmp->n_done, 1u, __ATOMIC_ACQ_REL) == CUDA_AHEAD_FILL_BLOCKS - 1) {
        // the last block to read them makes room for the next layer
        tmp->n_done = 0;
        __atomic_store_n(&tmp->found, 0u, __ATOMIC_RELEASE);
    }

    const int64_t i0 = (int64_t) block*blockDim.x + tid;

    const bool bus = block < CUDA_CACHE_FILL_BLOCKS && n_bus > 0;
    if (bus && tid == 0 && block == 0) {
        __atomic_store_n(&box->hold, 1u, __ATOMIC_RELEASE);
    }

    // over the bus first: the copies that have started end meanwhile
    for (int pass = bus ? 0 : 1; pass < 2; ++pass) {
        if (pass == 1 && bus) {
            __syncthreads();
            if (tid == 0 && block == 0) {
                __atomic_store_n(&box->hold, 0u, __ATOMIC_RELEASE);
            }
        }
        for (int k = 0; k < n; ++k) {
            const int32_t src_row = fills[n + k];
            if (src_row < 0 || (from[k] >= 0) != (pass == 1)) {
                continue;
            }
            const char * slot = nullptr;
            if (pass == 1) {
                const int s = from[k];
                if (tid == 0) {
                    const long long t0 = wall_clock64();
                    uint32_t state = ahead_load(&box->state[s]);
                    while (state == want[k] - 1 && wall_clock64() - t0 < CUDA_AHEAD_COPY_TICKS) {
                        state = ahead_load(&box->state[s]);
                    }
                    ready = state == want[k];
                }
                __syncthreads();
                if (ready) {
                    slot = slots + s*slot_size;
                }
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                __syncthreads();
            }
#pragma unroll
            for (int b = 0; b < cache_fill_banks::max; ++b) {
                if (b >= banks.n) {
                    break;
                }
                const int64_t size = banks.row_size[b];
                char * d = banks.dst[b] + fills[k]*size;
                ahead_copy<4>(d, slot != nullptr ? slot : banks.host[b] + src_row*size, size, i0, pass == 0 ? CUDA_CACHE_FILL_BLOCKS*CUDA_CACHE_BLOCK_SIZE : CUDA_AHEAD_FILL_BLOCKS*CUDA_CACHE_BLOCK_SIZE);
                slot = slot != nullptr ? slot + size : nullptr;
            }
        }
    }
}

// ids: the experts that the n_tokens tokens of the layer took
static __device__ __forceinline__ void cache_learn(const int32_t * GGML_CUDA_RESTRICT ids, const int n_used, const int n_tokens, const int n_expert,
        const uint32_t layer, ahead_scratch * tmp) {
    __shared__ uint32_t taken[CUDA_AHEAD_MAX_EXPERT];

    const int tid = threadIdx.x;
    for (int e = tid; e < n_expert; e += blockDim.x) {
        taken[e] = 0;
    }
    __syncthreads();
    if (tmp->n_named[layer & 1] != n_tokens) {
        return; // the last layer may have only the tokens with an output
    }
    for (int i = tid; i < n_used*n_tokens; i += blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < n_expert) {
            atomicOr(&taken[e], 1u << (i/n_used));
        }
    }
    __syncthreads();
    for (int e = tid; e < n_expert; e += blockDim.x) {
        const uint32_t named = tmp->named[layer & 1][e];
        const int      d     = __popc(taken[e] & ~named) - __popc(named & ~taken[e]);
        if (d != 0) {
            tmp->learned[layer][e] = fminf(fmaxf(tmp->learned[layer][e] + CUDA_AHEAD_LEARN*d, -0.5f), 0.5f);
        }
    }
}

// the copies for a layer, then the requests for the next one and the book op of the layer (il < 0: none) in blocks of their own
template <typename T, int n_own>
static __global__ void cache_step(const int32_t * fills, const cache_fill_banks banks, const int n, const uint32_t layer, const ahead_ask ask,
        const int32_t * ids, const int n_tokens, const int n_expert, const cache_state st, const int il, ahead_box * box, ahead_scratch * tmp, const char * slots, const int64_t slot_size) {
    const int block = blockIdx.x;
    if (block < CUDA_AHEAD_FILL_BLOCKS) {
        cache_take(fills, banks, n, layer, n_own > 0, block, box, tmp, slots, slot_size);
    } else if (block == CUDA_AHEAD_FILL_BLOCKS) {
        if (il >= 0) {
            cache_book_run(st, il);
        }
    } else if (block == CUDA_AHEAD_FILL_BLOCKS + 1) {
        if (layer != CUDA_AHEAD_NO_LAYER) {
            cache_learn(ids, n/n_tokens, n_tokens, n_expert, layer, tmp);
        }
    } else if constexpr (n_own > 0) {
        cache_ask<T, n_own>(ask, block - CUDA_AHEAD_FILL_BLOCKS - 2, box, tmp);
    }
}

static inline void host_call_relax();

// the thread of a backend context that has the missing experts copied while a graph runs
// it takes a CPU while the graphs with such copies follow each other, and sleeps otherwise
struct ggml_cuda_internal_ahead {
    // the HSA runtime below HIP: a copy of HIP takes much longer to submit, and its end is not seen without a call
    decltype(&hsa_amd_pointer_info)      pointer_info  = nullptr;
    decltype(&hsa_amd_memory_async_copy_on_engine) async_copy = nullptr;
    decltype(&hsa_amd_memory_copy_engine_status) engine_status = nullptr;
    decltype(&hsa_signal_create)         signal_create  = nullptr;
    decltype(&hsa_signal_destroy)        signal_destroy = nullptr;
    decltype(&hsa_signal_load_scacquire) signal_load    = nullptr;
    decltype(&hsa_signal_store_relaxed)  signal_store   = nullptr;

    ahead_box     * box       = nullptr;
    ahead_scratch * tmp       = nullptr;
    char                * slots     = nullptr;
    int64_t               slot_size = 0;
    hsa_agent_t           gpu = {};
    hsa_agent_t           cpu = {};
    hsa_signal_t          signals[CUDA_AHEAD_COPIES] = {};
    int                   n_signals = 0;
    hsa_amd_sdma_engine_id_t engine = {}; // the runtime uses the first one for its own copies: next to it, the copies here took several times longer

    std::vector<std::pair<const char *, uint32_t>> open; // layers asked for and not filled yet by the graph that is being launched: see layer_of
    const ggml_tensor * ask = nullptr;                   // the op that the next launch takes along
    cache_fill_banks    ask_banks = {};
    int                 n_expert  = 0;

    std::mutex                    mutex;
    std::condition_variable       cv;
    std::vector<cache_fill_banks> layers;           // under the mutex
    std::atomic<uint32_t>         n_fill{0};        // layers with such copies in all the graphs so far
    std::atomic<bool>             stop{false};
    std::thread                   thread;

    // false: the experts are then copied when they are needed
    bool init(int64_t size) {
        void * lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (lib == nullptr) {
            return false;
        }
        const auto get = [&](auto & fn, const char * name) {
            fn = (std::decay_t<decltype(fn)>) dlsym(lib, name);
            return fn != nullptr;
        };
        if (!get(pointer_info, "hsa_amd_pointer_info") || !get(async_copy, "hsa_amd_memory_async_copy_on_engine") || !get(engine_status, "hsa_amd_memory_copy_engine_status") || !get(signal_create, "hsa_signal_create") ||
                !get(signal_destroy, "hsa_signal_destroy") || !get(signal_load, "hsa_signal_load_scacquire") || !get(signal_store, "hsa_signal_store_relaxed")) {
            return false;
        }
        slot_size = size;
        if (hipHostMalloc((void **) &box, sizeof(*box), hipHostMallocCoherent) != hipSuccess || cudaMalloc(&tmp, sizeof(*tmp)) != cudaSuccess ||
                cudaMalloc(&slots, slot_size*CUDA_AHEAD_SLOTS) != cudaSuccess || !agent_of(box, cpu) || !agent_of(slots, gpu)) {
            return false;
        }
        uint32_t engines = 0;
        engine_status(gpu, cpu, &engines);
        if (engines == 0) {
            return false;
        }
        engine = (hsa_amd_sdma_engine_id_t) (1u << (31 - __builtin_clz(engines)));
        for (; n_signals < CUDA_AHEAD_COPIES; ++n_signals) {
            if (signal_create(0, 0, nullptr, &signals[n_signals]) != HSA_STATUS_SUCCESS) {
                return false;
            }
        }
        memset((void *) box, 0, sizeof(*box));
        CUDA_CHECK(cudaMemset(tmp, 0, sizeof(*tmp)));
        CUDA_CHECK(cudaMemset(tmp->key, 0xff, sizeof(tmp->key)));
        CUDA_CHECK(cudaDeviceSynchronize());
        thread = std::thread([this] { run(); });
        return true;
    }

    bool agent_of(const void * ptr, hsa_agent_t & agent) const {
        hsa_amd_pointer_info_t info = {};
        info.size = sizeof(info);
        if (pointer_info(ptr, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS || info.type == HSA_EXT_POINTER_TYPE_UNKNOWN) {
            return false;
        }
        agent = info.agentOwner;
        return true;
    }

    // the number of a layer in the requests, by the host address of its experts. The layers of a graph are numbered in their order
    uint32_t layer_of(const cache_fill_banks & banks) {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t i = 0; i < layers.size(); ++i) {
            if (memcmp(layers[i].host, banks.host, sizeof(banks.host)) == 0) {
                return (uint32_t) i;
            }
        }
        layers.push_back(banks);
        return (uint32_t) layers.size() - 1;
    }

    // before a graph with n layers that are asked for ahead is launched
    void begin(int n) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            n_fill += n;
        }
        cv.notify_one();
    }

    void run() {
        using clock = std::chrono::steady_clock;
        std::vector<cache_fill_banks> known; // a copy of layers
        uint32_t next    = 0; // the next request
        uint32_t n_start = 0; // copies started and ended
        uint32_t n_end   = 0;
        uint32_t reqs[CUDA_AHEAD_COPIES] = {};
        bool     last[CUDA_AHEAD_COPIES] = {}; // the last tensor of its request
        uint32_t cur   = 0;                    // the request that is being copied, from tensor i_bank on
        int      i_bank = -1;
        uint32_t key   = 0;
        char   * dst   = nullptr;

        const auto busy = [&] { return (int32_t) (n_fill.load() - __atomic_load_n(&box->n_fill, __ATOMIC_ACQUIRE)) > 0; };

        uint32_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop.load() || n_fill.load() != seen; });
                seen  = n_fill.load();
                known = layers;
            }
            if (stop.load()) {
                return;
            }
            auto t0 = clock::now();
            for (int64_t i = 1; n_end != n_start || i_bank >= 0 || busy(); ++i) {
                if (n_end != n_start && signal_load(signals[n_end % CUDA_AHEAD_COPIES]) <= 0) {
                    const uint32_t req = reqs[n_end % CUDA_AHEAD_COPIES];
                    if (last[n_end % CUDA_AHEAD_COPIES]) {
                        __atomic_store_n(&box->state[req % CUDA_AHEAD_SLOTS], 2*req + 2, __ATOMIC_RELEASE);
                    }
                    n_end++;
                    continue;
                }
                if (n_start - n_end < CUDA_AHEAD_COPIES && __atomic_load_n(&box->hold, __ATOMIC_ACQUIRE) == 0 &&
                        (i_bank >= 0 || next != __atomic_load_n(&box->head, __ATOMIC_ACQUIRE))) {
                    if (i_bank < 0) {
                        cur = next++;
                        if ((int32_t) (cur - __atomic_load_n(&box->first, __ATOMIC_ACQUIRE)) < 0) {
                            continue;
                        }
                        const int s = cur % CUDA_AHEAD_SLOTS;
                        key    = __atomic_load_n(&box->key[s], __ATOMIC_ACQUIRE);
                        dst    = slots + s*slot_size;
                        i_bank = 0;
                        if (key >> 16 >= known.size()) {
                            std::lock_guard<std::mutex> lock(mutex);
                            known = layers;
                        }
                        __atomic_store_n(&box->state[s], 2*cur + 1, __ATOMIC_RELEASE);
                    }
                    const cache_fill_banks & banks = known[key >> 16];
                    const int     i_sig = n_start % CUDA_AHEAD_COPIES;
                    const int64_t size  = banks.row_size[i_bank];
                    signal_store(signals[i_sig], 1);
                    if (async_copy(dst, gpu, banks.host[i_bank] + (key & 0xffff)*size, cpu, size, 0, nullptr, signals[i_sig], engine, true) != HSA_STATUS_SUCCESS) {
                        GGML_LOG_ERROR("%s: a copy could not be started\n", __func__);
                        signal_store(signals[i_sig], 0);
                        return; // cache_take copies the expert itself after its time limit
                    }
                    dst        += size;
                    reqs[i_sig] = cur;
                    last[i_sig] = ++i_bank == banks.n;
                    i_bank      = last[i_sig] ? -1 : i_bank;
                    n_start++;
                    continue;
                }
                host_call_relax();
                if (i % 1024 == 0) {
                    if (n_fill.load() != seen) {
                        seen = n_fill.load();
                        t0   = clock::now();
                    }
                    if (stop.load() || clock::now() - t0 > std::chrono::milliseconds(CUDA_AHEAD_GRAPH_MS)) {
                        break;
                    }
                }
            }
        }
    }

    ~ggml_cuda_internal_ahead() {
        if (thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            cv.notify_one();
            thread.join();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int i = 0; i < n_signals; ++i) {
            while (signal_load(signals[i]) > 0) {
                std::this_thread::yield();
            }
            signal_destroy(signals[i]);
        }
        if (slots != nullptr) {
            CUDA_CHECK(cudaFree(slots));
        }
        if (tmp != nullptr) {
            CUDA_CHECK(cudaFree(tmp));
        }
        if (box != nullptr) {
            CUDA_CHECK(cudaFreeHost(box));
        }
    }
};

// args: x F32 [n_embd, n_stream, n_tokens]: the residual, the router [n_embd, n_expert], map I32, and optional weights F32 [n_embd, n_stream] of
//       the norm of the streams
// params: layer, experts used per token, eps of the norm
// the result is not used. The experts are those of the first ggml_internal_cache_fill nodes after the next lookup of that layer in the graph
static bool ggml_cuda_internal_cache_ahead_supported(const ggml_tensor * op) {
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * gate = op->src[1];
    const ggml_tensor * map  = op->src[2];
    const ggml_tensor * norm = op->src[3];
    const int32_t       il   = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t       n    = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];

    return cache_ops_supported() && !cache_uses_side_streams() && x != nullptr && gate != nullptr && map != nullptr &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] <= CUDA_AHEAD_MAX_EMBD && x->ne[0] % 4 == 0 && x->ne[1] <= CUDA_AHEAD_MAX_STREAMS &&
        x->ne[2] <= CUDA_AHEAD_MAX_TOKENS && x->ne[3] == 1 &&
        (gate->type == GGML_TYPE_BF16 || gate->type == GGML_TYPE_F32) && ggml_is_contiguous(gate) && gate->ne[0] == x->ne[0] &&
        gate->ne[1] <= CUDA_AHEAD_MAX_EXPERT && ggml_nrows(gate) == gate->ne[1] &&
        map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && map->ne[0] == gate->ne[1] && il >= 0 && il < map->ne[1] &&
        n > 0 && n <= CUDA_AHEAD_MAX_USED && n <= gate->ne[1] &&
        (norm == nullptr || (norm->type == GGML_TYPE_F32 && ggml_is_contiguous(norm) && norm->ne[0] == x->ne[0] && norm->ne[1] == x->ne[1]));
}

static bool cache_is_op(const ggml_tensor * node, const char * name) {
    const char * id = node->op == GGML_OP_CUSTOM ? ggml_internal_op_id(node) : nullptr;
    return id != nullptr && strcmp(id, name) == 0;
}

// the experts that the op at node i asks for, none if the graph does not copy them as one
static cache_fill_banks cache_ahead_banks(const ggml_cgraph * cgraph, const int i) {
    cache_fill_banks banks = {};
    const ggml_tensor * op = cgraph->nodes[i];
    int j = i + 1;
    while (j < cgraph->n_nodes && !(cache_is_op(cgraph->nodes[j], "ggml_internal_cache_assign") && cgraph->nodes[j]->src[1] == op->src[2] &&
            cgraph->nodes[j]->op_params[GGML_INTERNAL_OP_PARAMS] == op->op_params[GGML_INTERNAL_OP_PARAMS])) {
        ++j;
    }
    for (++j; j < cgraph->n_nodes && banks.n < cache_fill_banks::max; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (!cache_is_fill(node)) {
            break;
        }
        cache_fill_add_bank(banks, node);
        if (((uintptr_t) banks.host[banks.n - 1] | (uintptr_t) banks.dst[banks.n - 1] | banks.row_size[banks.n - 1]) & 15) {
            return {};
        }
    }
    return banks;
}

// the copies of a layer (none of them asked for ahead: CUDA_AHEAD_NO_LAYER), with the book op of the layer and the requests for the next one, if any
static void cache_step_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * fills, const cache_fill_banks & banks, const uint32_t layer,
        const ggml_tensor * book) {
    ggml_cuda_internal_ahead & ahead = *ctx.internal_async->ahead;
    const ggml_tensor * ids = fills->src[0]->src[0]; // of the lookup
    if (ahead.ask != nullptr) {
        ahead.n_expert = (int) ahead.ask->src[1]->ne[1];
    }

    cache_state st = {};
    int         il = -1;
    if (book != nullptr) {
        st = cache_state_init(book, nullptr, book, book->src[2], book->src[3], book->src[4], book->src[5]);
        il = book->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    }

    ahead_ask ask = {};
    const auto run = [&](auto type, auto n_own) {
        constexpr int n_ask = decltype(n_own)::value > 0 ? CUDA_AHEAD_BLOCKS : 0;
        const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_AHEAD_FILL_BLOCKS + 2 + n_ask), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
        ggml_cuda_kernel_launch((cache_step<decltype(type), decltype(n_own)::value>), launch_params,
            (const int32_t *) fills->data, banks, (int) fills->ne[0], layer, ask,
            (const int32_t *) ids->data, (int) ggml_nrows(ids), ahead.n_expert, st, il, ahead.box, ahead.tmp, (const char *) ahead.slots, ahead.slot_size);
    };

    const ggml_tensor * op = ahead.ask;
    if (op == nullptr) {
        run(uint16_t(0), std::integral_constant<int, 0>{});
        return;
    }
    ahead.ask = nullptr;

    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * gate = op->src[1];
    ask.x        = (const float *) x->data;
    ask.norm     = op->src[3] != nullptr ? (const float *) op->src[3]->data : nullptr;
    ask.gate     = gate->data;
    ask.map      = (const int32_t *) op->src[2]->data + op->op_params[GGML_INTERNAL_OP_PARAMS]*op->src[2]->ne[0];
    ask.layer    = ahead.layer_of(ahead.ask_banks);
    ask.n_embd   = (int) x->ne[0];
    ask.n_stream = (int) x->ne[1];
    ask.n_tokens = (int) x->ne[2];
    ask.n_expert = (int) gate->ne[1];
    ask.n_used   = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    memcpy(&ask.eps, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(ask.eps));
    ahead.open.emplace_back(ahead.ask_banks.host[0], ask.layer);

    const auto run_ask = [&](auto type) {
        if (x->ne[0] <= 3*4*CUDA_CACHE_BLOCK_SIZE) {
            run(type, std::integral_constant<int, 3>{});
        } else {
            run(type, std::integral_constant<int, 4>{});
        }
    };
    if (gate->type == GGML_TYPE_F32) {
        run_ask(float(0));
    } else {
        run_ask(uint16_t(0));
    }
}
#endif // GGML_USE_HIP

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}

// a function of the host called from within the graph, e.g. to compute part of a layer on the CPU while the device computes the rest
//
// ggml_internal_host_call: copy tensors to host memory and call a function of the host
// args: cond I32, then up to 3 more tensors of any type
// params: address of the host memory (int64), of the function void (*)(void *) (int64) and of its argument (int64)
// the host memory gets the number of elements >= 0 of cond (int32) and, if it is not 0, the args from byte 64 on, one after the other,
// each padded to 64 bytes. Then the function is called, in any case
// result: I32 [1], that number
// the copy and the call run on a side stream next to the nodes after the op, until a node takes the result
// the function is called by the thread that queues the graph or waits for the backend, which has the threads of the application to compute:
// the stream waits for it on a thread of the CUDA runtime. If no thread comes in time, e.g. because it waits for the device
// in some other way, that thread calls the function
// the thread of the runtime spins while it waits: an application is slowed down by it when its own threads or other programs
// use all the CPUs
#define CUDA_HOST_CALL_MAX_ARGS 4
#define CUDA_HOST_CALL_ARGS 64
#define CUDA_HOST_CALL_TIMEOUT_MS 100

struct host_call_args {
    const char * data[CUDA_HOST_CALL_MAX_ARGS];
    int64_t      size[CUDA_HOST_CALL_MAX_ARGS];
    int          n;
};

// one block, the arguments are small
static __global__ void host_call_store(const host_call_args args, char * host_ptr, int32_t * dst_ptr) {
    char    * GGML_CUDA_RESTRICT host = host_ptr;
    int32_t * GGML_CUDA_RESTRICT dst  = dst_ptr;

    __shared__ int count;
    if (threadIdx.x == 0) {
        count = 0;
    }
    __syncthreads();

    const int32_t * cond = (const int32_t *) args.data[0];
    int n = 0;
    for (int64_t i = threadIdx.x; i < args.size[0]/4; i += blockDim.x) {
        n += cond[i] >= 0;
    }
    if (n > 0) {
        atomicAdd(&count, n);
    }
    __syncthreads();

    if (count > 0) {
        int64_t offset = CUDA_HOST_CALL_ARGS;
        for (int a = 0; a < args.n; ++a) {
            const char * s = args.data[a];
            char       * d = host + offset;
            if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/16; i += blockDim.x) {
                    ((int4 *) d)[i] = ((const int4 *) s)[i];
                }
            } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/4; i += blockDim.x) {
                    ((int32_t *) d)[i] = ((const int32_t *) s)[i];
                }
            } else {
                for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                    d[i] = s[i];
                }
            }
            offset += (args.size[a] + 63) & ~(int64_t) 63;
        }
    }

    if (threadIdx.x == 0) {
        dst[0]            = count;
        *(int32_t *) host = count;
    }

    // the host reads the memory after the kernel
    __threadfence_system();
}

static void host_call_run(ggml_cuda_internal_async::host_request * req) {
    req->fn(req->user);
    req->n_served.fetch_add(1);
}

// call the function of the host call that waits for it, if any
static void host_call_serve(ggml_cuda_internal_async & as) {
    ggml_cuda_internal_async::host_request * req = as.pending.exchange(nullptr);
    if (req != nullptr) {
        host_call_run(req);
    }
}

// one step of a wait without a system call
static inline void host_call_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#endif
}

// on a thread of the CUDA runtime, one call at a time: they are on one stream
static void CUDART_CB host_call_gate(void * data) {
    ggml_cuda_internal_async::host_request * req = (ggml_cuda_internal_async::host_request *) data;

    const int64_t n = req->n_served.load();
    req->as->pending.store(req);

    // the wait yields only now and then: a loop of yields is a loop of system calls, and those slow down the thread that computes
    // on the other logical CPU of the core
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 1; req->n_served.load() == n; ++i) {
        if (i % 1024 != 0) {
            host_call_relax();
            continue;
        }
        std::this_thread::yield();
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(CUDA_HOST_CALL_TIMEOUT_MS)) {
            ggml_cuda_internal_async::host_request * expected = req;
            if (req->as->pending.compare_exchange_strong(expected, nullptr)) {
                host_call_run(req);
            }
        }
    }
}

static void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

static bool ggml_cuda_internal_host_call_supported(const ggml_tensor * op) {
#ifdef GGML_USE_HIP
    // TODO: not tried, the HIP runtime may run other work of the process on the thread that would wait for the host function
    GGML_UNUSED(op);
    return false;
#endif // GGML_USE_HIP
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        if (!ggml_is_contiguous(op->src[n_args])) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > CUDA_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host) && ggml_cuda_internal_address(op, 1) != nullptr);
}

static void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    host_call_args args = {};
    while (args.n < CUDA_HOST_CALL_MAX_ARGS && dst->src[args.n] != nullptr) {
        args.data[args.n] = (const char *) dst->src[args.n]->data;
        args.size[args.n] = ggml_nbytes(dst->src[args.n]);
        args.n++;
    }
    char * host = (char *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    // the request of the call, also for the graphs that capture it
    void (*fn)(void *) = (void (*)(void *)) ggml_cuda_internal_address(dst, 1);
    void * user        = ggml_cuda_internal_address(dst, 2);
    ggml_cuda_internal_async::host_request * req = nullptr;
    for (const auto & r : as.requests) {
        if (r->fn == fn && r->user == user) {
            req = r.get();
        }
    }
    if (req == nullptr) {
        as.requests.push_back(std::make_unique<ggml_cuda_internal_async::host_request>());
        req = as.requests.back().get();
        req->as   = &as;
        req->fn   = fn;
        req->user = user;
    }

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS + 1);
    cache_stream_wait(as, side, ctx.stream());

    // without a capture, the function is called before the call joins
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    int64_t n_served = -1;
    if (capture == cudaStreamCaptureStatusNone) {
        n_served = req->n_served.load() + 1;
        for (const auto & w : as.waits) {
            n_served += w.first == req && w.second >= 0;
        }
    }
    as.calls.push_back(dst);
    as.waits.emplace_back(req, n_served);

    // a plain launch: the kernel must not start before the function of the call before it has returned
    host_call_store<<<1, CUDA_CACHE_BLOCK_SIZE, 0, side>>>(args, host, (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());

    // a node that writes to the arguments waits for the copy, not for the function
    if (as.event_call == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_call, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event_call, side));

#if CUDART_VERSION >= 13040
    // cudaLaunchHostFunc_v2 needs a CUDA 13.1 driver (cuLaunchHostFunc_v13010), and the driver can be older than the toolkit
    if (ggml_cuda_info().driver_version >= 13010) {
        // the runtime spins while it waits for the copy, the function starts a few us earlier than with cudaLaunchHostFunc
        CUDA_CHECK(cudaLaunchHostFunc_v2(side, host_call_gate, req, cudaHostTaskSpinWait));
        return;
    }
#endif // CUDART_VERSION >= 13040
    CUDA_CHECK(cudaLaunchHostFunc(side, host_call_gate, req));
}

// grid: [rows, chunks of a row]
template <bool vec4>
static __global__ void host_add(const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t k = blockIdx.x;
    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;

    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    // 4 elements per load: the reads of the host memory are bound by their latency
    if (vec4) {
        if (i < ne0/4) {
            const int64_t j = k*(ne0/4) + i;
            const float4  a = ((const float4 *) dst)[j];
            const float4  b = ((const float4 *) host)[j];
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else if (i < ne0) {
        dst[k*ne0 + i] += host[k*ne0 + i];
    }
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
// args: x F32, the result of the call, optional rows I32 with one element per row of x: the host memory has the rows with an element >= 0
//       more args are not read: with the arguments of the call here, the graph keeps them until the function has returned
// params: address of the host memory (int64), which has the layout of x
// the rows are added after the function returned, and only if the result of the call is not 0
static bool ggml_cuda_internal_host_add_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x)))) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    const bool    vec4 = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n    = vec4 ? dst->ne[0]/4 : dst->ne[0];

    const dim3 grid(ggml_nrows(dst), (n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(host_add<true>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    } else {
        ggml_cuda_kernel_launch(host_add<false>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    }
}

// true if the node takes the result of an open host call, also through views
static bool host_reads_call(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.calls.begin(), as.calls.end(), src) != as.calls.end()) {
                return true;
            }
        }
    }
    return false;
}
#endif // !defined(GGML_USE_MUSA)

#ifndef GGML_CUDA_INTERNAL_CACHE_AHEAD
struct ggml_cuda_internal_ahead {};
#endif

ggml_cuda_internal_async::ggml_cuda_internal_async() = default;

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    if (event_call != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_call));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty() || !ctx.internal_async->calls.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // the thread that queues the graph calls the functions of its host calls
    host_call_serve(as);

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }

    // a node that takes the result of an open host call waits for its function
    // a node that writes to the arguments of an open call waits for their copy to the host
    if (!as.calls.empty()) {
        if (node == nullptr || host_reads_call(as, node)) {
            cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS + 1]);

            // the functions are called before the nodes after this one: such a node may wait for the stream (e.g. a MUL_MAT_ID that reads
            // its ids on the host), and the function of a call that the stream waits for would not be called then
            for (const auto & w : as.waits) {
                while (w.first->n_served.load() < w.second) {
                    host_call_serve(as);
                }
            }
            as.calls.clear();
            as.waits.clear();
        } else {
            bool wait = false;
            for (const ggml_tensor * call : as.calls) {
                for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
                    wait = wait || cache_overlap(node, call->src[j]);
                }
            }
            if (wait) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.event_call, 0));
            }
        }
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

// copies in a row with the same list, each takes the result of the one before: returns the number of nodes to skip
int ggml_cuda_internal_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
#ifdef GGML_CUDA_INTERNAL_CACHE_AHEAD
    if (ctx.internal_async->ahead && cache_is_op(cgraph->nodes[i], "ggml_internal_cache_ahead")) {
        const cache_fill_banks banks = cache_ahead_banks(cgraph, i);
        if (banks.n > 1 && ctx.internal_async->ahead->layer_of(banks) < CUDA_AHEAD_MAX_LAYERS) {
            // the next copies take it along: x is still there, the layer adds its output to it
            ctx.internal_async->ahead->ask       = cgraph->nodes[i];
            ctx.internal_async->ahead->ask_banks = banks;
        }
        return 0; // the node itself does nothing
    }
#endif // GGML_CUDA_INTERNAL_CACHE_AHEAD
    if (cache_uses_side_streams() || !cache_is_fill(cgraph->nodes[i])) {
        return 0;
    }
    cache_fill_banks banks = {};
    cache_fill_add_bank(banks, cgraph->nodes[i]);
    int last = i;
    for (int j = i + 1; j < cgraph->n_nodes && banks.n < cache_fill_banks::max; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (!cache_is_fill(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || node->data != cgraph->nodes[i]->data ||
                node->ne[0] != cgraph->nodes[i]->ne[0]) {
            break;
        }
        cache_fill_add_bank(banks, node);
        last = j;
    }
    if (last == i) {
        return 0;
    }
#ifdef GGML_CUDA_INTERNAL_CACHE_AHEAD
    if (ggml_cuda_internal_ahead * ahead = ctx.internal_async->ahead.get()) {
        const auto open  = std::find_if(ahead->open.begin(), ahead->open.end(), [&](const auto & o) { return o.first == banks.host[0]; });
        const bool asked = open != ahead->open.end();
        if (asked || ahead->ask != nullptr) {
            const uint32_t layer = asked ? open->second : CUDA_AHEAD_NO_LAYER;
            if (asked) {
                ahead->open.erase(open);
            }
            const ggml_tensor * book = nullptr;
            for (int j = last + 1; j < cgraph->n_nodes; ++j) {
                if (cache_is_op(cgraph->nodes[j], "ggml_internal_cache_book") && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                    book = cgraph->nodes[j];
                    last = j;
                }
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                    break;
                }
            }
            cache_step_launch(ctx, cgraph->nodes[i], banks, layer, book);
            return last - i;
        }
    }
#endif // GGML_CUDA_INTERNAL_CACHE_AHEAD
    cache_fill_launch(banks, cgraph->nodes[i], ctx.stream());
    return last - i;
#else
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
#endif
}

void ggml_cuda_internal_ahead_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
#ifdef GGML_CUDA_INTERNAL_CACHE_AHEAD
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.ahead_off) {
        return;
    }

    int     n_ahead   = 0;
    int64_t slot_size = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!cache_is_op(cgraph->nodes[i], "ggml_internal_cache_ahead")) {
            continue;
        }
        const cache_fill_banks banks = cache_ahead_banks(cgraph, i);
        if (banks.n > 1) {
            n_ahead++;
            int64_t size = 0;
            for (int b = 0; b < banks.n; ++b) {
                size += banks.row_size[b];
            }
            slot_size = std::max(slot_size, size);
        }
    }
    if (n_ahead == 0) {
        return;
    }

    if (as.ahead == nullptr) {
        as.ahead = std::make_unique<ggml_cuda_internal_ahead>();
        if (!as.ahead->init(GGML_PAD(slot_size, 256))) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: the experts of the next layer cannot be copied ahead on this device\n", __func__);
            as.ahead.reset();
            as.ahead_off = true;
            return;
        }
    }
    GGML_ASSERT(slot_size <= as.ahead->slot_size);
    as.ahead->open.clear();
    as.ahead->ask = nullptr;
    as.ahead->begin(n_ahead);
#else
    GGML_UNUSED_VARS(ctx, cgraph);
#endif // GGML_CUDA_INTERNAL_CACHE_AHEAD
}

void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.requests.empty()) {
        return;
    }
    while (cudaStreamQuery(ctx.stream()) == cudaErrorNotReady) {
        host_call_serve(as);
    }
    (void) cudaGetLastError(); // not ready is no error
#else
    GGML_UNUSED(ctx);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node) || host_reads_call(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

#ifdef GGML_CUDA_INTERNAL_CACHE_AHEAD
// the work is in ggml_cuda_internal_try_fuse, which has the graph
static void ggml_cuda_internal_cache_ahead_noop(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
}
#endif // GGML_CUDA_INTERNAL_CACHE_AHEAD

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_top_k_rows",   ggml_cuda_internal_top_k_rows_supported,   ggml_cuda_op_top_k_rows         },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_cache_assign", ggml_cuda_internal_cache_assign_supported, ggml_cuda_internal_cache_assign },
    { "ggml_internal_cache_book",   ggml_cuda_internal_cache_book_supported,   ggml_cuda_internal_cache_book   },
    { "ggml_internal_cache_fill",   ggml_cuda_internal_cache_fill_supported,   ggml_cuda_internal_cache_fill   },
#ifdef GGML_CUDA_INTERNAL_CACHE_AHEAD
    { "ggml_internal_cache_ahead",  ggml_cuda_internal_cache_ahead_supported,  ggml_cuda_internal_cache_ahead_noop },
#endif
    { "ggml_internal_host_call",    ggml_cuda_internal_host_call_supported,    ggml_cuda_internal_host_call    },
    { "ggml_internal_host_add",     ggml_cuda_internal_host_add_supported,     ggml_cuda_internal_host_add     },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
