#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

// Per-context intra-graph Q8_1 quantized activation cache.
// Eliminates redundant quantize_q8_1 / quantize_mmq_q8_1 / quantize_mmq_few_q8_1
// launches when multiple consecutive GEMMs/GEMVs read the exact same unmodified
// src1 tensor (e.g. Q/K/V projections, GDN qkv/z/a/b, MoE routed+shared experts, or
// dual-output producers such as rms_norm/dsv4_hc_pre/silu/unary_gated).
// Persistent fixed-cap device slots are lazily allocated outside CUDA graph capture
// and freed only on context destruction, keeping device pointers stable for CUDA graphs.
struct ggml_cuda_q8_1_cache {
    enum slot_id : int {
        SLOT_MMVQ        = 0,
        SLOT_MMQ_D4      = 1,
        SLOT_MMQ_DS4     = 2,
        SLOT_MMQ_D2S6    = 3,
        SLOT_MMQ_FEW_D4  = 4,
        SLOT_MMQ_FEW_DS4 = 5,
        SLOT_MMQ_GLU_OUT = 6,
        NUM_SLOTS        = 7,
    };

    static constexpr int    MMVQ_WAYS    = 4;
    static constexpr size_t MMVQ_WAY_CAP = 1024 * 1024; // 1 MiB per way (4 MiB single allocation)

    struct key_t {
        const void * src_data    = nullptr;
        const void * ids_data    = nullptr;
        ggml_type    src_type    = GGML_TYPE_COUNT;
        int64_t      ne10        = 0;
        int64_t      ne11        = 0;
        int64_t      ne12        = 0;
        int64_t      ne13        = 0;
        int64_t      s11         = 0;
        int64_t      s12         = 0;
        int64_t      s13         = 0;
        int64_t      ne10_padded = 0;
        uint32_t     flags       = 0;

        bool operator==(const key_t & o) const {
            return src_data    == o.src_data    &&
                   ids_data    == o.ids_data    &&
                   src_type    == o.src_type    &&
                   ne10        == o.ne10        &&
                   ne11        == o.ne11        &&
                   ne12        == o.ne12        &&
                   ne13        == o.ne13        &&
                   s11         == o.s11         &&
                   s12         == o.s12         &&
                   s13         == o.s13         &&
                   ne10_padded == o.ne10_padded &&
                   flags       == o.flags;
        }
    };

    struct slot_t {
        void *    ptr           = nullptr;
        size_t    cap           = 0;
        bool      alloc_failed  = false;
        bool      valid         = false;
        bool      just_produced = false;
        uintptr_t src_lo        = 0;
        uintptr_t src_hi        = 0;
        uintptr_t aux_lo        = 0;
        uintptr_t aux_hi        = 0;
        uint64_t  last_use      = 0;
        key_t     key           = {};
    };

    slot_t   slots[NUM_SLOTS]        = {};
    slot_t   mmvq_ways[MMVQ_WAYS]    = {};
    void *   mmvq_base               = nullptr;
    bool     mmvq_alloc_failed       = false;
    uint64_t lru_clock               = 0;
    bool     graph_active            = false;
    bool     capturing               = false;
    bool     stream_safe             = false;

    static bool is_disabled() {
        static const bool disabled = [] {
            const char * env = std::getenv("GGML_CUDA_DISABLE_Q8_1_CACHE");
            return env != nullptr && std::atoi(env) != 0;
        }();
        return disabled;
    }

    static size_t default_cap(int slot_idx) {
        switch (slot_idx) {
            case SLOT_MMVQ:        return MMVQ_WAY_CAP;
            case SLOT_MMQ_D4:
            case SLOT_MMQ_DS4:
            case SLOT_MMQ_D2S6:
            case SLOT_MMQ_GLU_OUT: return 20 * 1024 * 1024;
            case SLOT_MMQ_FEW_D4:
            case SLOT_MMQ_FEW_DS4: return  2 * 1024 * 1024;
            default:               return 0;
        }
    }

    static key_t make_mmvq_key(const ggml_tensor * t, size_t & nbytes_out) {
        const size_t  ts         = ggml_type_size(t->type);
        const int64_t ne0        = t->ne[0];
        const int64_t ne1        = t->ne[1];
        const int64_t ne2        = t->ne[2];
        const int64_t ne3        = t->ne[3];
        const int64_t s1         = t->nb[1] / ts;
        const int64_t s2         = t->nb[2] / ts;
        const int64_t s3         = t->nb[3] / ts;
        const int64_t ne0_padded = GGML_PAD(ne0, MATRIX_ROW_PADDING);
        const int64_t nrows      = ne1 * ne2 * ne3;
        nbytes_out = (size_t) (nrows * ne0_padded) * sizeof(block_q8_1) / QK8_1;

        const bool contig = (t->nb[0] == ts) &&
            (ne1 == 1 || s1 == ne0) &&
            (ne2 == 1 || s2 == ne1 * ne0) &&
            (ne3 == 1 || s3 == ne2 * ne1 * ne0);

        key_t k = {};
        k.src_data = t->data;
        k.src_type = t->type;
        if (contig) {
            if (ne0 % MATRIX_ROW_PADDING == 0) {
                // Zero inter-row padding: any contiguous reshape/view over these elements has identical Q8_1 blocks.
                const int64_t total = ne0 * nrows;
                k.ne10        = total;
                k.ne11        = 1;
                k.ne12        = 1;
                k.ne13        = 1;
                k.ne10_padded = total;
                k.flags       = 0x80000000u;
            } else {
                k.ne10        = ne0;
                k.ne11        = nrows;
                k.ne12        = 1;
                k.ne13        = 1;
                k.s11         = ne0;
                k.ne10_padded = ne0_padded;
                k.flags       = 0x40000000u;
            }
        } else {
            k.ne10        = ne0;
            k.ne11        = ne1;
            k.ne12        = ne2;
            k.ne13        = ne3;
            k.s11         = ne1 > 1 ? s1 : 0;
            k.s12         = ne2 > 1 ? s2 : 0;
            k.s13         = ne3 > 1 ? s3 : 0;
            k.ne10_padded = ne0_padded;
            k.flags       = 0;
        }
        return k;
    }

    static void tensor_byte_span(const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) {
        if (t == nullptr || t->data == nullptr) {
            lo = 0;
            hi = 0;
            return;
        }
        const size_t blck_size = (size_t) ggml_blck_size(t->type);
        const size_t type_size = ggml_type_size(t->type);
        size_t span = type_size;
        if (t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0 && blck_size > 0) {
            const size_t nb0_blocks = ((size_t) t->ne[0] + blck_size - 1) / blck_size;
            size_t max_off = 0;
            if (nb0_blocks > 1) max_off += (nb0_blocks - 1) * t->nb[0];
            if (t->ne[1] > 1)   max_off += ((size_t) t->ne[1] - 1) * t->nb[1];
            if (t->ne[2] > 1)   max_off += ((size_t) t->ne[2] - 1) * t->nb[2];
            if (t->ne[3] > 1)   max_off += ((size_t) t->ne[3] - 1) * t->nb[3];
            span = max_off + type_size;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (nbytes > span) {
            span = nbytes;
        }
        lo = (uintptr_t) t->data;
        hi = lo + span;
    }

    static bool op_writes_only_dst(enum ggml_op op) {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID:
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV:
            case GGML_OP_SCALE:
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_SIN:
            case GGML_OP_COS:
            case GGML_OP_CLAMP:
            case GGML_OP_LOG:
            case GGML_OP_UNARY:
            case GGML_OP_GLU:
            case GGML_OP_RMS_NORM:
            case GGML_OP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_ROPE:
            case GGML_OP_SOFT_MAX:
            case GGML_OP_GET_ROWS:
            case GGML_OP_DUP:
            case GGML_OP_CONT:
            case GGML_OP_REPEAT:
            case GGML_OP_CONCAT:
            case GGML_OP_SUM:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_MEAN:
            case GGML_OP_CUMSUM:
            case GGML_OP_ARGMAX:
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K:
            case GGML_OP_PAD:
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ARANGE:
            case GGML_OP_LEAKY_RELU:
            case GGML_OP_TRI:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_SSM_SCAN:
            case GGML_OP_SOLVE_TRI:
            case GGML_OP_LIGHTNING_INDEXER:
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK:
                return true;
            default:
                return false;
        }
    }

    void invalidate_all() {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            slots[i].valid = false;
            slots[i].just_produced = false;
        }
        for (int w = 0; w < MMVQ_WAYS; ++w) {
            mmvq_ways[w].valid = false;
            mmvq_ways[w].just_produced = false;
        }
    }

    void invalidate_range(uintptr_t lo, uintptr_t hi) {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (slots[i].valid && !slots[i].just_produced &&
                    ((lo < slots[i].src_hi && slots[i].src_lo < hi) ||
                     (slots[i].aux_lo < slots[i].aux_hi && lo < slots[i].aux_hi && slots[i].aux_lo < hi))) {
                slots[i].valid = false;
            }
        }
        for (int w = 0; w < MMVQ_WAYS; ++w) {
            if (mmvq_ways[w].valid && !mmvq_ways[w].just_produced && lo < mmvq_ways[w].src_hi && mmvq_ways[w].src_lo < hi) {
                mmvq_ways[w].valid = false;
            }
        }
    }

    void clear_just_produced() {
        for (int i = 0; i < NUM_SLOTS; ++i) {
            slots[i].just_produced = false;
        }
        for (int w = 0; w < MMVQ_WAYS; ++w) {
            mmvq_ways[w].just_produced = false;
        }
    }

    void on_node_written(const ggml_tensor * node) {
        if (node == nullptr) {
            invalidate_all();
            return;
        }
        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                return;
            default:
                break;
        }
        if (!op_writes_only_dst(node->op)) {
            invalidate_all();
            return;
        }
        uintptr_t lo = 0, hi = 0;
        tensor_byte_span(node, lo, hi);
        if (lo >= hi) {
            invalidate_all();
            return;
        }
        invalidate_range(lo, hi);
    }

    void on_nodes_written(ggml_tensor * const * nodes, int count) {
        for (int i = 0; i < count; ++i) {
            on_node_written(nodes[i]);
        }
        clear_just_produced();
    }

    bool ensure_mmvq_alloc() {
        if (mmvq_base != nullptr) {
            return true;
        }
        if (mmvq_alloc_failed || capturing) {
            return false;
        }
        cudaError_t err = cudaMalloc(&mmvq_base, MMVQ_WAYS * MMVQ_WAY_CAP);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            mmvq_base = nullptr;
            mmvq_alloc_failed = true;
            return false;
        }
        for (int w = 0; w < MMVQ_WAYS; ++w) {
            mmvq_ways[w].ptr = (char *) mmvq_base + w * MMVQ_WAY_CAP;
            mmvq_ways[w].cap = MMVQ_WAY_CAP;
        }
        return true;
    }

    int pick_mmvq_victim() const {
        int victim = 0;
        uint64_t best_use = UINT64_MAX;
        for (int w = 0; w < MMVQ_WAYS; ++w) {
            if (!mmvq_ways[w].valid) {
                return w;
            }
            if (mmvq_ways[w].last_use < best_use) {
                best_use = mmvq_ways[w].last_use;
                victim = w;
            }
        }
        return victim;
    }

    void * acquire_mmvq_producer(int device, const ggml_tensor * dst, const key_t & key, size_t nbytes) {
        if (!graph_active || !stream_safe || is_disabled() || ggml_cuda_get_device() != device) {
            return nullptr;
        }
        if (nbytes == 0 || nbytes > MMVQ_WAY_CAP || !ensure_mmvq_alloc()) {
            return nullptr;
        }
        uintptr_t lo = 0, hi = 0;
        tensor_byte_span(dst, lo, hi);
        if (lo >= hi) {
            return nullptr;
        }
        // Invalidate any older entries aliasing dst before publishing the freshly produced entry.
        invalidate_range(lo, hi);
        const int victim = pick_mmvq_victim();
        slot_t & s = mmvq_ways[victim];
        s.valid         = true;
        s.just_produced = true;
        s.key           = key;
        s.src_lo        = lo;
        s.src_hi        = hi;
        s.last_use      = ++lru_clock;
        return s.ptr;
    }

    void * acquire_slot_producer(int slot_idx, int device, const ggml_tensor * dst, const key_t & key, size_t nbytes,
            const ggml_tensor * aux = nullptr) {
        if (!graph_active || !stream_safe || is_disabled() || slot_idx <= SLOT_MMVQ || slot_idx >= NUM_SLOTS) {
            return nullptr;
        }
        if (ggml_cuda_get_device() != device) {
            return nullptr;
        }
        slot_t & s = slots[slot_idx];
        const size_t cap = default_cap(slot_idx);
        if (nbytes == 0 || nbytes > cap) {
            return nullptr;
        }
        if (s.ptr == nullptr) {
            if (s.alloc_failed || capturing) {
                return nullptr;
            }
            cudaError_t err = cudaMalloc(&s.ptr, cap);
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                s.ptr = nullptr;
                s.alloc_failed = true;
                return nullptr;
            }
            s.cap = cap;
        }
        if (nbytes > s.cap) {
            return nullptr;
        }
        uintptr_t lo = 0, hi = 0;
        tensor_byte_span(dst, lo, hi);
        if (lo >= hi) {
            return nullptr;
        }
        uintptr_t alo = 0, ahi = 0;
        if (aux != nullptr) {
            tensor_byte_span(aux, alo, ahi);
            if (alo >= ahi) {
                return nullptr;
            }
        }
        invalidate_range(lo, hi);
        s.valid         = true;
        s.just_produced = true;
        s.key           = key;
        s.src_lo        = lo;
        s.src_hi        = hi;
        s.aux_lo        = alo;
        s.aux_hi        = ahi;
        return s.ptr;
    }

    void * lookup_slot(int slot_idx, int device, const key_t & key, size_t nbytes) const {
        if (!graph_active || !stream_safe || is_disabled() || slot_idx <= SLOT_MMVQ || slot_idx >= NUM_SLOTS) {
            return nullptr;
        }
        if (ggml_cuda_get_device() != device) {
            return nullptr;
        }
        const slot_t & s = slots[slot_idx];
        if (s.valid && s.ptr != nullptr && nbytes > 0 && nbytes <= s.cap && s.key == key) {
            return s.ptr;
        }
        return nullptr;
    }

    void * lookup_or_acquire(
            int slot_idx, int device, const ggml_tensor * src1,
            const key_t & key, size_t nbytes, bool & hit) {
        hit = false;
        if (!graph_active || !stream_safe || is_disabled() || slot_idx < 0 || slot_idx >= NUM_SLOTS) {
            return nullptr;
        }
        if (ggml_cuda_get_device() != device) {
            return nullptr;
        }
        if (slot_idx == SLOT_MMVQ) {
            if (nbytes == 0 || nbytes > MMVQ_WAY_CAP) {
                return nullptr;
            }
            for (int w = 0; w < MMVQ_WAYS; ++w) {
                slot_t & s = mmvq_ways[w];
                if (s.valid && s.ptr != nullptr && nbytes <= s.cap && s.key == key) {
                    s.last_use = ++lru_clock;
                    hit = true;
                    return s.ptr;
                }
            }
            if (!ensure_mmvq_alloc()) {
                return nullptr;
            }
            uintptr_t lo = 0, hi = 0;
            tensor_byte_span(src1, lo, hi);
            if (lo >= hi) {
                return nullptr;
            }
            const int victim = pick_mmvq_victim();
            slot_t & s = mmvq_ways[victim];
            s.valid         = true;
            s.just_produced = false;
            s.key           = key;
            s.src_lo        = lo;
            s.src_hi        = hi;
            s.last_use      = ++lru_clock;
            return s.ptr;
        }
        slot_t & s = slots[slot_idx];
        const size_t cap = default_cap(slot_idx);
        if (nbytes == 0 || nbytes > cap) {
            return nullptr;
        }
        if (s.valid && s.ptr != nullptr && nbytes <= s.cap && s.key == key) {
            hit = true;
            return s.ptr;
        }
        if (s.ptr == nullptr) {
            if (s.alloc_failed || capturing) {
                return nullptr;
            }
            cudaError_t err = cudaMalloc(&s.ptr, cap);
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                s.ptr = nullptr;
                s.alloc_failed = true;
                return nullptr;
            }
            s.cap = cap;
        }
        if (nbytes > s.cap) {
            return nullptr;
        }
        uintptr_t lo = 0, hi = 0;
        tensor_byte_span(src1, lo, hi);
        if (lo >= hi) {
            return nullptr;
        }
        s.valid         = true;
        s.just_produced = false;
        s.key           = key;
        s.src_lo        = lo;
        s.src_hi        = hi;
        s.aux_lo        = 0;
        s.aux_hi        = 0;
        return s.ptr;
    }

    void release(int device) {
        bool switched = false;
        for (int i = 0; i < NUM_SLOTS; ++i) {
            if (slots[i].ptr != nullptr) {
                if (!switched) {
                    ggml_cuda_set_device(device);
                    switched = true;
                }
                CUDA_CHECK(cudaFree(slots[i].ptr));
                slots[i].ptr = nullptr;
                slots[i].cap = 0;
            }
            slots[i].valid = false;
            slots[i].just_produced = false;
            slots[i].alloc_failed = false;
        }
        if (mmvq_base != nullptr) {
            if (!switched) {
                ggml_cuda_set_device(device);
                switched = true;
            }
            CUDA_CHECK(cudaFree(mmvq_base));
            mmvq_base = nullptr;
        }
        for (int w = 0; w < MMVQ_WAYS; ++w) {
            mmvq_ways[w].ptr = nullptr;
            mmvq_ways[w].cap = 0;
            mmvq_ways[w].valid = false;
            mmvq_ways[w].just_produced = false;
            mmvq_ways[w].last_use = 0;
        }
        mmvq_alloc_failed = false;
    }
};

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;
    ggml_cuda_q8_1_cache q8_1_cache;
    // fused gate/up MMQ -> down projection inline block_q8_1_mmq handoff
    const ggml_tensor * mmq_glu_skip_for = nullptr;
    const ggml_tensor * mmq_glu_pending  = nullptr;
    int                 mmq_glu_ds_layout = -1;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
