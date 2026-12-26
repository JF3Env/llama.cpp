#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "repack.h"
#include "traits.h"
#include "vec.h"
#include "ggml-impl.h"
#include "amx/amx.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

#if defined(__linux__)
#    include <pthread.h>
#    include <sched.h>
#endif

#ifdef GGML_USE_CPU_HBM
#    include "hbm.h"
#endif

#ifdef GGML_USE_CPU_KLEIDIAI
#    include "kleidiai/kleidiai.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <unistd.h>
#endif

#if defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/types.h>
#endif

// ggml-backend interface

std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types() {
    static std::vector<ggml_backend_buffer_type_t> bufts = []() {
        std::vector<ggml_backend_buffer_type_t> bufts;

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
        if (ggml_backend_amx_buffer_type()) {
            bufts.push_back(ggml_backend_amx_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
        if (ggml_backend_cpu_riscv64_spacemit_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_riscv64_spacemit_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_KLEIDIAI
        if (ggml_backend_cpu_kleidiai_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_kleidiai_buffer_type());
        }
#endif

#ifdef GGML_USE_CPU_REPACK
        if (ggml_backend_cpu_repack_buffer_type()) {
            bufts.push_back(ggml_backend_cpu_repack_buffer_type());
        }
#endif

        return bufts;
    }();

    return bufts;
}

static ggml_backend_buffer_type_t * ggml_backend_cpu_device_get_extra_buffers_type(ggml_backend_dev_t device) {
    static std::vector<ggml_backend_buffer_type_t> extra_bufts = [] {
        std::vector<ggml_backend_buffer_type_t> bufts = ggml_backend_cpu_get_extra_buffer_types();
        bufts.push_back(nullptr);
        return bufts;
    }();

    return extra_bufts.data();

    GGML_UNUSED(device);
}

static bool ggml_backend_cpu_is_extra_buffer_type(ggml_backend_buffer_type_t buft) {
    for (auto * extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra == buft) {
            return true;
        }
    }
    return false;
}

// CPU backend - backend (stream)

struct ggml_backend_cpu_context {
    int                 n_threads;
    ggml_threadpool_t   threadpool;

    uint8_t *           work_data;
    size_t              work_size;

    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    bool                use_ref;  // use reference implementation
};

static const char * ggml_backend_cpu_get_name(ggml_backend_t backend) {
    return "CPU";

    GGML_UNUSED(backend);
}

static void ggml_backend_cpu_free(ggml_backend_t backend) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;
    delete[] cpu_ctx->work_data;
    delete cpu_ctx;
    delete backend;
}

struct ggml_backend_plan_cpu {
    struct ggml_cplan cplan;
    struct ggml_cgraph cgraph;
};

static ggml_backend_graph_plan_t ggml_backend_cpu_graph_plan_create(ggml_backend_t backend, const struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    struct ggml_backend_plan_cpu * cpu_plan = new ggml_backend_plan_cpu;

    cpu_plan->cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
    cpu_plan->cgraph = *cgraph; // FIXME: deep copy

    if (cpu_plan->cplan.work_size > 0) {
        cpu_plan->cplan.work_data = new uint8_t[cpu_plan->cplan.work_size];
        if (cpu_plan->cplan.work_data == NULL) {
            delete cpu_plan;
            return NULL;
        }
    }

    cpu_plan->cplan.abort_callback      = cpu_ctx->abort_callback;
    cpu_plan->cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cpu_plan->cplan.use_ref             = cpu_ctx->use_ref;

    return cpu_plan;
}

static void ggml_backend_cpu_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    delete[] cpu_plan->cplan.work_data;
    delete cpu_plan;

    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_cpu_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    struct ggml_backend_plan_cpu * cpu_plan = (struct ggml_backend_plan_cpu *)plan;

    return ggml_graph_compute(&cpu_plan->cgraph, &cpu_plan->cplan);

    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_cpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    struct ggml_backend_cpu_context * cpu_ctx = (struct ggml_backend_cpu_context *)backend->context;

    struct ggml_cplan cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);

    if (cpu_ctx->work_size < cplan.work_size) {
        delete[] cpu_ctx->work_data;
        cpu_ctx->work_data = new uint8_t[cplan.work_size];
        if (cpu_ctx->work_data == NULL) {
            cpu_ctx->work_size = 0;
            return GGML_STATUS_ALLOC_FAILED;
        }
        cpu_ctx->work_size = cplan.work_size;
    }
    cplan.work_data = (uint8_t *)cpu_ctx->work_data;

    cplan.abort_callback      = cpu_ctx->abort_callback;
    cplan.abort_callback_data = cpu_ctx->abort_callback_data;
    cplan.use_ref             = cpu_ctx->use_ref;

    return ggml_graph_compute(cgraph, &cplan);
}

static const struct ggml_backend_i ggml_backend_cpu_i = {
    /* .get_name                = */ ggml_backend_cpu_get_name,
    /* .free                    = */ ggml_backend_cpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ ggml_backend_cpu_graph_plan_create,
    /* .graph_plan_free         = */ ggml_backend_cpu_graph_plan_free,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ ggml_backend_cpu_graph_plan_compute,
    /* .graph_compute           = */ ggml_backend_cpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_cpu_guid(void) {
    static ggml_guid guid = { 0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc, 0xfc, 0x89 };
    return &guid;
}

ggml_backend_t ggml_backend_cpu_init(void) {
    // initialize CPU backend now to avoid slowing the first graph computation
    ggml_cpu_init();

    struct ggml_backend_cpu_context * ctx = new ggml_backend_cpu_context;
    if (ctx == NULL) {
        return NULL;
    }

    ctx->n_threads           = GGML_DEFAULT_N_THREADS;
    ctx->threadpool          = NULL;
    ctx->work_data           = NULL;
    ctx->work_size           = 0;
    ctx->abort_callback      = NULL;
    ctx->abort_callback_data = NULL;
    ctx->use_ref             = false;

    ggml_backend_t cpu_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cpu_guid(),
        /* .iface   = */ ggml_backend_cpu_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ ctx,
    };

    if (cpu_backend == NULL) {
        delete ctx;
        return NULL;
    }

    return cpu_backend;
}

bool ggml_backend_is_cpu(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cpu_guid());
}

void ggml_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->n_threads = n_threads;
}

void ggml_backend_cpu_set_threadpool(ggml_backend_t backend_cpu, ggml_threadpool_t threadpool) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;

    if (ctx->threadpool && ctx->threadpool != threadpool) {
        // already had a different threadpool, pause/suspend it before switching
        ggml_threadpool_pause(ctx->threadpool);
    }
    ctx->threadpool = threadpool;
}

void ggml_backend_cpu_set_abort_callback(ggml_backend_t backend_cpu, ggml_abort_callback abort_callback, void * abort_callback_data) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = abort_callback_data;
}

void ggml_backend_cpu_set_use_ref(ggml_backend_t backend_cpu, bool use_ref) {
    GGML_ASSERT(ggml_backend_is_cpu(backend_cpu));

    struct ggml_backend_cpu_context * ctx = (struct ggml_backend_cpu_context *)backend_cpu->context;
    ctx->use_ref = use_ref;
}

// CPU backend - device

struct ggml_backend_cpu_device_context {
    std::string description = "CPU";

    ggml_backend_cpu_device_context() {
#ifdef __APPLE__
        size_t len = 0;
        if (!sysctlbyname("machdep.cpu.brand_string", NULL, &len, NULL, 0)) {
            description.resize(len);
            sysctlbyname("machdep.cpu.brand_string", &description[0], &len, NULL, 0); // NOLINT
        }
#elif defined(__linux__)
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), f)) {
                if (strncmp(buf, "model name", 10) == 0) {
                    char * p = strchr(buf, ':');
                    if (p) {
                        p++;
                        while (std::isspace(*p)) {
                            p++;
                        }
                        while (std::isspace(p[strlen(p) - 1])) {
                            p[strlen(p) - 1] = '\0';
                        }
                        description = p;
                        break;
                    }
                }
            }
            fclose(f);
        }
#elif defined(_WIN32)
        HKEY hKey;
        if (RegOpenKeyEx(HKEY_LOCAL_MACHINE,
                        TEXT("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"),
                        0,
                        KEY_READ,
                        &hKey) == ERROR_SUCCESS) {
            DWORD cpu_brand_size = 0;
            if (RegQueryValueExA(hKey,
                                "ProcessorNameString",
                                NULL,
                                NULL,
                                NULL,
                                &cpu_brand_size) == ERROR_SUCCESS) {
                description.resize(cpu_brand_size);
                if (RegQueryValueExA(hKey,
                                    "ProcessorNameString",
                                    NULL,
                                    NULL,
                                    (LPBYTE)&description[0], // NOLINT
                                    &cpu_brand_size) == ERROR_SUCCESS) {
                    if (description.find('\0') != std::string::npos) {
                        description.resize(description.find('\0'));
                    }
                }
            }
            RegCloseKey(hKey);
        }
#endif
    }
};

static const char * ggml_backend_cpu_device_get_name(ggml_backend_dev_t dev) {
    return "CPU";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_cpu_device_get_description(ggml_backend_dev_t dev) {
    struct ggml_backend_cpu_device_context * ctx = (struct ggml_backend_cpu_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_cpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    *total = status.ullTotalPhys;
    *free = status.ullAvailPhys;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    *total = pages * page_size;

    // "free" system memory is ill-defined, for practical purposes assume that all of it is free:
    *free = *total;
#endif // _WIN32

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_cpu_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_cpu_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_cpu_device_get_name(dev);
    props->description = ggml_backend_cpu_device_get_description(dev);
    props->type        = ggml_backend_cpu_device_get_type(dev);
    ggml_backend_cpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_cpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_cpu_init();

    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_cpu_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);

    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_backend_cpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {
        return true;
    }

    // check extra buffer types
    // note: only the first sources are checked for extra buffer types to reduce overhead, increase if necessary
    for (int i = 0; i < 4; i++) {
        if (op->src[i] && op->src[i]->buffer &&
            ggml_backend_cpu_is_extra_buffer_type(op->src[i]->buffer->buft)) {
            auto * buf_extra = (ggml::cpu::extra_buffer_type *) op->src[i]->buffer->buft->context;
            return buf_extra->supports_op(dev, op);
        }
    }

    switch (op->op) {
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && (!ggml_flash_attn_ext_has_bias(op) || ggml_flash_attn_ext_bias_is_indexed(op));
        case GGML_OP_CUSTOM: {
            const char * id = ggml_internal_op_id(op);
            return id == NULL || ggml_cpu_internal_op_supported(id);
        }
        case GGML_OP_CPY:
        case GGML_OP_SET_ROWS:
            return
                op->type != GGML_TYPE_IQ3_XXS &&
                op->type != GGML_TYPE_IQ3_S   &&
                op->type != GGML_TYPE_IQ2_XXS &&
                op->type != GGML_TYPE_IQ2_XS  &&
                op->type != GGML_TYPE_IQ2_S   &&
                op->type != GGML_TYPE_IQ1_S   &&
                op->type != GGML_TYPE_IQ1_M; // missing type_traits.from_float
        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
                // the hinted matmul is an FWHT of src1 for every src0 type, which reads F32 or F16 only;
                // with use_ref it takes the general path instead, so src1 has to pass the check below too
                return false;
            }
            // F16 in src1 is widened into the F32 work buffer, BF16 is widened or converted to vec_dot_type
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type ||
                   (src1->type == GGML_TYPE_F16 && ggml_get_type_traits_cpu(src0->type)->vec_dot_type == GGML_TYPE_F32);
        case GGML_OP_MUL_MAT_ID:
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            // src1 is converted to vec_dot_type from F32 or BF16 only
            return src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                   src1->type == ggml_get_type_traits_cpu(src0->type)->vec_dot_type;
        case GGML_OP_SOFT_MAX_BACK: {
            if (op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32) {
                return false;
            }
            float max_bias = 0.0f;

            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));

            return max_bias == 0.0f;
        }
        case GGML_OP_IM2COL_BACK:
            return src0->type == GGML_TYPE_F32 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
        case GGML_OP_GET_ROWS_BACK:
            return src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16;
        case GGML_OP_OUT_PROD:
            return (src0->type == GGML_TYPE_F32 ||
                    ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && src0->ne[2] == src1->ne[2] && src0->ne[3] == src1->ne[3])) &&
                src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_2D:
            return ggml_is_contiguous(op->src[0]) &&
                   (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_CONV_2D_DW:
            // the kernel is F32, F16 or BF16, the input is read as F32
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_CONV_3D:
            // the kernel is F32 or F16, the input is read as F32
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_IM2COL:
            // the result type picks the kernel, and only the F16 one reads an F16 input
            return (op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) ||
                   (op->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16)) ||
                   (op->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32);
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && src1->type == GGML_TYPE_F32;
        case GGML_OP_SSM_SCAN:
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return ggml_get_op_params_i32(op, 0) == 1 || op->src[3]->ne[0] == 1;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            // a BF16 src1 only with a BF16 src0 and result (no F32 + BF16 kernel yet, e.g. for a residual add)
            return src1->type != GGML_TYPE_BF16 || (src0->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16);
        case GGML_OP_RMS_NORM:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && op->type == src0->type;
        case GGML_OP_SSM_CONV:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && op->type == src0->type &&
                   src1->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_PAD:
        case GGML_OP_ROLL:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ADD_REL_POS:
            // the kernels take an F32 src0 only
            return src0->type == GGML_TYPE_F32;
        case GGML_OP_ADD_ID:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32;
        case GGML_OP_SET:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32) && src1->type == src0->type;
        case GGML_OP_COUNT_EQUAL:
            return src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32;
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
            return (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) && src1->type == src0->type;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16;
        case GGML_OP_POOL_2D_BACK:
            // the gradient is read as F32, the forward input only by MAX (as F32)
            return src0->type == GGML_TYPE_F32 && (src1->type == GGML_TYPE_F32 || ggml_get_op_params_i32(op, 0) == GGML_OP_POOL_AVG);
        case GGML_OP_GET_REL_POS:
            // the result is F16, the values are copied without conversion
            return src0->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        default:
            return true;
    }
}

static bool ggml_backend_cpu_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft) || ggml_backend_cpu_is_extra_buffer_type(buft);
    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_cpu_device_i = {
    /* .get_name             = */ ggml_backend_cpu_device_get_name,
    /* .get_description      = */ ggml_backend_cpu_device_get_description,
    /* .get_memory           = */ ggml_backend_cpu_device_get_memory,
    /* .get_type             = */ ggml_backend_cpu_device_get_type,
    /* .get_props            = */ ggml_backend_cpu_device_get_props,
    /* .init_backend         = */ ggml_backend_cpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_cpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_cpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_cpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_cpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// CPU backend - backend (reg)

static const char * ggml_backend_cpu_reg_get_name(ggml_backend_reg_t reg) {
    return "CPU";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_cpu_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_cpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_cpu_device_context ctx;
    static ggml_backend_device ggml_backend_cpu_device = {
        /* .iface   = */ ggml_backend_cpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ &ctx,
    };

    return &ggml_backend_cpu_device;
}

// This is intended to replace the the ggml_cpu_has_* functions when loading the CPU backend dynamically,
// and additionally to allow other backends to expose their own list of features that applications can query using the same API
static ggml_backend_feature * ggml_backend_cpu_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        ggml_cpu_init();

        std::vector<ggml_backend_feature> features;
        if (ggml_cpu_has_sse3()) {
            features.push_back({ "SSE3", "1" });
        }
        if (ggml_cpu_has_ssse3()) {
            features.push_back({ "SSSE3", "1" });
        }
        if (ggml_cpu_has_avx()) {
            features.push_back({ "AVX", "1" });
        }
        if (ggml_cpu_has_avx_vnni()) {
            features.push_back({ "AVX_VNNI", "1" });
        }
        if (ggml_cpu_has_avx2()) {
            features.push_back({ "AVX2", "1" });
        }
        if (ggml_cpu_has_f16c()) {
            features.push_back({ "F16C", "1" });
        }
        if (ggml_cpu_has_fma()) {
            features.push_back({ "FMA", "1" });
        }
        if (ggml_cpu_has_bmi2()) {
            features.push_back({ "BMI2", "1" });
        }
        if (ggml_cpu_has_avx512()) {
            features.push_back({ "AVX512", "1" });
        }
        if (ggml_cpu_has_avx512_vbmi()) {
            features.push_back({ "AVX512_VBMI", "1" });
        }
        if (ggml_cpu_has_avx512_vnni()) {
            features.push_back({ "AVX512_VNNI", "1" });
        }
        if (ggml_cpu_has_avx512_bf16()) {
            features.push_back({ "AVX512_BF16", "1" });
        }
        if (ggml_cpu_has_amx_int8()) {
            features.push_back({ "AMX_INT8", "1" });
        }
        if (ggml_cpu_has_neon()) {
            features.push_back({ "NEON", "1" });
        }
        if (ggml_cpu_has_arm_fma()) {
            features.push_back({ "ARM_FMA", "1" });
        }
        if (ggml_cpu_has_fp16_va()) {
            features.push_back({ "FP16_VA", "1" });
        }
        if (ggml_cpu_has_matmul_int8()) {
            features.push_back({ "MATMUL_INT8", "1" });
        }
        if (ggml_cpu_has_sve()) {
            features.push_back({ "SVE", "1" });
        }
        if (ggml_cpu_has_dotprod()) {
            features.push_back({ "DOTPROD", "1" });
        }
        if (ggml_cpu_get_sve_cnt() > 0) {
            static std::string sve_cnt = std::to_string(ggml_cpu_get_sve_cnt());
            features.push_back({ "SVE_CNT", sve_cnt.c_str() });
        }
        if (ggml_cpu_has_sme()) {
            features.push_back({ "SME", "1" });
        }
        if (ggml_cpu_has_sme2()) {
            features.push_back({ "SME2", "1" });
        }
        if (ggml_cpu_has_riscv_v()) {
            features.push_back({ "RISCV_V", "1" });
        }
        if (ggml_cpu_get_rvv_vlen() > 0) {
            static std::string rvv_vlen = std::to_string(ggml_cpu_get_rvv_vlen());
            features.push_back({ "RVV_VLEN", rvv_vlen.c_str() });
        }
        if (ggml_cpu_has_vsx()) {
            features.push_back({ "VSX", "1" });
        }
        if (ggml_cpu_has_vxe()) {
            features.push_back({ "VXE", "1" });
        }
        if (ggml_cpu_has_wasm_simd()) {
            features.push_back({ "WASM_SIMD", "1" });
        }
        if (ggml_cpu_has_llamafile()) {
            features.push_back({ "LLAMAFILE", "1" });
        }
    #ifdef GGML_USE_ACCELERATE
        features.push_back({ "ACCELERATE", "1" });
    #endif
    #ifdef GGML_USE_CPU_HBM
        features.push_back({ "CPU_HBM", "1" });
    #endif
    #ifdef GGML_USE_OPENMP
        features.push_back({ "OPENMP", "1" });
    #endif
    #ifdef GGML_USE_CPU_KLEIDIAI
        features.push_back({ "KLEIDIAI", "1" });
    #endif
    #ifdef GGML_USE_CPU_REPACK
        features.push_back({ "REPACK", "1" });
    #endif

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static constexpr int MOE_FAST_MAX_TOKENS = 8;
static constexpr int MOE_FAST_MAX_ITEMS  = 64;     // (token, expert) pairs of one call
static constexpr int MOE_FAST_SPIN       = 100000; // polls before a worker sleeps
static constexpr int MOE_FAST_SWIGLU_N   = 8;      // the SIMD width of ggml_vec_swiglu_f32

static inline void moe_fast_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

struct moe_fast_topology {
    std::vector<int> cpus;
    int n_pcores = 0;
    int n_phys   = 0;
};

static moe_fast_topology moe_fast_detect_topology() {
    moe_fast_topology topo;
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::vector<int> allowed;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &mask)) {
                allowed.push_back(c);
            }
        }
    }
    if (allowed.empty()) {
        return topo;
    }
    struct core_info {
        int primary = -1;
        long max_freq = 0;
        std::vector<int> cpus;
    };
    std::vector<core_info> cores;
    for (int c : allowed) {
        int first_sib = c;
        {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            int v = -1;
            if (f >> v) {
                first_sib = v;
            }
        }
        long freq = 0;
        {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq");
            f >> freq;
        }
        auto it = std::find_if(cores.begin(), cores.end(), [&](const core_info & ci) { return ci.primary == first_sib; });
        if (it == cores.end()) {
            cores.push_back({ first_sib, freq, { c } });
        } else {
            it->cpus.push_back(c);
            if (freq > it->max_freq) {
                it->max_freq = freq;
            }
        }
    }
    // Physical cores sorted by max frequency first (P-cores before E-cores), then SMT siblings.
    std::stable_sort(cores.begin(), cores.end(), [](const core_info & a, const core_info & b) {
        return a.max_freq > b.max_freq;
    });
    const long top_freq = cores.empty() ? 0 : cores[0].max_freq;
    topo.n_phys = (int) cores.size();
    for (const auto & ci : cores) {
        if (top_freq == 0 || ci.max_freq * 10 >= top_freq * 9) {
            topo.n_pcores++;
        }
        topo.cpus.push_back(ci.cpus[0]);
    }
    for (const auto & ci : cores) {
        for (size_t i = 1; i < ci.cpus.size(); ++i) {
            topo.cpus.push_back(ci.cpus[i]);
        }
    }
#endif
    return topo;
}

struct ggml_cpu_moe_fast {
    int  req_threads  = 0;
    int  n_threads    = 0;
    bool dedicate_all = false;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int>      done{0};
    alignas(64) std::atomic<int>      sleeping{0};
    std::atomic<bool>                 stop{false};
    std::mutex                        mtx;
    std::condition_variable           cv;

    void (*job_fn)(int, int, void *) = nullptr;
    void * job_arg = nullptr;

    std::vector<uint8_t> in_vec;
    std::vector<float>   hid_f32;
    std::vector<uint8_t> hid_vec;

    void shutdown() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop.store(true, std::memory_order_seq_cst);
                gen.fetch_add(1, std::memory_order_seq_cst);
            }
            cv.notify_all();
            for (auto & w : workers) {
                w.join();
            }
            workers.clear();
            stop.store(false, std::memory_order_relaxed);
            sleeping.store(0, std::memory_order_relaxed);
        }
        req_threads  = 0;
        n_threads    = 0;
        dedicate_all = false;
    }

    void resize(int nth_req) {
        nth_req = std::max(1, nth_req);
        if (nth_req == req_threads) {
            return;
        }
        shutdown();
        req_threads = nth_req;
        const moe_fast_topology topo = moe_fast_detect_topology();
        int nth = nth_req;
        // On hybrid CPUs (P-cores + E-cores), cap static parallel slices to P-cores so slow E-cores never stall the barrier.
        if (topo.n_pcores >= 4 && topo.n_pcores < topo.n_phys && nth > topo.n_pcores) {
            nth = topo.n_pcores;
        }
        n_threads = nth;
        if (nth <= 1) {
            return;
        }
        // When spare logical CPUs exist, dedicate all nth pinned P-core workers so the unpinned caller never collides with a worker core.
        dedicate_all = topo.cpus.size() >= (size_t) nth + 2;
        const int start_t = dedicate_all ? 0 : 1;
        const uint64_t init_gen = gen.load(std::memory_order_relaxed);
        workers.reserve(nth - start_t);
        for (int t = start_t; t < nth; ++t) {
            const int pin_cpu = (size_t) t < topo.cpus.size() ? topo.cpus[t] : -1;
            workers.emplace_back([this, t, pin_cpu, init_gen]() {
#if defined(__linux__)
                if (pin_cpu >= 0) {
                    cpu_set_t cs;
                    CPU_ZERO(&cs);
                    CPU_SET(pin_cpu, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                }
#else
                GGML_UNUSED(pin_cpu);
#endif
                uint64_t my_gen = init_gen;
                for (;;) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == my_gen) {
                        for (int spin = 0; spin < MOE_FAST_SPIN; ++spin) {
                            if (stop.load(std::memory_order_relaxed)) {
                                return;
                            }
                            g = gen.load(std::memory_order_acquire);
                            if (g != my_gen) {
                                break;
                            }
                            moe_fast_relax();
                        }
                        if (g == my_gen) {
                            std::unique_lock<std::mutex> lk(mtx);
                            sleeping.fetch_add(1, std::memory_order_seq_cst);
                            cv.wait(lk, [&]() {
                                return stop.load(std::memory_order_seq_cst) || gen.load(std::memory_order_seq_cst) != my_gen;
                            });
                            sleeping.fetch_sub(1, std::memory_order_seq_cst);
                            if (stop.load(std::memory_order_acquire)) {
                                return;
                            }
                            g = gen.load(std::memory_order_acquire);
                        }
                    }
                    if (stop.load(std::memory_order_acquire)) {
                        return;
                    }
                    my_gen = g;
                    job_fn(t, n_threads, job_arg);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void run(void (*f)(int, int, void *), void * a) {
        if (n_threads <= 1) {
            f(0, 1, a);
            return;
        }
        job_fn  = f;
        job_arg = a;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        }
        if (!dedicate_all) {
            f(0, n_threads, a);
        }
        const int target = dedicate_all ? n_threads : n_threads - 1;
        while (done.load(std::memory_order_acquire) < target) {
            moe_fast_relax();
        }
    }

    ~ggml_cpu_moe_fast() {
        shutdown();
    }
};

// the rows of the weights read the inputs in the vec_dot type of the weights: in_vec per token, hid_vec per item
struct ggml_cpu_moe_fast_job {
    const uint8_t * w_gate;
    const uint8_t * w_up;
    const uint8_t * w_down;
    size_t gate_nb1, gate_nb2;
    size_t up_nb1, up_nb2;
    size_t down_nb1, down_nb2;
    const uint8_t * in_vec;
    size_t in_vec_row;
    float * hid_f32;
    const uint8_t * hid_vec;
    size_t hid_vec_row;
    float * out;
    int n_used;
    int n_embd;
    int n_ff;
    int n_active;
    struct item {
        int slot;
        int tok;
        int exp;
    } items[MOE_FAST_MAX_ITEMS];
    ggml_vec_dot_t dot_gate;
    ggml_vec_dot_t dot_up;
    ggml_vec_dot_t dot_down;
};

// calls f(a, r, n) for the rows [r, r + n) of item a, over the part ith of nth of all n_active x n_rows rows
template <typename F>
static void moe_fast_for_rows(int ith, int nth, int n_active, int n_rows, F && f) {
    const int total = n_active * n_rows;
    const int end   = ((ith + 1) * total) / nth;
    for (int idx = (ith * total) / nth; idx < end;) {
        const int a = idx / n_rows;
        const int r = idx % n_rows;
        const int n = std::min(end - idx, n_rows - r);
        f(a, r, n);
        idx += n;
    }
}

static void moe_fast_phase1(int ith, int nth, void * ptr) {
    const auto * j = (const ggml_cpu_moe_fast_job *) ptr;
    moe_fast_for_rows(ith, nth, j->n_active, j->n_ff, [&](int a, int r, int n) {
        const int e = j->items[a].exp;
        const uint8_t * wg = j->w_gate + (size_t) e * j->gate_nb2 + (size_t) r * j->gate_nb1;
        const uint8_t * wu = j->w_up   + (size_t) e * j->up_nb2   + (size_t) r * j->up_nb1;
        const uint8_t * x  = j->in_vec + (size_t) j->items[a].tok * j->in_vec_row;
        float * dst = j->hid_f32 + (size_t) a * j->n_ff + r;
        for (int k = 0; k < n; k += MOE_FAST_SWIGLU_N) {
            const int chunk = std::min(MOE_FAST_SWIGLU_N, n - k);
            float gv[MOE_FAST_SWIGLU_N] = {}, uv[MOE_FAST_SWIGLU_N] = {}, yv[MOE_FAST_SWIGLU_N];
            for (int c = 0; c < chunk; ++c) {
                j->dot_gate(j->n_embd, &gv[c], 0, wg + (size_t) (k + c) * j->gate_nb1, 0, x, 0, 1);
                j->dot_up  (j->n_embd, &uv[c], 0, wu + (size_t) (k + c) * j->up_nb1,   0, x, 0, 1);
            }
            // full SIMD width also for the tail, so the result matches ggml_compute_forward_swiglu_f32 bit for bit
            ggml_vec_swiglu_f32(MOE_FAST_SWIGLU_N, yv, gv, uv);
            memcpy(dst + k, yv, (size_t) chunk * sizeof(float));
        }
    });
}

static void moe_fast_phase2(int ith, int nth, void * ptr) {
    const auto * j = (const ggml_cpu_moe_fast_job *) ptr;
    moe_fast_for_rows(ith, nth, j->n_active, j->n_embd, [&](int a, int r, int n) {
        const int row = j->items[a].tok * j->n_used + j->items[a].slot;
        const uint8_t * wd = j->w_down + (size_t) j->items[a].exp * j->down_nb2 + (size_t) r * j->down_nb1;
        const uint8_t * h  = j->hid_vec + (size_t) a * j->hid_vec_row;
        float * dst = j->out + (size_t) row * j->n_embd + r;
        for (int k = 0; k < n; ++k) {
            j->dot_down(j->n_ff, dst + k, 0, wd + (size_t) k * j->down_nb1, 0, h, 0, 1);
        }
    });
}

// the rows of src (n values each) in type: src itself for F32, else converted into buf; used selects the rows, nullptr for all
static const uint8_t * moe_fast_vec_rows(ggml_type type, const float * src, int n_rows, int n, const bool * used,
        std::vector<uint8_t> & buf, size_t & row_size) {
    if (type == GGML_TYPE_F32) {
        row_size = (size_t) n * sizeof(float);
        return (const uint8_t *) src;
    }
    row_size = ggml_row_size(type, n);
    if (buf.size() < (size_t) n_rows * row_size) {
        buf.resize((size_t) n_rows * row_size);
    }
    const auto from_float = ggml_get_type_traits_cpu(type)->from_float;
    for (int i = 0; i < n_rows; ++i) {
        if (used == nullptr || used[i]) {
            from_float(src + (size_t) i * n, buf.data() + (size_t) i * row_size, n);
        }
    }
    return buf.data();
}

static void * ggml_backend_cpu_moe_fast_init(int n_threads) {
    ggml_cpu_init();
    auto * pool = new ggml_cpu_moe_fast();
    pool->resize(n_threads);
    return pool;
}

static void ggml_backend_cpu_moe_fast_free(void * handle) {
    delete (ggml_cpu_moe_fast *) handle;
}

static bool ggml_backend_cpu_moe_fast_run(
        void * handle, int n_threads,
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        const float * input, const int32_t * host_ids, int n_used, int n_tokens, float * out) {
    if (handle == nullptr || w_gate == nullptr || w_up == nullptr || w_down == nullptr || n_tokens <= 0 || n_tokens > MOE_FAST_MAX_TOKENS) {
        return false;
    }
    const auto * tr_gate = ggml_get_type_traits_cpu(w_gate->type);
    const auto * tr_up   = ggml_get_type_traits_cpu(w_up->type);
    const auto * tr_down = ggml_get_type_traits_cpu(w_down->type);
    if (tr_gate->vec_dot == nullptr || tr_up->vec_dot == nullptr || tr_down->vec_dot == nullptr ||
            tr_gate->vec_dot_type != tr_up->vec_dot_type) {
        return false;
    }
    const ggml_type in_qtype  = tr_gate->vec_dot_type;
    const ggml_type hid_qtype = tr_down->vec_dot_type;
    const auto * tr_in  = ggml_get_type_traits_cpu(in_qtype);
    const auto * tr_hid = ggml_get_type_traits_cpu(hid_qtype);
    if ((in_qtype != GGML_TYPE_F32 && tr_in->from_float == nullptr) ||
            (hid_qtype != GGML_TYPE_F32 && tr_hid->from_float == nullptr)) {
        return false;
    }
    const int n_embd = (int) w_gate->ne[0];
    const int n_ff   = (int) w_gate->ne[1];
    if (w_up->ne[0] != n_embd || w_up->ne[1] != n_ff || w_down->ne[0] != n_ff || w_down->ne[1] != n_embd ||
            w_gate->nb[0] != ggml_type_size(w_gate->type) ||
            w_up->nb[0]   != ggml_type_size(w_up->type)   ||
            w_down->nb[0] != ggml_type_size(w_down->type)) {
        return false;
    }

    ggml_cpu_moe_fast_job job{};
    bool tok_used[MOE_FAST_MAX_TOKENS] = { false };
    for (int tok = 0; tok < n_tokens; ++tok) {
        for (int slot = 0; slot < n_used; ++slot) {
            const int32_t e = host_ids[tok * n_used + slot];
            if (e >= 0) {
                if (job.n_active >= MOE_FAST_MAX_ITEMS) {
                    return false;
                }
                job.items[job.n_active++] = { slot, tok, e };
                tok_used[tok] = true;
            }
        }
    }
    if (job.n_active == 0) {
        return true;
    }
    // the items of one expert read its weights one after another
    std::sort(job.items, job.items + job.n_active, [](const ggml_cpu_moe_fast_job::item & a, const ggml_cpu_moe_fast_job::item & b) {
        return a.exp < b.exp;
    });

    auto * pool = (ggml_cpu_moe_fast *) handle;
    pool->resize(n_threads);
    if (pool->hid_f32.size() < (size_t) job.n_active * n_ff) {
        pool->hid_f32.resize((size_t) job.n_active * n_ff);
    }

    job.w_gate   = (const uint8_t *) w_gate->data;
    job.w_up     = (const uint8_t *) w_up->data;
    job.w_down   = (const uint8_t *) w_down->data;
    job.gate_nb1 = w_gate->nb[1]; job.gate_nb2 = w_gate->nb[2];
    job.up_nb1   = w_up->nb[1];   job.up_nb2   = w_up->nb[2];
    job.down_nb1 = w_down->nb[1]; job.down_nb2 = w_down->nb[2];
    job.in_vec   = moe_fast_vec_rows(in_qtype, input, n_tokens, n_embd, tok_used, pool->in_vec, job.in_vec_row);
    job.hid_f32  = pool->hid_f32.data();
    job.out      = out;
    job.n_used   = n_used;
    job.n_embd   = n_embd;
    job.n_ff     = n_ff;
    job.dot_gate = tr_gate->vec_dot;
    job.dot_up   = tr_up->vec_dot;
    job.dot_down = tr_down->vec_dot;

    pool->run(moe_fast_phase1, &job);
    job.hid_vec = moe_fast_vec_rows(hid_qtype, job.hid_f32, job.n_active, n_ff, nullptr, pool->hid_vec, job.hid_vec_row);
    pool->run(moe_fast_phase2, &job);
    return true;
}

static void * ggml_backend_cpu_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_set_n_threads") == 0) {
        ggml_backend_set_n_threads_t fct = ggml_backend_cpu_set_n_threads;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        ggml_backend_dev_get_extra_bufts_t fct = ggml_backend_cpu_device_get_extra_buffers_type;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cpu_get_features;
    }
    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) {
        return (void *)ggml_backend_cpu_set_abort_callback;
    }
    if (strcmp(name, "ggml_backend_cpu_numa_init") == 0) {
        return (void *)ggml_numa_init;
    }
    if (strcmp(name, "ggml_backend_cpu_is_numa") == 0) {
        return (void *)ggml_is_numa;
    }
    if (strcmp(name, "ggml_backend_cpu_set_use_ref") == 0) {
        return (void *)ggml_backend_cpu_set_use_ref;
    }

    // threadpool - TODO:  move to ggml-base
    if (strcmp(name, "ggml_threadpool_new") == 0) {
        return (void *)ggml_threadpool_new;
    }
    if (strcmp(name, "ggml_threadpool_free") == 0) {
        return (void *)ggml_threadpool_free;
    }
    if (strcmp(name, "ggml_threadpool_pause") == 0) {
        return (void *)ggml_threadpool_pause;
    }
    if (strcmp(name, "ggml_backend_cpu_set_threadpool") == 0) {
        return (void *)ggml_backend_cpu_set_threadpool;
    }
    if (strcmp(name, "ggml_backend_cpu_moe_fast_init") == 0) {
        return (void *)ggml_backend_cpu_moe_fast_init;
    }
    if (strcmp(name, "ggml_backend_cpu_moe_fast_free") == 0) {
        return (void *)ggml_backend_cpu_moe_fast_free;
    }
    if (strcmp(name, "ggml_backend_cpu_moe_fast_run") == 0) {
        return (void *)ggml_backend_cpu_moe_fast_run;
    }

    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_cpu_reg_i = {
    /* .get_name         = */ ggml_backend_cpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_cpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_cpu_reg_get_device,
    /* .get_proc_address = */ ggml_backend_cpu_get_proc_address,
};

ggml_backend_reg_t ggml_backend_cpu_reg(void) {
    // init CPU feature detection
    ggml_cpu_init();

    static struct ggml_backend_reg ggml_backend_cpu_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_cpu_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_cpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cpu_reg)
