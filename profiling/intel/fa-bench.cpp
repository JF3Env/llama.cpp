// Time the flash attention kernel of one backend.
// Usage: fa-bench <backend> <n_kv> <head,queries,type_K,type_V>...
// The output lines have the format of test-backend-ops perf, so perf-compare.py can read them.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t N_HEAD    = 8;
static constexpr int64_t SAMPLE_US = 30 * 1000;
static constexpr int     N_SAMPLES = 9;

static ggml_type type_from_name(const char * name) {
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const char * type_name = ggml_type_name((ggml_type) i);
        if (type_name && strcmp(type_name, name) == 0) {
            return (ggml_type) i;
        }
    }
    fprintf(stderr, "unknown type %s\n", name);
    exit(1);
}

static void set_random(ggml_tensor * t) {
    static std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> values(ggml_nelements(t));
    std::generate(values.begin(), values.end(), [&] { return dist(rng); });

    std::vector<char> data(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) {
        memcpy(data.data(), values.data(), data.size());
    } else {
        ggml_quantize_chunk(t->type, values.data(), data.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
    }
    ggml_backend_tensor_set(t, data.data(), 0, data.size());
}

static double run_us(ggml_backend_t backend, ggml_cgraph * gf) {
    const int64_t start = ggml_time_us();
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        exit(1);
    }
    return double(ggml_time_us() - start);
}

static void bench(ggml_backend_t backend, int64_t n_kv, int head, int n_q, const char * name_k, const char * name_v) {
    static constexpr int MAX_NODES = 1024;

    ggml_init_params params = { ggml_tensor_overhead() * 16 + 2 * ggml_graph_overhead_custom(MAX_NODES, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    // the cells of the cache are contiguous, as in llama.cpp
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head, n_q, N_HEAD);
    ggml_tensor * k    = ggml_new_tensor_3d(ctx, type_from_name(name_k), head, N_HEAD, n_kv);
    ggml_tensor * v    = ggml_new_tensor_3d(ctx, type_from_name(name_v), head, N_HEAD, n_kv);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_q);
    ggml_tensor * out  = ggml_flash_attn_ext(ctx, q, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), mask,
                                             1.0f / std::sqrt(float(head)), 0.0f, 0.0f);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buffer, 0);
    for (ggml_tensor * t : { q, k, v }) {
        set_random(t);
    }

    ggml_cgraph * once = ggml_new_graph_custom(ctx, MAX_NODES, false);
    ggml_build_forward_expand(once, out);
    run_us(backend, once); // compiles the kernel
    const double first_us = std::min(run_us(backend, once), run_us(backend, once));

    const int     n_runs = std::clamp(int(SAMPLE_US / first_us), 1, MAX_NODES / 2);
    ggml_cgraph * gf     = ggml_new_graph_custom(ctx, MAX_NODES, false);
    ggml_build_forward_expand(gf, out);
    for (int i = 1; i < n_runs; ++i) {
        ggml_graph_add_node(gf, out);
    }

    std::vector<double> samples(N_SAMPLES);
    for (double & sample : samples) {
        sample = run_us(backend, gf) / n_runs;
    }
    std::sort(samples.begin(), samples.end());

    printf("  FLASH_ATTN_EXT(hsk=%d,nb=%d,kv=%d,type_K=%s,type_V=%s): %d runs - %.2f us/run\n", head, n_q, int(n_kv), name_k, name_v,
           N_SAMPLES * n_runs, samples[N_SAMPLES / 2]);
    fflush(stdout);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <backend> <n_kv> <head,queries,type_K,type_V>...\n", argv[0]);
        return 1;
    }
    ggml_backend_t backend = ggml_backend_init_by_name(argv[1], nullptr);
    if (!backend) {
        fprintf(stderr, "no backend %s\n", argv[1]);
        return 1;
    }
    for (int i = 3; i < argc; ++i) {
        int  head, n_q;
        char name_k[16], name_v[16];
        if (sscanf(argv[i], "%d,%d,%15[^,],%15s", &head, &n_q, name_k, name_v) != 4) {
            fprintf(stderr, "bad case %s\n", argv[i]);
            return 1;
        }
        bench(backend, atoi(argv[2]), head, n_q, name_k, name_v);
    }
    ggml_backend_free(backend);
}
