// Backends can keep the launches of a graph and run them again (command graphs of SYCL, CUDA graphs). These tests compute a graph
// until its launches are kept, then change something that the graph itself does not show: another graph uses the same weight, or
// needs more memory in the backend, a weight is freed and another one gets its address, or a weight gets new data. Each run must still be right.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// more runs than a backend needs to keep the launches of a graph
static constexpr int RUNS = 6;

enum side { DEVICE, CPU };

enum result { FAIL, OK, NOT_SUPPORTED };

struct backends {
    ggml_backend_ptr on[2];
};

static std::vector<float> random_floats(std::mt19937 & rng, size_t n) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> data(n);
    std::generate(data.begin(), data.end(), [&] { return uniform(rng); });
    return data;
}

static ggml_context_ptr new_context() {
    return ggml_context_ptr(ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
}

// the same weight in both memories
struct weight {
    ggml_context_ptr        ctx[2];
    ggml_backend_buffer_ptr buf[2];
    ggml_tensor *           on[2];

    weight(const backends & b, ggml_type type, int64_t n_in, int64_t n_out, int64_t n_expert = 1) {
        for (const side s : { DEVICE, CPU }) {
            ctx[s] = new_context();
            on[s]  = ggml_new_tensor_3d(ctx[s].get(), type, n_in, n_out, n_expert);
            buf[s].reset(ggml_backend_alloc_ctx_tensors(ctx[s].get(), b.on[s].get()));
            ggml_backend_buffer_set_usage(buf[s].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        fill(n_in + n_out);
    }

    void fill(uint32_t seed) {
        const ggml_tensor *      t = on[CPU];
        std::mt19937             rng(seed);
        const std::vector<float> data = random_floats(rng, ggml_nelements(t));
        const std::vector<float> importance(t->ne[0], 1.0f);
        std::vector<uint8_t>     packed(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, data.data(), packed.data(), 0, ggml_nrows(t), t->ne[0], importance.data());
        for (const side s : { DEVICE, CPU }) {
            ggml_backend_tensor_set(on[s], packed.data(), 0, packed.size());
        }
    }
};

// the same graph in both memories, with new inputs for each run
struct graph {
    // the inputs of one side, in the order in which the builder asks for them
    struct inputs {
        ggml_context * ctx;
        side           on;

        using fill_t = std::function<void(ggml_tensor *, std::mt19937 &)>;
        std::vector<std::pair<ggml_tensor *, fill_t>> all;

        ggml_tensor * add(ggml_tensor * t, fill_t fill) {
            all.emplace_back(t, std::move(fill));
            return t;
        }

        ggml_tensor * floats(int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
            return add(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2), [](ggml_tensor * t, std::mt19937 & rng) {
                ggml_backend_tensor_set(t, random_floats(rng, ggml_nelements(t)).data(), 0, ggml_nbytes(t));
            });
        }

        // each row has different numbers below limit
        ggml_tensor * picks(int64_t ne0, int64_t ne1, int32_t limit) {
            return add(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ne0, ne1), [limit](ggml_tensor * t, std::mt19937 & rng) {
                std::vector<int32_t> all(limit), data;
                std::iota(all.begin(), all.end(), 0);
                for (int64_t row = 0; row < t->ne[1]; ++row) {
                    for (int64_t i = 0; i < t->ne[0]; ++i) {
                        std::swap(all[i], all[i + rng() % (limit - i)]);
                    }
                    data.insert(data.end(), all.begin(), all.begin() + t->ne[0]);
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            });
        }

        ggml_tensor * numbers(int64_t ne0, int64_t ne1) {
            return add(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ne0, ne1), [](ggml_tensor * t, std::mt19937 &) {
                std::vector<int32_t> data(ggml_nelements(t));
                std::iota(data.begin(), data.end(), 0);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            });
        }
    };

    using build_t = std::function<ggml_tensor *(ggml_context *, inputs &)>;

    const backends &        b;
    ggml_context_ptr        ctx[2];
    ggml_backend_buffer_ptr buf[2];
    ggml_cgraph *           gf[2];
    ggml_tensor *           out[2];
    std::vector<inputs>     in;
    int                     n_runs    = 0;
    bool                    supported = true;

    graph(const backends & b, const build_t & build) : b(b) {
        for (const side s : { DEVICE, CPU }) {
            ctx[s] = new_context();
            in.push_back({ ctx[s].get(), s, {} });
            gf[s]  = ggml_new_graph(ctx[s].get());
            out[s] = build(ctx[s].get(), in[s]);
            ggml_build_forward_expand(gf[s], out[s]);
            for (int i = 0; i < ggml_graph_n_nodes(gf[s]); ++i) {
                supported &= ggml_backend_supports_op(b.on[s].get(), ggml_graph_node(gf[s], i));
            }
            buf[s].reset(ggml_backend_alloc_ctx_tensors(ctx[s].get(), b.on[s].get()));
        }
    }

    void start() {
        for (const side s : { DEVICE, CPU }) {
            std::mt19937 rng(n_runs);
            for (auto & [t, fill] : in[s].all) {
                fill(t, rng);
            }
            ggml_backend_graph_compute_async(b.on[s].get(), gf[s]);
        }
        ++n_runs;
    }

    bool right() {
        std::vector<uint8_t> data[2];
        for (const side s : { DEVICE, CPU }) {
            ggml_backend_synchronize(b.on[s].get());
            data[s].resize(ggml_nbytes(out[s]));
            ggml_backend_tensor_get(out[s], data[s].data(), 0, data[s].size());
        }
        if (out[DEVICE]->type != GGML_TYPE_F32) {
            return data[DEVICE] == data[CPU];
        }
        const auto * a     = reinterpret_cast<const float *>(data[DEVICE].data());
        const auto * e     = reinterpret_cast<const float *>(data[CPU].data());
        double       error = 0.0;
        double       size  = 0.0;
        for (int64_t i = 0; i < ggml_nelements(out[CPU]); ++i) {
            error += (double) (a[i] - e[i]) * (a[i] - e[i]);
            size  += (double) e[i] * e[i];
        }
        return error <= 1e-3 * size;  // false for a NaN
    }

    // name: of the graph in the message about a wrong run
    bool run(const char * name, int n = RUNS) {
        for (int i = 0; i < n; ++i) {
            start();
            if (!right()) {
                printf("%s is wrong in run %d ", name, n_runs);
                return false;
            }
        }
        return true;
    }
};

// a weight, or the weights of some experts, times many and times few vectors
struct weight_with_graphs {
    static constexpr int N_EXPERT = 8;

    weight       w;
    const bool   experts;
    graph        many;
    graph        few;

    weight_with_graphs(const backends & b, ggml_type type, bool experts) :
        w(b, type, 512, 256, experts ? N_EXPERT : 1), experts(experts), many(b, multiply(512)), few(b, multiply(4)) {}

    graph::build_t multiply(int n_tokens) const {
        return [this, n_tokens](ggml_context * ctx, graph::inputs & in) {
            return experts ? ggml_mul_mat_id(ctx, w.on[in.on], in.floats(512, 1, n_tokens), in.picks(2, n_tokens, N_EXPERT)) :
                             ggml_mul_mat(ctx, w.on[in.on], in.floats(512, n_tokens));
        };
    }

    bool supported() const { return many.supported && few.supported; }
};

// The kernels for a few vectors can want another layout of the weight than the launches that are kept for many vectors.
static result test_weight_of_two_graphs(const backends & b, ggml_type type, bool experts, bool many_first) {
    weight_with_graphs g(b, type, experts);
    if (!g.supported()) {
        return NOT_SUPPORTED;
    }
    const bool ok = many_first ? g.many.run("many") && g.few.run("few") && g.many.run("many") && g.few.run("few") :
                                 g.few.run("few") && g.many.run("many") && g.few.run("few") && g.many.run("many");
    return ok ? OK : FAIL;
}

// A weight can get the address of a freed one that had another layout.
static result test_weight_at_a_freed_address(const backends & b, ggml_type type) {
    for (int i = 0; i < 3; ++i) {
        weight_with_graphs g(b, type, false);
        if (!g.many.run("many") || !g.few.run("few") || !g.many.run("many")) {
            return FAIL;
        }
    }
    return OK;
}

// Nothing that a backend has made of the old data of a weight can be used for the new data.
static result test_new_data_in_a_weight(const backends & b, ggml_type type, bool experts) {
    weight_with_graphs g(b, type, experts);
    if (!g.supported()) {
        return NOT_SUPPORTED;
    }
    for (const uint32_t seed : { 1, 2, 3 }) {
        g.w.fill(seed);
        if (!g.few.run("few") || !g.many.run("many")) {
            return FAIL;
        }
    }
    return OK;
}

// The best output for a row of the output matrix is this row. A backend can keep a sketch of the matrix to find it.
static result test_new_data_in_the_output_matrix(const backends & b) {
    constexpr int n_vocab = 8192;
    weight        w(b, GGML_TYPE_Q6_K, 2048, n_vocab);
    graph         best(b, [&](ggml_context * ctx, graph::inputs & in) {
        ggml_tensor * rows = ggml_get_rows(ctx, w.on[in.on], in.picks(8, 1, n_vocab));
        return ggml_argmax(ctx, ggml_mul_mat(ctx, w.on[in.on], rows));
    });
    if (!best.supported) {
        return NOT_SUPPORTED;
    }
    for (const uint32_t seed : { 1, 2, 3 }) {
        w.fill(seed);
        if (!best.run("best")) {
            return FAIL;
        }
    }
    return OK;
}

// Takes memory that the backend has freed. A late use of the freed memory shows as a wrong result or as a change in here.
struct other_memory {
    ggml_context_ptr        ctx = new_context();
    ggml_backend_buffer_ptr buf;
    std::vector<int32_t>    data;

    other_memory(const backends & b, size_t n) : data(n, -1) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), b.on[DEVICE].get()));
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }

    bool unchanged() {
        ggml_tensor *        t = ggml_get_first_tensor(ctx.get());
        std::vector<int32_t> now(data.size());
        ggml_backend_tensor_get(t, now.data(), 0, ggml_nbytes(t));
        return now == data;
    }
};

// The memory that the backend has for an operation can become too small. The graphs that are kept still use the old memory.
static result test_memory_of_a_larger_graph(const backends & b) {
    constexpr int n_top   = 128;
    constexpr int n_group = 32;
    const auto    rows    = [&](int n_blocks, int n_tokens) {
        return [=](ggml_context * ctx, graph::inputs & in) {
            ggml_tensor * args[] = { in.picks(n_top, n_tokens, n_blocks), nullptr, in.numbers(4, n_blocks), nullptr };
            ggml_tensor * out    = ggml_custom_4d(ctx, GGML_TYPE_I32, n_group * n_top * 4, (n_tokens + n_group - 1) / n_group, 1, 1, args, 4, nullptr,
                                                  GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
            const int32_t params[] = { n_blocks * 4, n_group, 4 };
            memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
            return out;
        };
    };
    graph many(b, rows(98304, 64 * n_group));
    graph few(b, rows(102400, 4));
    graph larger(b, rows(102400, 128 * n_group));
    if (!many.supported || !few.supported || !larger.supported) {
        return NOT_SUPPORTED;
    }
    if (!many.run("many") || !few.run("few") || !larger.run("larger", 1)) {
        return FAIL;
    }
    other_memory other(b, 64 * 98304);
    return few.run("few") && many.run("many") && other.unchanged() ? OK : FAIL;
}

// more graphs than a backend keeps
static result test_many_graphs(const backends & b) {
    std::vector<std::unique_ptr<graph>> graphs;
    for (int i = 0; i < 100; ++i) {
        graphs.push_back(std::make_unique<graph>(b, [&](ggml_context * ctx, graph::inputs & in) {
            ggml_tensor * x = in.floats(256 + i, 256);
            return ggml_mul_mat(ctx, x, in.floats(256 + i, 16));
        }));
    }
    for (int i = 0; i < 2; ++i) {
        for (auto & g : graphs) {
            if (!g->run("graph")) {
                return FAIL;
            }
        }
    }
    return OK;
}

static bool test_device(ggml_backend_dev_t dev) {
    backends b;
    b.on[DEVICE].reset(ggml_backend_dev_init(dev, nullptr));
    b.on[CPU].reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));

    int        n_failed = 0;
    const auto check    = [&](const std::string & name, result r) {
        printf("  %s: %s\n", name.c_str(), r == OK ? "OK" : r == FAIL ? "FAIL" : "not supported");
        fflush(stdout);
        n_failed += r == FAIL;
    };

    printf("%s\n", ggml_backend_dev_name(dev));
    for (const ggml_type type : {
             GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
             GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
             GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_BF16, GGML_TYPE_F16,
         }) {
        for (const bool experts : { false, true }) {
            for (const bool many_first : { true, false }) {
                check(std::string("weight of two graphs, ") + ggml_type_name(type) + (experts ? ", experts" : "") + (many_first ? ", many tokens first" : ""),
                      test_weight_of_two_graphs(b, type, experts, many_first));
            }
            check(std::string("new data in a weight, ") + ggml_type_name(type) + (experts ? ", experts" : ""), test_new_data_in_a_weight(b, type, experts));
        }
    }
    check("new data in the output matrix", test_new_data_in_the_output_matrix(b));
    check("memory of a larger graph", test_memory_of_a_larger_graph(b));
    check("weight at a freed address", test_weight_at_a_freed_address(b, GGML_TYPE_Q8_0));
    check("many graphs", test_many_graphs(b));
    return n_failed == 0;
}

int main() {
    // the SYCL backend keeps launches only with this setting
#ifdef _WIN32
    _putenv_s("GGML_SYCL_ENABLE_GRAPH", "1");
#else
    setenv("GGML_SYCL_ENABLE_GRAPH", "1", 1);
#endif
    ggml_backend_load_all();

    bool ok = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            ok &= test_device(dev);
        }
    }
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
