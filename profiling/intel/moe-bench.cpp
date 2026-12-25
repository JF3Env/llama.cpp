// The MoE kernels of the SYCL backend (moe-tiles-kernels.hpp) alone, on random weights of the size of Qwen4-35B-A3B, with a check against plain loops in double precision.
//
// Build: icpx -fsycl -O2 -std=c++20 -DGGML_COMMON_DECL_SYCL -Wno-nested-anon-types -I ggml/include -I ggml/src -I ggml/src/ggml-sycl profiling/intel/moe-bench.cpp -L BUILD/bin -lggml-base -o moe-bench
// Run:   moe-bench [tokens] [experts that the tokens use together] [type of gate and up] [type of down]
//
// More than 8 tokens take the path of a prompt, where the sum over the experts is a launch of its own that is not here.

#include "ggml.h"
#include "moe-tiles-kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ggml_sycl_tiles;

static constexpr int N_EMBD    = 2048;
static constexpr int N_FF      = 512;
static constexpr int N_EXPERTS = 256;
static constexpr int N_USED    = 8;
static constexpr int N_LAYERS  = 40;

struct bench {
    sycl::queue  q{ sycl::gpu_selector_v, { sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{} } };
    std::mt19937 rng{ 1 };
    int          n_tokens;
    int          n_distinct;

    bool small() const { return n_tokens <= MAX_TOKENS; }
    int  n_pairs() const { return n_tokens * N_USED; }

    // a run is a chain of layers as in a real graph: a GPU that waits lowers its clock
    struct layer {
        std::vector<float>   x_host, weights_host;
        std::vector<int32_t> ids_host;

        float *         x;
        float *         weights;
        int32_t *       ids;
        chunk_table *   table;
        int32_t *       chunks;
        int32_t *       pairs;
        int             n_chunks;
        packed_block *  packed;
        packed_halves * hidden;
        float *         out;
    };

    std::vector<layer> layers;

    template <typename T> T * to_device(const std::vector<T> & v) {
        T * p = sycl::malloc_device<T>(v.size(), q);
        q.copy(v.data(), p, v.size()).wait();
        return p;
    }

    template <typename block_q_t> block_q_t * to_tiles(const std::vector<block_q_t> & weights, int n_per_row) {
        block_q_t * gguf  = to_device(weights);
        block_q_t * tiles = sycl::malloc_device<block_q_t>(weights.size(), q);
        launch_to_tiles(q, gguf, tiles, weights.size() * QK_K / n_per_row, n_per_row / QK_K);
        q.wait();
        sycl::free(gguf, q);
        return tiles;
    }

    // Every token uses N_USED different experts, together they use n_distinct. Some experts are more popular than others.
    std::vector<int32_t> random_ids() {
        std::vector<int> pool(N_EXPERTS);
        std::iota(pool.begin(), pool.end(), 0);
        std::shuffle(pool.begin(), pool.end(), rng);
        std::vector<int32_t> ids;
        std::vector<int>     users(n_distinct, 0);
        for (int t = 0; t < n_tokens; ++t) {
            // the last tokens take the experts that nobody uses yet
            const bool                       fill = std::count(users.begin(), users.end(), 0) >= (n_tokens - t - 1) * N_USED;
            std::vector<std::pair<int, int>> order;
            for (int e = 0; e < n_distinct; ++e) {
                order.push_back({ fill && users[e] == 0 ? -1 : e / 8 * 4 + (int) (rng() % 16), e });
            }
            std::sort(order.begin(), order.end());
            for (int slot = 0; slot < N_USED; ++slot) {
                ++users[order[slot].second];
                ids.push_back(pool[order[slot].second]);
            }
        }
        return ids;
    }

    void create_layer() {
        layer                           l;
        std::normal_distribution<float> normal;
        l.ids_host = random_ids();
        l.x_host.resize(n_tokens * N_EMBD);
        l.weights_host.resize(std::max(n_pairs(), MAX_PAIRS));
        std::generate(l.x_host.begin(), l.x_host.end(), [&] { return normal(rng); });
        std::generate(l.weights_host.begin(), l.weights_host.end(), [&] { return small() ? std::abs(normal(rng)) / N_USED : 1.0f; });

        std::map<int32_t, std::vector<int>> users;
        for (int p = 0; p < n_pairs(); ++p) {
            users[l.ids_host[p]].push_back(p);
        }
        std::vector<int32_t> chunks, pairs;
        for (const auto & [expert, list] : users) {
            for (size_t at = 0; at < list.size(); at += MAX_CHUNK) {
                const int first = pairs.size() / 2;
                for (size_t k = at; k < std::min(list.size(), at + MAX_CHUNK); ++k) {
                    pairs.insert(pairs.end(), { list[k] % N_USED, list[k] / N_USED });
                }
                chunks.insert(chunks.end(), { expert, first, (int32_t) pairs.size() / 2 });
            }
        }
        l.n_chunks = chunks.size() / 3;
        pairs.resize(pairs.size() + 2 * MAX_CHUNK);

        l.x       = to_device(l.x_host);
        l.weights = to_device(l.weights_host);
        l.ids     = to_device(l.ids_host);
        l.chunks  = to_device(chunks);
        l.pairs   = to_device(pairs);
        l.table   = sycl::malloc_device<chunk_table>(1, q);
        l.packed  = sycl::malloc_device<packed_block>(n_tokens * N_EMBD / QK_K, q);
        l.hidden  = sycl::malloc_device<packed_halves>(n_pairs() * N_FF / QK_K, q);
        l.out     = sycl::malloc_device<float>((size_t) (small() ? n_tokens : n_pairs()) * N_EMBD, q);
        layers.push_back(l);
    }

    // random bytes, and 16-bit scales of a sensible size
    template <typename block_q_t> std::vector<block_q_t> random_weights(int n_rows, int n_per_row) {
        std::vector<block_q_t> blocks((size_t) N_EXPERTS * n_rows * n_per_row / QK_K);
        uint64_t *             words = reinterpret_cast<uint64_t *>(blocks.data());
        std::mt19937_64        bytes{ rng() };
        for (size_t i = 0; i < blocks.size() * sizeof(block_q_t) / 8; ++i) {
            words[i] = bytes();
        }
        for (block_q_t & b : blocks) {
            const float scale = 1e-4f * (1.0f + rng() % 64 / 64.0f);
            if constexpr (std::is_same_v<block_q_t, block_q6_K>) {
                b.d = scale;
            } else {
                b.dm = { scale, 15 * scale };
            }
        }
        return blocks;
    }

    // rows of an expert as floats
    template <typename block_q_t> static std::vector<float> dequantized(const std::vector<block_q_t> & w, ggml_type type, int expert) {
        const size_t       n = w.size() / N_EXPERTS;
        std::vector<float> f(n * QK_K);
        ggml_get_type_traits(type)->to_float(w.data() + expert * n, f.data(), f.size());
        return f;
    }

    static std::vector<double> product(const std::vector<float> & w, const double * x, int n_rows, int n_per_row) {
        std::vector<double> y(n_rows, 0.0);
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < n_per_row; ++c) {
                y[r] += w[(size_t) r * n_per_row + c] * x[c];
            }
        }
        return y;
    }

    // the largest error over the largest value, for the first tokens of a layer: of the hidden values and of the output
    template <typename gate_q, typename down_q>
    void check(const layer & l, const std::vector<gate_q> & gate, const std::vector<gate_q> & up, const std::vector<down_q> & down, ggml_type gate_type, ggml_type down_type) {
        const int                  n = std::min(n_tokens, 8);
        std::vector<packed_halves> hidden(n * N_USED * N_FF / QK_K);
        std::vector<float>         out((small() ? n : n * N_USED) * N_EMBD);
        q.copy(l.hidden, hidden.data(), hidden.size()).wait();
        q.copy(l.out, out.data(), out.size()).wait();
        double error[2] = {}, peak[2] = {};
        const auto compare = [&](int k, double got, double want) {
            error[k] = std::max(error[k], std::abs(got - want));
            peak[k]  = std::max(peak[k], std::abs(want));
        };
        for (int t = 0; t < n; ++t) {
            std::vector<double> x(l.x_host.begin() + t * N_EMBD, l.x_host.begin() + (t + 1) * N_EMBD), sum(N_EMBD, 0.0);
            for (int slot = 0; slot < N_USED; ++slot) {
                const int           p      = t * N_USED + slot;
                const int           expert = l.ids_host[p];
                const float         weight = l.weights_host[p];
                std::vector<double> h      = product(dequantized(gate, gate_type, expert), x.data(), N_FF, N_EMBD);
                std::vector<double> u      = product(dequantized(up, gate_type, expert), x.data(), N_FF, N_EMBD);
                for (int i = 0; i < N_FF; ++i) {
                    h[i] = h[i] / (1.0 + std::exp(-h[i])) * u[i];
                    const packed_halves & b     = hidden[p * N_FF / QK_K + i / QK_K];
                    const auto &          bytes = b.bytes[i % QK_K / SEGMENT][i / HALF % 2];
                    compare(0, (double) b.scale[i % QK_K / HALF] * (256 * bytes[0][i % SEGMENT] + bytes[1][i % SEGMENT]), h[i] * weight);
                }
                std::vector<double> y = product(dequantized(down, down_type, expert), h.data(), N_EMBD, N_FF);
                for (int i = 0; i < N_EMBD; ++i) {
                    sum[i] += y[i] * weight;
                    if (!small()) {
                        compare(1, out[(size_t) p * N_EMBD + i], y[i]);
                    }
                }
            }
            for (int i = 0; small() && i < N_EMBD; ++i) {
                compare(1, out[(size_t) t * N_EMBD + i], sum[i]);
            }
        }
        std::printf("error    %.1e of the hidden values, %.1e of the output\n", error[0] / peak[0], error[1] / peak[1]);
    }

    // an idle GPU needs some 100 ms of work to reach its full clock, and the queue must not run dry after it
    void warm_up() {
        uint32_t * p = reinterpret_cast<uint32_t *>(layers.front().out);
        for (int i = 0; i < 40; ++i) {
            launch<128>(q, sycl::range<1>(4096), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
                simd<uint32_t, 16> v(it.get_global_id(0), 1);
                for (int k = 0; k < 400000; ++k) {
                    v = v * 1664525u + 1013904223u;
                }
                block_store<uint32_t, 16>(p, v);
            });
        }
    }

    static double seconds(const sycl::event & first, const sycl::event & last) {
        return 1e-9 * (last.get_profiling_info<sycl::info::event_profiling::command_end>() - first.get_profiling_info<sycl::info::event_profiling::command_start>());
    }

    static double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    template <typename gate_q, typename down_q> void run(ggml_type gate_type, ggml_type down_type) {
        using gate_t = typename tile_of<gate_q>::type;
        using down_t = typename tile_of<down_q>::type;

        for (int i = 0; i < N_LAYERS; ++i) {
            create_layer();
        }
        const std::vector<gate_q> gate_host = random_weights<gate_q>(N_FF, N_EMBD), up_host = random_weights<gate_q>(N_FF, N_EMBD);
        const std::vector<down_q> down_host = random_weights<down_q>(N_EMBD, N_FF);
        gate_q *                  gate_data = to_tiles(gate_host, N_EMBD);
        gate_q *                  up_data   = to_tiles(up_host, N_EMBD);
        down_q *                  down_data = to_tiles(down_host, N_FF);
        const size_t       gate_stride = sizeof(gate_q) * gate_host.size() / N_EXPERTS, down_stride = sizeof(down_q) * down_host.size() / N_EXPERTS;
        const auto   tiles       = [](auto * data, size_t bytes, int n_rows, int n_per_row) {
            return expert_tiles{ reinterpret_cast<const uint8_t *>(data), bytes, bytes / (n_rows / ROWS), n_rows / ROWS, n_per_row / QK_K };
        };
        const expert_tiles gate = tiles(gate_data, gate_stride, N_FF, N_EMBD);
        const expert_tiles up   = tiles(up_data, gate_stride, N_FF, N_EMBD);
        const expert_tiles down = tiles(down_data, down_stride, N_EMBD, N_FF);

        const char *        names[] = { "pack", "glu", "down" };
        std::vector<double> times[3], chain;
        double              n_chunks = 0;
        warm_up();
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<sycl::event> events;
            for (const layer & l : layers) {
                const token_rows x{ reinterpret_cast<uint8_t *>(l.x), N_EMBD * sizeof(float), N_EMBD * sizeof(float), 1 };
                const token_rows y{ reinterpret_cast<uint8_t *>(l.out), N_EMBD * sizeof(float), N_USED * N_EMBD * sizeof(float), N_USED };
                const expert_ids ids{ l.ids, N_USED * sizeof(int32_t), N_USED, n_tokens };
                if (small()) {
                    events.push_back(launch_pack(q, x, N_EMBD / QK_K, l.packed, ids, l.weights, nullptr, l.table));
                    events.push_back(launch_glu<gate_t>(q, gate, up, l.packed, small_batch{ l.table, ids }, l.hidden));
                    events.push_back(launch_down_sum<down_t>(q, down, l.hidden, l.table, ids, l.out));
                } else {
                    const large_batch batch{ l.chunks, l.pairs, l.n_chunks, N_USED };
                    events.push_back(launch_pack(q, x, n_tokens, N_EMBD / QK_K, l.packed));
                    events.push_back(launch_glu<gate_t>(q, gate, up, l.packed, batch, l.hidden));
                    events.push_back(launch_down<down_t>(q, down, l.hidden, N_USED, batch, N_USED, y));
                }
                n_chunks += l.n_chunks / (3.0 * N_LAYERS);
            }
            q.wait();
            for (size_t i = 0; i < events.size(); ++i) {
                times[i % 3].push_back(seconds(events[i], events[i]));
            }
            chain.push_back(seconds(events.front(), events.back()) / N_LAYERS);
        }
        const double bytes[] = { 0.0, 2.0 * gate_stride, 1.0 * down_stride };
        std::printf("%s, %d tokens, %.0f chunks, gate and up %s, down %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(), n_tokens, n_chunks, ggml_type_name(gate_type), ggml_type_name(down_type));
        for (int k = 0; k < 3; ++k) {
            const double t = median(times[k]);
            std::printf("%-8s %7.1f us  %6.1f GB/s\n", names[k], 1e6 * t, 1e-9 * bytes[k] * n_chunks / t);
        }
        std::printf("layer    %7.1f us\n", 1e6 * median(chain));
        check(layers.back(), gate_host, up_host, down_host, gate_type, down_type);
    }

    template <typename gate_q> void run(ggml_type gate_type, const std::string & down) {
        if (down == "q4_k") {
            run<gate_q, block_q4_K>(gate_type, GGML_TYPE_Q4_K);
        } else if (down == "q5_k") {
            run<gate_q, block_q5_K>(gate_type, GGML_TYPE_Q5_K);
        } else {
            run<gate_q, block_q6_K>(gate_type, GGML_TYPE_Q6_K);
        }
    }
};

int main(int argc, char ** argv) {
    bench b;
    b.n_tokens               = argc > 1 ? std::atoi(argv[1]) : 8;
    b.n_distinct             = argc > 2 ? std::atoi(argv[2]) : 31;
    const std::string gate_q = argc > 3 ? argv[3] : "q4_k", down_q = argc > 4 ? argv[4] : "q6_k";
    if (b.n_tokens < 1 || b.n_distinct < N_USED || b.n_distinct > std::min(N_EXPERTS, b.n_pairs())) {
        std::fprintf(stderr, "%d tokens cannot use %d experts\n", b.n_tokens, b.n_distinct);
        return 1;
    }
    if (gate_q == "q5_k") {
        b.run<block_q5_K>(GGML_TYPE_Q5_K, down_q);
    } else {
        b.run<block_q4_K>(GGML_TYPE_Q4_K, down_q);
    }
    return 0;
}
