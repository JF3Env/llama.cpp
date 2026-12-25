// The hyper-connections of the SYCL backend (hyper-connection-kernels.hpp) alone, on random weights: errors against double precision, then the time of a connection with weights that are not in the L2.
//
// Build: icpx -fsycl -O2 -std=c++20 -DGGML_COMMON_DECL_SYCL -Wno-nested-anon-types -I ggml/include -I ggml/src -I ggml/src/ggml-sycl profiling/intel/hyper-connection-bench.cpp -L BUILD/bin -lggml-base -o hyper-connection-bench
// Run:   hyper-connection-bench

#include "hyper-connection-kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using namespace ggml_sycl_hyper_connection;
namespace syclex = sycl::ext::oneapi::experimental;

static constexpr size_t N_WIDE     = STREAMS * N_EMBD;
static constexpr size_t N_ROWS     = N_LOW + N_REST;  // of `down`
static constexpr size_t DOWN_BYTES = N_WIDE * N_ROWS / QK8_0 * sizeof(block_q8_0);
static constexpr size_t UP_BYTES   = N_WIDE * N_LOW / QK8_0 * sizeof(block_q8_0);
static constexpr size_t NEXT_BYTES = 8 << 20;  // a launch behind the connection reads so much, as a dense matrix
static constexpr int    N_LAYERS   = 80;       // more weights than the L2 keeps
static constexpr int    N_CHAIN    = 1000;

struct q8_0_weight {
    size_t                  n_inputs;
    std::vector<block_q8_0> blocks;

    q8_0_weight(std::mt19937 & rng, size_t n_inputs, size_t n_rows, float d) : n_inputs(n_inputs), blocks(n_inputs * n_rows / QK8_0) {
        for (block_q8_0 & b : blocks) {
            const sycl::half h = d * (1.0f + rng() % 1024 / 1024.0f);
            memcpy(&b.d, &h, sizeof(h));
            for (int8_t & v : b.qs) {
                v = rng();
            }
        }
    }

    double dot(size_t row, const std::vector<double> & x) const {
        double sum = 0;
        for (size_t i = 0; i < n_inputs; ++i) {
            const block_q8_0 & b = blocks[(row * n_inputs + i) / QK8_0];
            sycl::half         h;
            memcpy(&h, &b.d, sizeof(h));
            sum += (double) (float) h * b.qs[i % QK8_0] * x[i];
        }
        return sum;
    }
};

struct bench {
    sycl::queue  q{ sycl::gpu_selector_v, sycl::property::queue::in_order{} };
    std::mt19937 rng{ 1 };

    std::vector<float> residual, out, post, gamma;
    q8_0_weight        down{ rng, N_WIDE, N_ROWS, 1e-4f }, up{ rng, N_LOW, N_WIDE, 1e-3f };
    uint8_t *          layers;     // [N_LAYERS]: down, up. The first one has the weights of the check, the others are noise
    uint8_t *          next;       // [N_LAYERS / 2]
    float *            gamma_dev;
    uint32_t *         sink;
    hyper_connection   hc = {};

    template <typename T> T * to_device(const std::vector<T> & v) {
        T * p = sycl::malloc_device<T>(v.size(), q);
        q.copy(v.data(), p, v.size()).wait();
        return p;
    }

    template <typename T> std::vector<T> to_host(const T * p, size_t n) {
        std::vector<T> v(n);
        q.copy(p, v.data(), n).wait();
        return v;
    }

    std::vector<float> random(size_t n, float mean, float deviation) {
        std::normal_distribution<float> normal(mean, deviation);
        std::vector<float>              v(n);
        std::generate(v.begin(), v.end(), [&] { return normal(rng); });
        return v;
    }

    uint8_t * noise(size_t n_bytes) {
        std::vector<uint32_t> v(n_bytes / sizeof(uint32_t));
        std::generate(v.begin(), v.end(), [&] { return rng() & 0xbfffbfff; });  // the scales stay finite
        return reinterpret_cast<uint8_t *>(to_device(v));
    }

    bench() {
        residual  = random(N_WIDE * MAX_TOKENS, 0.0f, 3.0f);
        out       = random(N_EMBD * MAX_TOKENS, 0.0f, 1.0f);
        post      = random(STREAMS * MAX_TOKENS, 0.0f, 0.5f);
        gamma     = random(N_WIDE, 1.0f, 0.2f);
        gamma_dev = to_device(gamma);
        sink      = sycl::malloc_device<uint32_t>(1024 * 16, q);
        layers    = noise(N_LAYERS * (DOWN_BYTES + UP_BYTES));
        next      = noise(N_LAYERS / 2 * NEXT_BYTES);

        const auto to_tiles = [&](const q8_0_weight & w, uint8_t * to) {
            block_q8_0 * gguf = to_device(w.blocks);
            launch_to_tiles(q, gguf, reinterpret_cast<block_q8_0 *>(to), w.blocks.size() * QK8_0 / w.n_inputs, w.n_inputs / QK8_0);
            q.wait();
            sycl::free(gguf, q);
        };
        to_tiles(down, layers);
        to_tiles(up, layers + DOWN_BYTES);

        hc.residual     = to_device(residual);
        hc.out          = to_device(out);
        hc.out_stride   = N_EMBD;
        hc.post         = to_device(post);
        hc.post_stride  = STREAMS;
        hc.factor       = 2.0f;
        hc.x            = sycl::malloc_device<float>(N_WIDE * MAX_TOKENS, q);
        hc.gamma        = gamma_dev;
        hc.eps          = 1e-6f;
        hc.scale        = 0.25f;
        hc.has_rest     = true;
        hc.low          = sycl::malloc_device<float>(N_ROWS * MAX_TOKENS, q);
        hc.low_stride   = N_ROWS;
        hc.mixed        = sycl::malloc_device<float>(N_EMBD * MAX_TOKENS, q);
        hc.mixed_stride = N_EMBD;
        hc.inverse_rms  = sycl::malloc_device<float>(STREAMS * MAX_TOKENS, q);
        hc.low_sums     = sycl::malloc_device<float>(LOW_STRIDE * STREAMS * MAX_TOKENS, q);
    }

    hyper_connection connection(int layer, int n_tokens) const {
        hyper_connection c = hc;
        c.n_tokens         = n_tokens;
        c.down             = layers + layer % N_LAYERS * (DOWN_BYTES + UP_BYTES);
        c.up               = c.down + DOWN_BYTES;
        c.next             = next + layer % (N_LAYERS / 2) * NEXT_BYTES;
        return c;
    }

    void launch_both(const hyper_connection & c) {
        with_constant<MAX_TOKENS>(c.n_tokens, [&](auto tokens) {
            launch_down<tokens>(q, c);
            launch_up<tokens>(q, c);
        });
    }

    void check(int n_tokens, bool update, bool has_rest) {
        hyper_connection c = connection(0, n_tokens);
        c.has_rest         = has_rest;
        if (!update) {
            c.out = nullptr;
            c.x   = const_cast<float *>(c.residual);
        }
        launch_both(c);
        const auto x = to_host<float>(c.x, N_WIDE * n_tokens), low = to_host<float>(c.low, N_ROWS * n_tokens), mixed = to_host<float>(c.mixed, N_EMBD * n_tokens);

        struct error {
            double peak = 0, worst = 0;

            void add(double want, double got) {
                peak  = std::max(peak, std::abs(want));
                worst = std::isfinite(got) ? std::max(worst, std::abs(want - got)) : INFINITY;
            }
        } of_x, of_low, of_rest, of_mixed;

        for (int t = 0; t < n_tokens; ++t) {
            std::vector<double> xn(N_WIDE), v(N_LOW), sum(N_EMBD);
            for (int s = 0; s < STREAMS; ++s) {
                double squares = 0;
                for (int i = 0; i < N_EMBD; ++i) {
                    const size_t at    = (t * STREAMS + s) * N_EMBD + i;
                    const double value = residual[at] + (update ? 2.0 / (1.0 + std::exp(-(double) post[t * STREAMS + s])) * out[t * N_EMBD + i] : 0.0);
                    of_x.add(value, x[at]);
                    squares += value * value;
                    xn[s * N_EMBD + i] = value * gamma[s * N_EMBD + i];
                }
                for (int i = 0; i < N_EMBD; ++i) {
                    xn[s * N_EMBD + i] /= std::sqrt(squares / N_EMBD + hc.eps);
                }
            }
            for (size_t r = 0; r < N_LOW + (has_rest ? N_REST : 0); ++r) {
                const double value = hc.scale * down.dot(r, xn);
                (r < N_LOW ? of_low : of_rest).add(value, low[t * N_ROWS + r]);
                if (r < N_LOW) {
                    v[r] = value / (1.0 + std::exp(-value));
                }
            }
            for (size_t i = 0; i < N_WIDE; ++i) {
                sum[i % N_EMBD] += hc.scale * xn[i] / (1.0 + std::exp(-up.dot(i, v)));
            }
            for (int i = 0; i < N_EMBD; ++i) {
                of_mixed.add(sum[i], mixed[t * N_EMBD + i]);
            }
        }
        printf("%d tokens%s%s: errors of the peak: x %.1e, low %.1e, rest %.1e, mixed %.1e\n", n_tokens, update ? "" : ", without update", has_rest ? "" : ", without rest", of_x.worst / of_x.peak, of_low.worst / of_low.peak,
               has_rest ? of_rest.worst / of_rest.peak : 0.0, of_mixed.worst / of_mixed.peak);
    }

    // us for one of the steps in a recorded graph
    double time(const std::function<void(int)> & step) {
        syclex::command_graph graph(q);
        graph.begin_recording(q);
        for (int i = 0; i < N_CHAIN; ++i) {
            step(i);
        }
        graph.end_recording();
        auto                executable = graph.finalize();
        std::vector<double> times;
        for (int i = 0; i < 31; ++i) {
            const auto start = std::chrono::steady_clock::now();
            q.ext_oneapi_graph(executable);
            q.wait();
            times.push_back(1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / N_CHAIN);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    }

    void small_kernel(int n_tokens) {
        float * p = const_cast<float *>(hc.out);
        q.parallel_for(sycl::nd_range<1>(n_tokens * N_EMBD, 256), [=](sycl::nd_item<1> it) { p[it.get_global_id(0)] *= 1.0f; });
    }

    void read_all(const uint8_t * from) {
        uint32_t * to = sink;
        launch<128>(q, sycl::range<1>(1024), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
            const size_t        id = it.get_global_id(0), n = NEXT_BYTES / 1024;
            simd<uint32_t, 128> sum = 0;
#pragma unroll 1
            for (size_t i = 0; i < n; i += 512) {
                sum ^= load_weights<128>(from + id * n + i);
            }
            sum.template select<64, 1>(0) ^= sum.template select<64, 1>(64);
            sum.template select<32, 1>(0) ^= sum.template select<32, 1>(32);
            block_store<uint32_t, 16>(to + id * 16, sum.template select<16, 1>(0) ^ sum.template select<16, 1>(16));
        });
    }

    void run(int n_tokens) {
        const auto with_down = [&](const hyper_connection & c) { with_constant<MAX_TOKENS>(n_tokens, [&](auto tokens) { launch_down<tokens>(q, c); }); };
        const double base    = time([&](int) { small_kernel(n_tokens); });
        const double first   = time([&](int i) { small_kernel(n_tokens); with_down(connection(i, n_tokens)); }) - base;
        const double both    = time([&](int i) { small_kernel(n_tokens); launch_both(connection(i, n_tokens)); }) - base;
        printf("%d tokens: down %5.2f us, down and up %5.2f, with a launch that reads 8 MB behind them", n_tokens, first, both);
        for (const size_t kb : { 0, 512, 1024, 2048, 3072 }) {
            const double all = time([&](int i) {
                hyper_connection c = connection(i, n_tokens);
                c.next_bytes       = kb << 10;
                small_kernel(n_tokens);
                launch_both(c);
                read_all(c.next);
            });
            printf(kb == 0 ? " %5.2f" : ", %5.2f if up fetches %zu KB", all - base, kb);
            fflush(stdout);
        }
        printf("\n");
    }
};

int main() {
    bench b;
    for (int n = 1; n <= MAX_TOKENS; ++n) {
        b.check(n, true, true);
    }
    b.check(3, false, true);
    b.check(8, false, false);
    printf("weights at 595 GB/s: down %.2f us, up %.2f us, 8 MB %.2f us\n", DOWN_BYTES / 595e3, UP_BYTES / 595e3, NEXT_BYTES / 595e3);
    for (int n = 1; n <= MAX_TOKENS; ++n) {
        b.run(n);
    }
}
