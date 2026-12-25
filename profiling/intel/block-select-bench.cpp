// The block selection of the SYCL backend (block-select-kernels.hpp) alone, on random keys, with an exact check of the lists.
//
// Build: icpx -fsycl -O2 -std=c++20 -DGGML_COMMON_DECL_SYCL -Wno-nested-anon-types -I ggml/include -I ggml/src -I ggml/src/ggml-sycl profiling/intel/block-select-bench.cpp -L BUILD/bin -lggml-base -o block-select-bench
// Run:   block-select-bench [blocks] [tokens]

#include "block-select-kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ggml_sycl_block_select;

static constexpr int N_LAYERS  = 6;
static constexpr int N_BEST    = 512;
static constexpr int N_EXTRA   = CELLS - 1;
static constexpr int N_ENTRIES = 2304;

struct bench {
    sycl::queue  q{ sycl::gpu_selector_v, { sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{} } };
    std::mt19937 rng{ 1 };
    int          n_blocks;
    int          n_tokens;

    std::vector<selection> layers;
    std::vector<uint8_t>   keys;  // of the last layer
    std::vector<float>     queries, weights;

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

    void create_layer() {
        std::normal_distribution<float> normal;
        const size_t                    row = ggml_row_size(GGML_TYPE_Q8_0, DIM), n_cells = (size_t) n_blocks * CELLS;
        keys.resize(n_blocks * row);
        std::vector<float> key(DIM);
        for (int b = 0; b < n_blocks; ++b) {
            std::generate(key.begin(), key.end(), [&] { return normal(rng); });
            ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(key.data(), keys.data() + b * row, DIM);
        }
        queries.resize(DIM * HEADS * n_tokens);
        std::generate(queries.begin(), queries.end(), [&] { return normal(rng); });
        weights.assign(HEADS * n_tokens, 1.0f / std::sqrt(128.0f));

        std::vector<int32_t> visible, extra(N_EXTRA * n_tokens);
        for (int t = 0; t < n_tokens; ++t) {
            visible.insert(visible.end(), { 0, n_blocks - 1 });
        }
        std::generate(extra.begin(), extra.end(), [&] { return (int32_t) (rng() % n_cells) * (rng() % 2 ? 1 : -1); });

        selection s;
        s.n_tokens  = n_tokens;
        s.n_blocks  = n_blocks;
        s.n_best    = N_BEST;
        s.n_cells   = n_cells;
        s.n_extra   = N_EXTRA;
        s.n_entries = N_ENTRIES;
        s.q         = to_device(queries);
        s.q_head    = DIM;
        s.q_token   = DIM * HEADS;
        s.weight    = to_device(weights);
        s.keys      = to_device(keys);
        s.visible   = to_device(visible);
        s.extra     = to_device(extra);
        s.scores    = sycl::malloc_device<float>((size_t) n_blocks * n_tokens, q);
        s.maxima    = sycl::malloc_device<float>(REGIONS * MAX_TOKENS * MAX_SLOTS, q);
        s.list      = sycl::malloc_device<int32_t>(N_ENTRIES * n_tokens, q);
        s.mask      = sycl::malloc_device<sycl::half>(N_ENTRIES * n_tokens, q);
        layers.push_back(s);
    }

    // the largest error over the largest score
    void check_scores(const selection & s) {
        const std::vector<float> scores = to_host(s.scores, (size_t) n_blocks * n_tokens);
        const size_t             row    = ggml_row_size(GGML_TYPE_Q8_0, DIM);
        std::vector<float>       key(DIM);
        double                   error = 0.0, peak = 0.0;
        int                      n_wrong = 0;
        for (int b = 0; b < n_blocks; ++b) {
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(keys.data() + b * row, key.data(), DIM);
            for (int t = 0; t < n_tokens; ++t) {
                const float got = scores[(size_t) t * n_blocks + b];
                if (b == n_blocks - 1) {
                    n_wrong += got != NONE;
                    continue;
                }
                double want = 0.0;
                for (int h = 0; h < HEADS; ++h) {
                    want += weights[t * HEADS + h] * std::max(0.0, std::inner_product(key.begin(), key.end(), queries.begin() + (t * HEADS + h) * DIM, 0.0));
                }
                error = std::max(error, std::abs(got - want));
                peak  = std::max(peak, want);
            }
        }
        const std::vector<float> maxima = to_host(s.maxima, REGIONS * MAX_TOKENS * MAX_SLOTS), want = maxima_of(scores);
        int                      n_maxima = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            n_maxima += (int) (i / MAX_SLOTS % MAX_TOKENS) < n_tokens && maxima[i] != want[i];
        }
        std::printf("scores   error %.1e, %d wrong limits, %d wrong maxima\n", error / peak, n_wrong, n_maxima);
    }

    // the maxima of the chunks, as the first launch leaves them
    std::vector<float> maxima_of(const std::vector<float> & scores) const {
        std::vector<float> maxima(REGIONS * MAX_TOKENS * MAX_SLOTS, NONE);
        const int          n_chunks = n_blocks / CHUNK;
        for (int r = 0; r < REGIONS; ++r) {
            for (int chunk = first_chunk(n_chunks, r); chunk < first_chunk(n_chunks, r + 1); ++chunk) {
                for (int t = 0; t < n_tokens; ++t) {
                    float & max = maxima[(r * MAX_TOKENS + t) * MAX_SLOTS + chunk - first_chunk(n_chunks, r)];
                    for (int b = chunk * CHUNK; b < (chunk + 1) * CHUNK; ++b) {
                        max = std::max(max, scores[(size_t) t * n_blocks + b]);  // a NaN does not count
                    }
                }
            }
        }
        return maxima;
    }

    // the lists against a sort of the scores
    int count_wrong(const selection & s) {
        const std::vector<float>      scores  = to_host(s.scores, (size_t) n_blocks * n_tokens);
        const std::vector<int32_t>    visible = to_host(s.visible, 2 * n_tokens);
        const std::vector<int32_t>    extra   = to_host(s.extra, N_EXTRA * n_tokens);
        const std::vector<int32_t>    list    = to_host(s.list, N_ENTRIES * n_tokens);
        const std::vector<sycl::half> mask    = to_host(s.mask, N_ENTRIES * n_tokens);
        int                           n_wrong = 0;
        for (int t = 0; t < n_tokens; ++t) {
            const auto score = [&](int b) {
                const float v = scores[(size_t) t * n_blocks + b];
                return std::isnan(v) ? NONE : v;
            };
            std::vector<int> best(std::max(visible[2 * t + 1] - visible[2 * t], 0));
            std::iota(best.begin(), best.end(), visible[2 * t]);
            std::stable_sort(best.begin(), best.end(), [&](int a, int b) { return score(a) > score(b); });
            best.resize(std::min<size_t>(best.size(), N_BEST));
            best.erase(std::remove_if(best.begin(), best.end(), [&](int b) { return score(b) == NONE; }), best.end());
            std::sort(best.begin(), best.end());
            std::vector<int32_t> want;
            for (int b : best) {
                for (int c = 0; c < CELLS; ++c) {
                    want.push_back(b * CELLS + c);
                }
            }
            want.resize(N_BEST * CELLS, -1);
            want.insert(want.end(), extra.begin() + t * N_EXTRA, extra.begin() + (t + 1) * N_EXTRA);
            want.resize(N_ENTRIES, -1);
            for (int i = 0; i < N_ENTRIES; ++i) {
                const int32_t cell = want[i] >= 0 && want[i] < s.n_cells ? want[i] : -1;
                n_wrong += list[t * N_ENTRIES + i] != cell || (float) mask[t * N_ENTRIES + i] != (cell < 0 ? NONE : 0.0f);
            }
        }
        return n_wrong;
    }

    void test_select(const char * name, int from, int to, const std::function<float(int)> & score) {
        const selection &    s = layers.front();
        std::vector<int32_t> visible;
        std::vector<float>   scores((size_t) n_blocks * n_tokens, NONE);
        for (int t = 0; t < n_tokens; ++t) {
            const int last = std::max(from, to - t);
            visible.insert(visible.end(), { from, last });
            for (int b = from; b < last; ++b) {
                scores[(size_t) t * n_blocks + b] = score(b);
            }
        }
        q.copy(visible.data(), const_cast<int32_t *>(s.visible), visible.size()).wait();
        q.copy(scores.data(), s.scores, scores.size()).wait();
        const std::vector<float> maxima = maxima_of(scores);
        q.copy(maxima.data(), s.maxima, maxima.size()).wait();
        q.fill(s.list, 12345, N_ENTRIES * n_tokens).wait();
        const sycl::event e = launch_select(q, s);
        q.wait();
        const int n_wrong = count_wrong(s);
        std::printf("%-28s blocks %6d - %6d %7.1f us  %s\n", name, from, to, 1e6 * seconds(e), n_wrong == 0 ? "ok" : (std::to_string(n_wrong) + " WRONG").c_str());
    }

    void test_all() {
        std::uniform_real_distribution<float> uniform;
        std::normal_distribution<float>       normal;
        const int                             n = n_blocks;
        const std::vector<std::pair<const char *, std::function<float(int)>>> scores = {
            { "normal",                    [&](int) { return normal(rng); } },
            { "positive part",             [&](int) { return std::max(normal(rng), 0.0f); } },
            { "all equal",                 [&](int) { return 1.5f; } },
            { "all zero",                  [&](int) { return 0.0f; } },
            { "all negative",              [&](int) { return -1.0f - uniform(rng); } },
            { "4 values",                  [&](int) { return (float) (rng() % 4); } },
            { "some positive",             [&](int) { return rng() % (n / 300 + 1) == 0 ? uniform(rng) : 0.0f; } },
            { "crowded",                   [&](int) { return 1.0f + 1e-5f * uniform(rng); } },
            { "crowded and one large",     [&](int b) { return b == n / 3 ? 1e30f : 1.0f + 1e-5f * uniform(rng); } },
            { "many sizes",                [&](int) { return std::exp(20.0f * normal(rng)); } },
            { "tiny",                      [&](int) { return 1e-40f * uniform(rng); } },
            { "ascending",                 [&](int b) { return (float) b; } },
            { "descending",                [&](int b) { return (float) -b; } },
            { "best in one place",         [&](int b) { return uniform(rng) + (b > n / 2 && b < n / 2 + 700 ? 10.0f : 0.0f); } },
            { "NaN",                       [&](int) { return rng() % 100 == 0 ? NAN : normal(rng); } },
            { "infinite",                  [&](int) { return rng() % 100 == 0 ? INFINITY : normal(rng); } },
        };
        for (const auto & [name, score] : scores) {
            test_select(name, 0, n - 1, score);
        }
        for (const auto & [from, to] : std::vector<std::pair<int, int>>{ { 0, 0 }, { 5, 5 }, { 0, 1 }, { 0, 100 }, { 3, 514 }, { 0, 520 }, { 0, 2047 }, { 7, 8000 }, { n - 600, n }, { n / 2, n } }) {
            if (from >= 0 && to <= n) {
                test_select("normal", from, to, scores[0].second);
                test_select("4 values", from, to, scores[5].second);
            }
        }
    }

    static double seconds(const sycl::event & e) {
        return 1e-9 * (e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>());
    }

    static double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    // an idle GPU needs some 100 ms of work to reach its full clock, and the queue must not run dry after it
    void warm_up() {
        uint32_t * p = reinterpret_cast<uint32_t *>(layers.front().list);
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

    void run() {
        for (int i = 0; i < N_LAYERS; ++i) {
            create_layer();
        }
        warm_up();
        std::vector<sycl::event> events[2];
        for (int rep = 0; rep < 20; ++rep) {
            for (const selection & s : layers) {
                events[0].push_back(launch_scores(q, s));
                events[1].push_back(launch_select(q, s));
            }
        }
        q.wait();
        const char * names[] = { "score", "select" };
        std::printf("%s, %d blocks, %d tokens\n", q.get_device().get_info<sycl::info::device::name>().c_str(), n_blocks, n_tokens);
        for (int k = 0; k < 2; ++k) {
            std::vector<double> times;
            for (const sycl::event & e : events[k]) {
                times.push_back(seconds(e));
            }
            std::printf("%-8s %7.1f us\n", names[k], 1e6 * median(times));
        }
        check_scores(layers.back());
        int n_wrong = 0;
        for (const selection & s : layers) {
            n_wrong += count_wrong(s);
        }
        std::printf("lists    %d wrong entries\n", n_wrong);
        test_all();
    }
};

int main(int argc, char ** argv) {
    bench b;
    b.n_blocks = argc > 1 ? std::atoi(argv[1]) : 102400;
    b.n_tokens = argc > 2 ? std::atoi(argv[2]) : 8;
    if (b.n_blocks < CHUNK || b.n_blocks > MAX_BLOCKS || b.n_blocks % CHUNK != 0 || b.n_tokens < 1 || b.n_tokens > MAX_TOKENS) {
        std::fprintf(stderr, "up to %d blocks, a multiple of %d, and up to %d tokens\n", MAX_BLOCKS, CHUNK, MAX_TOKENS);
        return 1;
    }
    b.run();
    return 0;
}
