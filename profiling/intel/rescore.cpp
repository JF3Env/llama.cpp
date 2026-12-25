// Judges the tokens that a server has generated. The model reads each conversation again from the start, in large batches: no drafts, no
// rejected tokens, no restored states, and other kernels than the ones for a few tokens. Then each generated token is compared with the
// distribution that it should come from.
//
//     rescore CONVERSATIONS.jsonl RESULTS.jsonl [the usual options of a model, a context and a sampler]
//
// A line of the input: {"key": text, "tokens": [ids], "generated": [[first, last + 1], ...]}
// A line of the output has for each generated token: its place, id and text, its rank, its probability p, its share q of the tokens that the
// sampler lets through (0 if it would not), the mean and the variance of -log(q) over these tokens, and the sum of p over the better tokens.
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

struct verdict {
    int    place;
    int    token;
    int    rank;
    double p;
    double q;
    double entropy;
    double variance;
    double before;  // the sum of the probabilities of the better tokens among the top-k ones
    std::vector<std::pair<int, float>> best;  // the first tokens and their log probabilities
};

static verdict judge(const float * logits, int n_vocab, int token, const common_params_sampling & s, int n_best) {
    verdict v = {};
    v.token   = token;
    const int        k = std::max({ s.top_k, n_best, 1 });
    std::vector<int> order(n_vocab);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    const double top = logits[order[0]];
    double       sum = 0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += std::exp(logits[i] - top);
        v.rank += logits[i] > logits[token];
    }
    v.p = std::exp(logits[token] - top) / sum;
    for (int i = 0; i < n_best; ++i) {
        v.best.push_back({ order[i], (float) (logits[order[i]] - top - std::log(sum)) });
    }

    // top-k, top-p, temperature
    std::vector<double> p(s.top_k);
    double              of_k = 0;
    for (int i = 0; i < s.top_k; ++i) {
        of_k += p[i] = std::exp(logits[order[i]] - top);
    }
    double sum_p  = 0;
    int    n_kept = 0;
    v.before      = 1;
    for (int i = 0; i < s.top_k; ++i) {
        if (order[i] == token) {
            v.before = sum_p;
        }
        if (sum_p < s.top_p) {
            n_kept = i + 1;
        }
        sum_p += p[i] / of_k;
    }
    double kept = 0;
    for (int i = 0; i < n_kept; ++i) {
        kept += p[i] = std::pow(p[i], 1.0 / s.temp);
    }
    for (int i = 0; i < n_kept; ++i) {
        const double q = p[i] / kept;
        if (q > 0) {
            v.entropy -= q * std::log(q);
            v.variance += q * std::log(q) * std::log(q);
        }
        if (order[i] == token) {
            v.q = q;
        }
    }
    v.variance -= v.entropy * v.entropy;
    return v;
}

int main(int argc, char ** argv) {
    const std::string input = argv[1], output = argv[2];
    argv[2] = argv[0];
    common_params params;
    common_init();
    if (!common_params_parse(argc - 2, argv + 2, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    params.warmup = false;
    auto            init  = common_init_from_params(params);
    llama_model *   model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model)), n_batch = params.n_ubatch, n_threads = 10;
    const char * n_best = getenv("RESCORE_BEST");

    std::ifstream in(input);
    std::ofstream out(output);
    for (std::string line; std::getline(in, line);) {
        const json                     c      = json::parse(line);
        const std::vector<llama_token> tokens = c.at("tokens");
        std::vector<bool>              is_generated(tokens.size() + 1);
        size_t                         last = 0;
        for (const auto & range : c.at("generated")) {
            for (size_t i = range[0]; i < (size_t) range[1]; ++i) {
                is_generated[i] = true;
                last            = i;
            }
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        const int64_t start = ggml_time_us();
        json          list  = json::array();
        for (size_t first = 0; first < last; first += n_batch) {
            const int                n = std::min<size_t>(n_batch, last - first);
            common_batch             batch(ctx);
            std::vector<verdict>     verdicts;
            for (int i = 0; i < n; ++i) {
                batch.add(tokens[first + i], first + i, 0, is_generated[first + i + 1]);
                if (is_generated[first + i + 1]) {
                    verdicts.push_back({});
                    verdicts.back().place = first + i + 1;
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                fprintf(stderr, "decode failed at %zu\n", first);
                return 1;
            }
            std::vector<const float *> logits;
            for (const verdict & v : verdicts) {
                logits.push_back(llama_get_logits_ith(ctx, v.place - 1 - (int) first));
            }
            std::vector<std::thread> workers;
            for (int w = 0; w < n_threads; ++w) {
                workers.emplace_back([&, w]() {
                    for (size_t o = w; o < verdicts.size(); o += n_threads) {
                        const int place = verdicts[o].place;
                        verdicts[o]       = judge(logits[o], n_vocab, tokens[place], params.sampling, n_best ? atoi(n_best) : 0);
                        verdicts[o].place = place;
                    }
                });
            }
            for (std::thread & w : workers) {
                w.join();
            }
            for (const verdict & v : verdicts) {
                json row = { v.place, v.token, common_token_to_piece(ctx, v.token, true), v.rank, v.p, v.q, v.entropy, v.variance, v.before };
                if (!v.best.empty()) {
                    row.push_back(v.best);
                }
                list.push_back(row);
            }
        }
        out << json{ { "key", c.at("key") }, { "tokens", tokens.size() }, { "judged", list } }.dump(-1, ' ', false, json::error_handler_t::replace) << "\n" << std::flush;
        fprintf(stderr, "%s: %zu tokens judged behind up to %zu, %.1f s\n", c.at("key").get<std::string>().c_str(), list.size(), last, (ggml_time_us() - start) * 1e-6);
    }
    llama_backend_free();
}
