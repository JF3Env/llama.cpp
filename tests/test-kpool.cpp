// The indexer of qwen4exp and glm5-next scores pools of cells. The key of a pool is computed once and stays in a slot.
// This test makes random sequence edits and plays back what the graph does with its inputs, on token ids instead of keys:
// each pool that a token can see must find the ids of its own tokens in its slot.

#include "llama-batch.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

static constexpr uint32_t KPOOL = 4;

struct options {
    uint32_t n_ctx; // of a stream
    uint32_t n_seq;
    uint32_t n_ubatch;
    bool     unified;
    bool     by_order; // pools of consecutive tokens (qwen4exp) or of consecutive positions (glm5-next)
    bool     only_tail; // edits remove only the last tokens
};

struct test_kpool {
    struct token {
        llama_pos pos;
        int       id;
    };

    using pool = std::array<int, KPOOL>; // token ids

    const options opt;

    std::mt19937 rng{ 1234 };

    std::unique_ptr<llama_model>             model;
    std::unique_ptr<llama_memory_hybrid_idx> mem;

    int n_ids = 0;

    std::vector<std::vector<token>> seqs;
    std::vector<int>                cells; // the token whose key is in the cell
    std::vector<pool>               slots; // the tokens of the pooled key

    int64_t n_checked = 0;
    int64_t n_direct  = 0;

    test_kpool(const options & opt) :
        opt(opt),
        model(llama_model_create(opt.by_order ? LLM_ARCH_QWEN4EXP : LLM_ARCH_GLM5_NEXT, llama_model_default_params())),
        seqs(opt.n_seq) {
        auto & hparams = model->hparams;
        hparams = {};
        hparams.n_layer_all            = 1;
        hparams.n_embd_head_k_full     = 4;
        hparams.n_embd_head_v_full     = 4;
        hparams.indexer_head_size      = 4;
        hparams.indexer_kpool          = KPOOL;
        hparams.indexer_kpool_by_order = opt.by_order;
        hparams.n_head_arr.fill(1);
        hparams.n_head_kv_arr.fill(1);
        std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);
        model->layers.resize(1);

        const auto all  = [](int32_t) { return true;  };
        const auto none = [](int32_t) { return false; };
        mem = std::make_unique<llama_memory_hybrid_idx>(*model, false,
                GGML_TYPE_F32, GGML_TYPE_F32, false, opt.n_ctx, 0, LLAMA_SWA_TYPE_NONE,
                GGML_TYPE_F32, GGML_TYPE_F32, opt.n_seq,
                opt.n_seq, 0, false, false, opt.unified, all, none, all);

        const uint32_t n_stream = mem->get_mem_idx()->get_n_stream();
        GGML_ASSERT(n_stream == (opt.unified ? 1 : opt.n_seq));
        cells.assign((size_t) n_stream*mem->get_mem_idx()->get_size(), -1);
        slots.assign((size_t) n_stream*mem->kpool_n_slots(), pool{ -1, -1, -1, -1 });
    }

    uint32_t random(uint32_t n) {
        return std::uniform_int_distribution<uint32_t>(0, n - 1)(rng);
    }

    // the pools of a sequence that end at or before its token n - 1
    std::vector<pool> pools(const std::vector<token> & seq, size_t n) const {
        std::vector<pool> res;
        for (size_t i = 0; i + KPOOL <= n; ++i) {
            const bool start = opt.by_order ? i % KPOOL == 0 :
                (seq[i].pos - seq[0].pos) % KPOOL == 0 && seq[i + KPOOL - 1].pos == seq[i].pos + (llama_pos) KPOOL - 1;
            if (start) {
                res.push_back({ seq[i].id, seq[i + 1].id, seq[i + 2].id, seq[i + 3].id });
            }
        }
        return res;
    }

    // the tokens that the last pools leave over, the newest first
    std::vector<int> tail(const std::vector<token> & seq, size_t n) const {
        std::vector<int> res(KPOOL - 1, -1);
        const llama_pos  pos   = seq[n - 1].pos;
        const size_t     count = (opt.by_order ? n : pos - seq[0].pos + 1) % KPOOL;
        for (size_t k = 0; k < count; ++k) {
            for (size_t i = 0; i < n; ++i) {
                if (opt.by_order ? i == n - 1 - k : seq[i].pos == pos - (llama_pos) k) {
                    res[k] = seq[i].id;
                }
            }
        }
        return res;
    }

    void compute(const llama_memory_hybrid_idx_context & ctx, const std::vector<int> & ids) {
        const llama_ubatch & ubatch = ctx.get_ubatch();

        const int64_t n_tokens = ubatch.n_tokens;
        const int64_t n_pool   = ctx.get_n_kpool();
        const int64_t n_new    = ctx.get_n_kpool_new();
        const bool    direct   = ctx.get_kpool_direct();

        GGML_ASSERT(direct == (opt.n_seq == 1) || !opt.only_tail);
        n_direct += direct;

        const ggml_type mask_type = random(2) ? GGML_TYPE_I32 : GGML_TYPE_F16;

        ggml_context_ptr ctx0(ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * k_idxs    = ggml_new_tensor_1d(ctx0.get(), GGML_TYPE_I64, n_tokens);
        ggml_tensor * pool_slot = ggml_new_tensor_1d(ctx0.get(), GGML_TYPE_I32, n_pool);
        ggml_tensor * pool_cell = ggml_new_tensor_2d(ctx0.get(), GGML_TYPE_I32, KPOOL, n_pool);
        ggml_tensor * pool_mask = ggml_new_tensor_2d(ctx0.get(), mask_type, mask_type == GGML_TYPE_I32 ? 2 : n_pool, n_tokens);
        ggml_tensor * tail_cell = ggml_new_tensor_2d(ctx0.get(), GGML_TYPE_I32, KPOOL - 1, n_tokens);
        ggml_tensor * new_cell  = ggml_new_tensor_1d(ctx0.get(), GGML_TYPE_I32, KPOOL*n_new);
        ggml_tensor * new_slot  = ggml_new_tensor_1d(ctx0.get(), GGML_TYPE_I64, n_new);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx0.get(), ggml_backend_cpu_buffer_type()));

        ctx.get_idx()->set_input_k_idxs(k_idxs, &ubatch);
        ctx.set_input_kpool(direct ? nullptr : pool_slot, direct ? nullptr : pool_cell, pool_mask, tail_cell, nullptr, new_cell, new_slot, &ubatch);

        // store the keys of the tokens, then pool the new pools
        for (int64_t i = 0; i < n_tokens; ++i) {
            cells[((const int64_t *) k_idxs->data)[i]] = ids[i];
        }
        std::vector<bool> written(slots.size());
        for (int64_t i = 0; i < n_new; ++i) {
            const int64_t slot = ((const int64_t *) new_slot->data)[i];
            GGML_ASSERT(!written[slot]);
            written[slot] = true;
            for (uint32_t m = 0; m < KPOOL; ++m) {
                slots[slot][m] = cells[((const int32_t *) new_cell->data)[i*KPOOL + m]];
            }
        }

        std::vector<int64_t> first_pool(opt.n_seq);
        for (uint32_t i = 1; i < ubatch.n_seqs_unq; ++i) {
            const auto & prev = seqs[ubatch.seq_id_unq[i - 1]];
            first_pool[ubatch.seq_id_unq[i]] = first_pool[ubatch.seq_id_unq[i - 1]] + pools(prev, prev.size()).size();
        }

        for (int64_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s   = ubatch.seq_id[i][0];
            const auto &       seq = seqs[s];

            const int * stream_cells = cells.data() + (opt.unified ? 0 : s*mem->get_mem_idx()->get_size());

            const size_t n = std::find_if(seq.begin(), seq.end(), [&](const token & t) { return t.id == ids[i]; }) - seq.begin() + 1;
            GGML_ASSERT(n <= seq.size());

            const std::vector<pool> visible = pools(seq, n);
            const int64_t p0 = first_pool[s];
            const int64_t p1 = p0 + visible.size();

            if (mask_type == GGML_TYPE_I32) {
                const int32_t * range = (const int32_t *) pool_mask->data + 2*i;
                GGML_ASSERT(range[0] == p0 && range[1] == p1);
            } else {
                const ggml_fp16_t * mask = (const ggml_fp16_t *) pool_mask->data + n_pool*i;
                for (int64_t b = 0; b < n_pool; ++b) {
                    GGML_ASSERT(ggml_fp16_to_fp32(mask[b]) == (b >= p0 && b < p1 ? 0.0f : -INFINITY));
                }
            }
            GGML_ASSERT(p1 < n_pool);
            for (int64_t b = p0; b < p1; ++b) {
                GGML_ASSERT(slots[direct ? b : ((const int32_t *) pool_slot->data)[b]] == visible[b - p0]);
                for (uint32_t m = 0; m < KPOOL; ++m) {
                    const int64_t c = b*KPOOL + m;
                    GGML_ASSERT(stream_cells[direct ? c : ((const int32_t *) pool_cell->data)[c]] == visible[b - p0][m]);
                }
            }

            const std::vector<int> left = tail(seq, n);
            for (uint32_t k = 0; k < KPOOL - 1; ++k) {
                const int32_t c = ((const int32_t *) tail_cell->data)[i*(KPOOL - 1) + k];
                GGML_ASSERT(left[k] < 0 ? c == (int32_t) ctx.get_idx()->get_n_kv() : stream_cells[c] == left[k]);
            }
            n_checked += visible.size();
        }
    }

    void remove(llama_seq_id s, llama_pos p0, llama_pos p1) {
        // a recurrent cell of two sequences refuses to move back
        if (!mem->seq_rm(s, p0, p1)) {
            return;
        }
        auto & seq = seqs[s];
        seq.erase(std::remove_if(seq.begin(), seq.end(), [&](const token & t) {
            return t.pos >= p0 && (p1 < 0 || t.pos < p1);
        }), seq.end());
    }

    // false when the cache is full
    bool decode(const std::vector<std::vector<llama_seq_id>> & tokens) {
        llama_batch_ext batch(tokens.size(), 4, 4, opt.n_seq, mem.get(), 1, 1);
        std::vector<llama_pos> next(opt.n_seq);
        for (uint32_t s = 0; s < opt.n_seq; ++s) {
            next[s] = seqs[s].empty() ? 0 : seqs[s].back().pos + 1;
        }
        for (const auto & seq_ids : tokens) {
            const int32_t i = batch.add_token(seq_ids[0]);
            batch.set_token_id(i, 0);
            batch.set_token_pos(i, &next[seq_ids[0]]);
            for (const llama_seq_id s : seq_ids) {
                batch.add_seq(i, s);
                ++next[s];
            }
        }

        llama_batch_allocr balloc(1);
        GGML_ASSERT(balloc.init(batch, model->vocab, false));

        auto mctx = mem->init_batch(balloc, opt.n_ubatch, false);
        if (mem->kpool_reserve_stale()) {
            // sequences that share cells have more pools: a context makes a new graph reserve and tries again
            mem->kpool_reserve_done();
            mctx = mem->init_batch(balloc, opt.n_ubatch, false);
        }
        if (mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            return false;
        }

        auto & ctx = static_cast<llama_memory_hybrid_idx_context &>(*mctx);
        do {
            GGML_ASSERT(ctx.apply());

            const llama_ubatch & ubatch = ctx.get_ubatch();
            std::vector<int>       ids(ubatch.n_tokens);
            std::vector<llama_pos> first(opt.n_seq, -1);
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                ids[i] = n_ids++;
                for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                    const llama_seq_id s = ubatch.seq_id[i][k];
                    first[s] = first[s] < 0 ? ubatch.pos[i] : first[s];
                    seqs[s].push_back({ ubatch.pos[i], ids[i] });
                }
            }

            // a graph that fails is not computed, the context drops its tokens
            if (random(16) == 0) {
                for (uint32_t s = 0; s < opt.n_seq; ++s) {
                    if (first[s] >= 0) {
                        remove(s, first[s], -1);
                        if (!seqs[s].empty() && seqs[s].back().pos >= first[s]) {
                            clear(s);
                        }
                    }
                }
                return true;
            }

            compute(ctx, ids);
        } while (ctx.next());

        return true;
    }

    void clear(llama_seq_id s) {
        GGML_ASSERT(mem->seq_rm(s, -1, -1));
        seqs[s].clear();
    }

    void step() {
        const llama_seq_id s   = random(opt.n_seq);
        auto &             seq = seqs[s];

        switch (random(opt.only_tail ? 8 : 12)) {
            case 0:
                {
                    if (random(8) == 0) {
                        clear(s);
                    }
                } break;
            case 1: case 2: case 3:
                {
                    if (!seq.empty()) {
                        remove(s, seq[seq.size() - 1 - random(std::min<size_t>(seq.size(), 8))].pos, -1);
                    }
                } break;
            case 8:
                {
                    if (!seq.empty()) {
                        const llama_pos p0 = random(seq.back().pos + 1);
                        remove(s, p0, p0 + 1 + random(12));
                    }
                } break;
            case 9:
                {
                    // context shift, a cell of two sequences would move for both
                    if (seq.size() > 32 && (opt.n_seq == 1 || !opt.unified)) {
                        const llama_pos p0 = random(16);
                        const llama_pos p1 = p0 + 1 + random(12);
                        remove(s, p0, p1);
                        mem->seq_add(s, p1, -1, p0 - p1);
                        for (token & t : seq) {
                            t.pos -= t.pos >= p1 ? p1 - p0 : 0;
                        }
                    }
                } break;
            case 10: case 11:
                {
                    const llama_seq_id s1 = random(opt.n_seq);
                    if (s1 != s && opt.unified) {
                        clear(s1);
                        mem->seq_cp(s, s1, -1, -1);
                        seqs[s1] = seq;
                    }
                } break;
            default:
                {
                    std::vector<std::vector<llama_seq_id>> tokens;
                    const uint32_t n = 1 + random(random(4) == 0 ? 4*opt.n_ubatch : 9);
                    if (random(2)) {
                        tokens.assign(n, { s });
                    } else {
                        for (uint32_t i = 0; i < n; ++i) {
                            for (llama_seq_id k = 0; k < (llama_seq_id) opt.n_seq; ++k) {
                                tokens.push_back({ k });
                            }
                        }
                    }
                    if (!decode(tokens)) {
                        clear(s);
                    }
                } break;
        }
    }
};

int main() {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    for (const bool by_order : { true, false }) {
        for (const options & opt : {
                options{   64, 1,   8, false, by_order, true  },
                options{   64, 1,   8, false, by_order, false },
                options{   64, 3,   8, true,  by_order, false },
                options{   64, 3,   8, false, by_order, false },
                options{  256, 6,  16, true,  by_order, false },
                options{ 4096, 2, 256, true,  by_order, false } }) {
            test_kpool test(opt);
            for (int i = 0; i < 4000; ++i) {
                test.step();
            }
            printf("n_ctx %4u n_seq %u n_ubatch %3u unified %d by_order %d only_tail %d: %lld pools read, %lld ubatches in place\n",
                    opt.n_ctx, opt.n_seq, opt.n_ubatch, opt.unified, opt.by_order, opt.only_tail, (long long) test.n_checked, (long long) test.n_direct);
            GGML_ASSERT(test.n_checked > 1000);
        }
    }

    llama_backend_free();

    return 0;
}
