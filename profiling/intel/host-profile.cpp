// Sample the stack of the thread that calls llama_process, to see where the host time of a round goes.
// It needs no rights, unlike perf. The samples follow the wall clock, so the time that the thread waits for the GPU counts too.
// Build: g++ -std=c++17 -shared -fPIC -O2 host-profile.cpp -I../../src -I../../include -I../../ggml/include -o host-profile.so
// Run:   HOST_PROFILE=out.txt LD_PRELOAD=$PWD/host-profile.so <command>, then host-profile.py out.txt
// The samples after a batch of more than MAX_TOKENS tokens are left out until the next small batch: they belong to a prompt.
// Each line: the number of small batches so far, the tokens of the batch in llama_process or 0 outside of it, then the frames as module+offset, the innermost first.

#include "llama-batch.h"

#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

namespace {

constexpr int    MAX_TOKENS  = 16;
constexpr int    MAX_FRAMES  = 64;
constexpr int    SKIP        = 2;  // the handler and the return from it
constexpr size_t MAX_SAMPLES = 400000;
constexpr long   INTERVAL_NS = 251000;

struct sample {
    int    n_batches;
    int    n_tokens;
    int    n_frames;
    void * frames[MAX_FRAMES];
};

const char *        path = std::getenv("HOST_PROFILE");
std::vector<sample> samples;
std::atomic<size_t> n_samples{0};
std::atomic<int>    n_batches{0};
std::atomic<int>    n_tokens{0};
std::atomic<bool>   active{false};

std::map<std::pair<const llama_context *, int>, size_t> n_decodes;

void take(int) {
    const size_t i = n_samples;
    if (active && i < samples.size()) {
        samples[i].n_batches = n_batches;
        samples[i].n_tokens  = n_tokens;
        samples[i].n_frames  = backtrace(samples[i].frames, MAX_FRAMES);
        n_samples            = i + 1;
    }
}

bool start() {
    samples.resize(MAX_SAMPLES);
    void * frame;
    backtrace(&frame, 1);  // loads the unwinder outside of the handler

    struct sigaction action = {};
    action.sa_handler       = take;
    action.sa_flags         = SA_RESTART;
    sigaction(SIGPROF, &action, nullptr);

    sigevent event       = {};
    event.sigev_notify   = SIGEV_THREAD_ID;
    event.sigev_signo    = SIGPROF;
    event._sigev_un._tid = static_cast<pid_t>(syscall(SYS_gettid));
    timer_t timer;
    timer_create(CLOCK_MONOTONIC, &event, &timer);
    const itimerspec every = { { 0, INTERVAL_NS }, { 0, INTERVAL_NS } };
    timer_settime(timer, 0, &every, nullptr);
    return true;
}

__attribute__((destructor)) void stop() {
    active           = false;
    std::FILE * file = path ? std::fopen(path, "w") : nullptr;
    if (!file) {
        return;
    }
    std::fprintf(file, "interval %ld\n", INTERVAL_NS);
    for (const auto & [key, n] : n_decodes) {
        std::fprintf(file, "decodes %p %d %zu\n", (const void *) key.first, key.second, n);
    }
    for (size_t i = 0; i < n_samples; ++i) {
        std::fprintf(file, "%d %d", samples[i].n_batches, samples[i].n_tokens);
        for (int f = SKIP; f < samples[i].n_frames; ++f) {
            Dl_info info = {};
            if (dladdr(samples[i].frames[f], &info) && info.dli_fname) {
                std::fprintf(file, " %s+%zx", info.dli_fname, (size_t) ((char *) samples[i].frames[f] - (char *) info.dli_fbase));
            }
        }
        std::fputc('\n', file);
    }
    std::fclose(file);
}

}  // namespace

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    static const auto next = reinterpret_cast<decltype(&llama_process)>(dlsym(RTLD_NEXT, "llama_process"));
    if (!path) {
        return next(ctx, type, batch);
    }
    static const bool started = start();
    n_tokens                  = (int) batch->tokens.size();
    active                    = started && n_tokens <= MAX_TOKENS;
    if (active) {
        ++n_batches;
        ++n_decodes[{ ctx, n_tokens }];
    }
    const int32_t res = next(ctx, type, batch);
    n_tokens          = 0;
    return res;
}
