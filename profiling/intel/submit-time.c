// LD_PRELOAD shim: what the host does while it submits the decode graphs, split into the wait for the GPU,
// the time in the Linux kernel (submission calls of the GPU driver) and the time in user space (ggml and the SYCL runtime).
// Build: gcc -O2 -shared -fPIC -o submit-time.so submit-time.c -ldl
// The user time does not depend on the speed of the GPU, so an integrated GPU predicts the host cost of a fast card.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <sys/resource.h>
#include <time.h>

struct sample {
    double wall, user, sys;
};

static struct sample total;
static struct sample waits;
static int           n_graphs;
static int           in_graph;

static struct sample now(void) {
    struct timespec t;
    struct rusage   u;
    clock_gettime(CLOCK_MONOTONIC, &t);
    getrusage(RUSAGE_THREAD, &u);
    return (struct sample) { t.tv_sec * 1e3 + t.tv_nsec * 1e-6, u.ru_utime.tv_sec * 1e3 + u.ru_utime.tv_usec * 1e-3,
                             u.ru_stime.tv_sec * 1e3 + u.ru_stime.tv_usec * 1e-3 };
}

static void add(struct sample * sum, struct sample start) {
    const struct sample end = now();
    sum->wall += end.wall - start.wall;
    sum->user += end.user - start.user;
    sum->sys  += end.sys - start.sys;
}

void ggml_backend_synchronize(void * backend) {
    static void (*real)(void *);
    if (!real) {
        real = (void (*)(void *)) dlsym(RTLD_NEXT, "ggml_backend_synchronize");
    }
    const struct sample start = now();
    real(backend);
    if (in_graph && n_graphs > 1) {
        add(&waits, start);
    }
}

int ggml_backend_sched_graph_compute_async(void * sched, void * graph) {
    static int (*real)(void *, void *);
    if (!real) {
        real = (int (*)(void *, void *)) dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute_async");
    }
    // the first graph also compiles the kernels and reorders the weights
    n_graphs++;
    in_graph = 1;
    const struct sample start  = now();
    const int           status = real(sched, graph);
    in_graph = 0;
    if (n_graphs > 1) {
        add(&total, start);
    }
    return status;
}

__attribute__((destructor)) static void report(void) {
    const int n = n_graphs - 1;
    if (n > 0) {
        fprintf(stderr, "submit-time: ms per graph over %d graphs: wall %.3f = wait %.3f + submit %.3f (user %.3f, kernel %.3f)\n", n,
                total.wall / n, waits.wall / n, (total.wall - waits.wall) / n, (total.user - waits.user) / n, (total.sys - waits.sys) / n);
    }
}
