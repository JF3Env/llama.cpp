// Cost of one kernel launch: CPU time to submit small kernels in bursts, and the time per kernel until the GPU is done
// with a burst. Each kernel reads what the one before it wrote, as in the graph of a model.
// The recorded graph shows what the runtime and the driver put between two kernels: compare the adapters and their
// switches, for example SYCL_UR_USE_LEVEL_ZERO_V2=0 with and without UR_L0_USE_DRIVER_INORDER_LISTS=1.
// Build: icpx -fsycl -O2 submit-bench.cpp -o submit-bench
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <vector>

namespace syclex = sycl::ext::oneapi::experimental;

struct cpu_time {
    double user, sys;
};

static cpu_time thread_time() {
    rusage u;
    getrusage(RUSAGE_THREAD, &u);
    return { u.ru_utime.tv_sec * 1e6 + u.ru_utime.tv_usec, u.ru_stime.tv_sec * 1e6 + u.ru_stime.tv_usec };
}

template <typename F> static void measure(const char * name, sycl::queue & q, F && launch) {
    constexpr int burst = 64;
    constexpr int reps  = 200;
    for (int i = 0; i < burst; ++i) {
        launch();
    }
    q.wait();
    std::vector<double> wall;
    std::vector<double> done;
    cpu_time            cpu = { 0, 0 };
    for (int r = 0; r < reps; ++r) {
        const cpu_time c0 = thread_time();
        const auto     t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < burst; ++i) {
            launch();
        }
        const auto     t1 = std::chrono::steady_clock::now();
        const cpu_time c1 = thread_time();
        wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / burst);
        cpu.user += c1.user - c0.user;
        cpu.sys  += c1.sys - c0.sys;
        q.wait();
        done.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / burst);
    }
    std::sort(wall.begin(), wall.end());
    std::sort(done.begin(), done.end());
    std::printf("%-34s per launch: %6.2f us to submit (%5.2f user, %5.2f kernel), %6.2f us until done\n", name, wall[reps / 2],
                cpu.user / (reps * burst), cpu.sys / (reps * burst), done[reps / 2]);
}

// a recorded graph of many launches, replayed: the time per launch is the kernel plus what is between two kernels
template <typename F> static void measure_graph(const char * name, sycl::queue & q, F && launch) {
    constexpr int launches = 1024;
    constexpr int reps     = 100;

    syclex::command_graph graph(q, { syclex::property::graph::assume_buffer_outlives_graph{} });
    graph.begin_recording(q);
    for (int i = 0; i < launches; ++i) {
        launch();
    }
    graph.end_recording();
    auto exec = graph.finalize();

    std::vector<double> done;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        q.ext_oneapi_graph(exec);
        q.wait();
        done.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / launches);
    }
    std::sort(done.begin(), done.end());
    std::printf("%-34s per launch: %6.2f us until done (fastest %6.2f)\n", name, done[reps / 2], done.front());
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
    float *     x = sycl::malloc_device<float>(2048, q);
    float *     y = sycl::malloc_device<float>(2048, q);
    q.fill(x, 1.0f, 2048);
    q.fill(y, 1.0f, 2048).wait();

    // as many captured values as a typical ggml-sycl kernel
    int64_t s0 = 1, s1 = 2, s2 = 3, s3 = 4, s4 = 5, s5 = 6, s6 = 7, s7 = 8;
    const sycl::nd_range<1> range(2048, 256);
    auto kernel = [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        y[i] = x[i] * 0.5f + y[i] + (float) (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7);
    };
    // four values: the size of many launches in a decode graph
    const sycl::nd_range<1> tiny(4, 4);

    std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    measure("submit + handler::parallel_for", q, [&] { q.submit([&](sycl::handler & cgh) { cgh.parallel_for(range, kernel); }); });
    measure("queue::parallel_for", q, [&] { q.parallel_for(range, kernel); });
    measure("nd_launch (no event)", q, [&] { syclex::nd_launch(q, range, kernel); });
    measure("queue::parallel_for, 4 work-items", q, [&] { q.parallel_for(tiny, kernel); });
    measure_graph("graph, 2048 work-items", q, [&] { q.parallel_for(range, kernel); });
    measure_graph("graph, 4 work-items", q, [&] { q.parallel_for(tiny, kernel); });
    sycl::free(x, q);
    sycl::free(y, q);
}
