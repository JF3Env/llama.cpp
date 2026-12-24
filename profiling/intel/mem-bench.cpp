// How fast the GPU can read its own memory, and which load pattern reaches that rate.
//
//   stream   every thread reads its own stripe: load size, loads in flight per thread, prefetch distance
//   experts  the reads of one MoE launch: some random experts of a big tensor, a few rows per thread
//
// The weights of a MoE layer are read once per launch and never again, so the rate of these reads is the floor of the
// kernels. The arithmetic is only an XOR: a real kernel cannot be faster than the best line of this table.
// The data is random, because the hardware compresses memory that repeats, and a plain kernel checks every XOR, because
// a load whose value does not matter costs nothing.
// Build: icpx -fsycl -O2 mem-bench.cpp -o mem-bench
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#include <vector>

namespace esimd = sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd;

static constexpr size_t MIB = 1024 * 1024;

static const properties load_props{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached> };

// esimd::reduce only knows the sum and the product
template <int N> static ESIMD_INLINE uint32_t fold_xor(simd<uint32_t, N> v) {
    if constexpr (N == 1) {
        return v[0];
    } else {
        return fold_xor<N / 2>(v.template select<N / 2, 1>(0) ^ v.template select<N / 2, 1>(N / 2));
    }
}

// read `bytes` from p with loads of LS bytes, U loads in flight, and prefetches PF loads ahead
template <int LS, int U, int PF>
static ESIMD_INLINE simd<uint32_t, LS / 4> read_range(const uint8_t * p, size_t bytes) {
    using word                 = uint64_t;
    constexpr int         N    = LS / sizeof(word);
    simd<uint32_t, LS / 4> acc = 0;
    if constexpr (PF > 0) {
        for (int i = U; i < PF && (size_t) i * LS < bytes; ++i) {
            esimd::prefetch<word, N>(reinterpret_cast<const word *>(p + (size_t) i * LS), load_props);
        }
    }
    for (size_t off = 0; off < bytes; off += (size_t) LS * U) {
        simd<word, N> part[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            part[u] = block_load<word, N>(reinterpret_cast<const word *>(p + off + (size_t) u * LS), load_props);
        }
        if constexpr (PF > 0) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const size_t ahead = off + (size_t) (PF + u) * LS;
                if (ahead < bytes) {
                    esimd::prefetch<word, N>(reinterpret_cast<const word *>(p + ahead), load_props);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            acc ^= part[u].template bit_cast_view<uint32_t>();
        }
    }
    return acc;
}

// the GRF size of a kernel is a property of its functor
template <int GRF, typename F> struct with_grf {
    F body;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { body(it); }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<GRF> };
    }
};

struct bench {
    sycl::queue q{ sycl::gpu_selector_v,
                   { sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{} } };
    size_t      size = 3584 * MIB;
    uint8_t *   data = sycl::malloc_device<uint8_t>(size, q);
    uint32_t *  out  = sycl::malloc_device<uint32_t>(1 << 20, q);
    bool        wrong = false;

    // XOR of the 32-bit words of a range, one word per work-item
    uint32_t plain_xor(const uint8_t * p, size_t bytes) {
        const uint32_t * words  = reinterpret_cast<const uint32_t *>(p);
        uint32_t         result = 0;
        {
            sycl::buffer<uint32_t> sum(&result, 1);
            q.submit([&](sycl::handler & h) {
                auto red = sycl::reduction(sum, h, std::bit_xor<uint32_t>());
                h.parallel_for(sycl::range<1>(bytes / sizeof(uint32_t)), red, [=](sycl::id<1> i, auto & r) { r ^= words[i]; });
            });
        }
        return result;
    }

    void fill_random() {
        uint64_t * words = reinterpret_cast<uint64_t *>(data);
        q.parallel_for(sycl::range<1>(size / sizeof(uint64_t)), [=](sycl::id<1> i) {
             uint64_t z = (uint64_t) i * 0x9e3779b97f4a7c15ull + 1;  // splitmix64
             z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
             z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
             words[i]   = z ^ (z >> 31);
         }).wait();
    }

    // the kernel gets its expected XOR from `expected`, which runs outside of the timed part
    template <int GRF, typename F, typename E> double median_seconds(size_t threads, F && make_kernel, E && expected) {
        std::vector<double> times;
        wrong = false;
        for (int rep = 0; rep < 15; ++rep) {
            auto        body = make_kernel(rep);
            sycl::event e    = q.parallel_for(sycl::nd_range<1>(threads, 1), with_grf<GRF, decltype(body)>{ body });
            e.wait();
            times.push_back(1e-9 * (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                    e.get_profiling_info<sycl::info::event_profiling::command_start>()));
            if (plain_xor(reinterpret_cast<const uint8_t *>(out), threads * sizeof(uint32_t)) != expected(rep)) {
                wrong = true;
            }
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    }

    template <int LS, int U, int PF, int GRF = 128> void stream(size_t total, size_t threads) {
        const size_t stripe  = total / threads / (LS * U) * (LS * U);
        const double seconds = median_seconds<GRF>(threads, [&](int rep) {
            const uint8_t * base   = data + (size_t) rep * total % (size - total);
            uint32_t *      result = out;
            return [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
                const size_t id = it.get_global_id(0);
                result[id]      = fold_xor<LS / 4>(read_range<LS, U, PF>(base + id * stripe, stripe));
            };
        }, [&](int rep) { return plain_xor(data + (size_t) rep * total % (size - total), stripe * threads); });
        std::printf("stream  %5zu MiB %6zu threads  load %3d B x %d  prefetch %2d  grf %d  %7.1f us %7.1f GB/s%s\n", total / MIB,
                    threads, LS, U, PF, GRF, 1e6 * seconds, 1e-9 * stripe * threads / seconds, wrong ? "  WRONG XOR" : "");
    }

    // `used` random experts of 256, two tensors with `rows` rows of `row_bytes`; a thread reads `step` rows of each
    template <int LS, int U, int PF, int GRF = 128> void experts(int used, int rows, int row_bytes, int step) {
        const size_t bytes   = (size_t) step * row_bytes;
        const size_t expert  = (size_t) rows * row_bytes;
        const size_t tensor  = 256 * expert;
        const int    per     = rows / step;
        const size_t threads = (size_t) used * per;
        const int    layers  = (int) (size / (2 * tensor));
        int32_t *    ids     = sycl::malloc_device<int32_t>(used, q);
        std::mt19937 rng(1);
        assert(bytes % (LS * U) == 0);
        const double seconds = median_seconds<GRF>(threads, [&](int rep) {
            std::vector<int32_t> all(256);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            q.memcpy(ids, all.data(), used * sizeof(int32_t)).wait();
            const uint8_t * gate   = data + (size_t) (rep % layers) * 2 * tensor;
            const uint8_t * up     = gate + tensor;
            uint32_t *      result = out;
            const int32_t * chosen = ids;
            return [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
                const size_t id  = it.get_global_id(0);
                const size_t off = (size_t) chosen[id / per] * expert + (id % per) * bytes;
                result[id]       = fold_xor<LS / 4>(read_range<LS, U, PF>(gate + off, bytes)) ^
                             fold_xor<LS / 4>(read_range<LS, U, PF>(up + off, bytes));
            };
        }, [&](int rep) {
            std::vector<int32_t> chosen(used);
            q.memcpy(chosen.data(), ids, used * sizeof(int32_t)).wait();
            const uint8_t * gate = data + (size_t) (rep % layers) * 2 * tensor;
            uint32_t        sum  = 0;
            for (const int32_t e : chosen) {
                sum ^= plain_xor(gate + e * expert, expert) ^ plain_xor(gate + tensor + e * expert, expert);
            }
            return sum;
        });
        const double read = 2.0 * used * expert;
        std::printf("experts %5.1f MiB %6zu threads  load %3d B x %d  prefetch %2d  grf %d  rows %2d  %7.1f us %7.1f GB/s%s\n",
                    read / MIB, threads, LS, U, PF, GRF, step, 1e6 * seconds, 1e-9 * read / seconds, wrong ? "  WRONG XOR" : "");
        sycl::free(ids, q);
    }
};

int main() {
    bench b;
    std::printf("%s\n", b.q.get_device().get_info<sycl::info::device::name>().c_str());
    b.fill_random();

    for (const size_t total : { 32 * MIB, 512 * MIB }) {
        for (const size_t threads : { (size_t) 2048, (size_t) 4096, (size_t) 16384 }) {
            b.stream<128, 1, 0>(total, threads);
            b.stream<256, 1, 0>(total, threads);
            b.stream<512, 1, 0>(total, threads);
            b.stream<512, 2, 0>(total, threads);
            b.stream<256, 1, 4>(total, threads);
            b.stream<256, 1, 8>(total, threads);
            b.stream<512, 1, 4>(total, threads);
            b.stream<512, 1, 8>(total, threads);
        }
        b.stream<512, 4, 0, 256>(total, 1024);
        b.stream<512, 4, 8, 256>(total, 1024);
        b.stream<512, 8, 0, 256>(total, 1024);
    }

    // gate and up of Q4_K experts: 512 rows of 8 blocks of 144 bytes
    for (const int used : { 8, 16, 31, 48, 64 }) {
        b.experts<128, 1, 0>(used, 512, 1152, 1);
        b.experts<128, 1, 8>(used, 512, 1152, 1);
        b.experts<128, 3, 0>(used, 512, 1152, 1);
        b.experts<128, 9, 0>(used, 512, 1152, 1);
        b.experts<512, 1, 0>(used, 512, 1152, 4);
        b.experts<512, 1, 4>(used, 512, 1152, 4);
        b.experts<512, 3, 0>(used, 512, 1152, 4);
        b.experts<512, 1, 0>(used, 512, 1152, 8);
        b.experts<512, 1, 4>(used, 512, 1152, 8);
        b.experts<512, 1, 8>(used, 512, 1152, 8);
        b.experts<512, 1, 8>(used, 512, 1152, 16);
        b.experts<512, 4, 8, 256>(used, 512, 1152, 16);
    }
    return 0;
}
