// Write the timeline of the kernels and copies of a process to a file, with the Intel PTI library.
// Build: icpx -shared -fPIC -O2 kernel-trace.cpp -I$PTI/include -L$PTI/lib -Wl,-rpath,$PTI/lib -lpti_view -o kernel-trace.so
// Run:   KERNEL_TRACE=out.tsv LD_PRELOAD=$PWD/kernel-trace.so <command>, then kernel-trace.py out.tsv
// Each line: start ns, end ns, name. The kernel times are exact, the gaps between them grow with the tracing.

#include <pti/pti_view.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

FILE *     out = nullptr;
std::mutex out_mutex;

void buffer_requested(unsigned char ** buf, size_t * size) {
    *size = 8u << 20;
    *buf  = static_cast<unsigned char *>(std::malloc(*size));
}

void buffer_completed(unsigned char * buf, size_t, size_t used) {
    std::lock_guard<std::mutex> lock(out_mutex);
    pti_view_record_base *      rec = nullptr;
    while (ptiViewGetNextRecord(buf, used, &rec) == PTI_SUCCESS) {
        if (rec->_view_kind == PTI_VIEW_DEVICE_GPU_KERNEL) {
            const auto * k = reinterpret_cast<const pti_view_record_kernel *>(rec);
            std::fprintf(out, "%lu\t%lu\t%s\n", k->_start_timestamp, k->_end_timestamp, k->_name);
        } else if (rec->_view_kind == PTI_VIEW_DEVICE_GPU_MEM_COPY) {
            const auto * c = reinterpret_cast<const pti_view_record_memory_copy *>(rec);
            std::fprintf(out, "%lu\t%lu\tcopy %s to %s, %lu bytes\n", c->_start_timestamp, c->_end_timestamp,
                         ptiViewMemoryTypeToString(c->_mem_src), ptiViewMemoryTypeToString(c->_mem_dst), c->_bytes);
        }
    }
    std::free(buf);
}

constexpr pti_view_kind views[] = { PTI_VIEW_DEVICE_GPU_KERNEL, PTI_VIEW_DEVICE_GPU_MEM_COPY };

__attribute__((constructor)) void start() {
    const char * path = std::getenv("KERNEL_TRACE");
    out               = path ? std::fopen(path, "w") : nullptr;
    if (!out) {
        return;
    }
    ptiViewSetCallbacks(buffer_requested, buffer_completed);
    for (pti_view_kind view : views) {
        ptiViewEnable(view);
    }
}

__attribute__((destructor)) void stop() {
    if (!out) {
        return;
    }
    for (pti_view_kind view : views) {
        ptiViewDisable(view);
    }
    ptiFlushAllViews();
    std::fclose(out);
}

}  // namespace
