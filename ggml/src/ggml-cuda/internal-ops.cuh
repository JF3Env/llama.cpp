#include "common-context.cuh"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[5] = {};
    cudaEvent_t  event      = nullptr;
    cudaEvent_t  event_call = nullptr; // the arguments of the last host call are in host memory

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the stream after them
    std::vector<const ggml_tensor *> calls; // host calls that did not join yet, on the last stream

    // a host call rings a doorbell in mapped memory, a thread of the backend calls the function and answers in the same memory,
    // and a kernel waits for the answer: no node of the CUDA runtime waits for the host, so a call does not wait for a graph launch
    static constexpr int max_requests = 4096;
    struct host_request {
        void (*fn)(void *);
        void * user;
    };
    std::vector<std::unique_ptr<host_request>> requests;                    // of all the host calls of the context, the captured graphs keep them
    std::atomic<host_request *>                table[max_requests] = {};    // the requests by their index in the doorbell
    int32_t *                                  bell = nullptr;              // see CUDA_HOST_CALL_RING
    int32_t *                                  ring = nullptr;              // the count of RING, in device memory
    std::atomic_flag                           serving = ATOMIC_FLAG_INIT;  // a thread calls the functions now
    std::atomic<int64_t>                       t_arm{0};                    // when the last graph was queued, in us
    std::atomic<bool>                          sleeping{false};
    std::atomic<bool>                          stop{false};
    std::mutex                                 mtx;
    std::condition_variable                    cv;
    std::thread                                poller;

    ~ggml_cuda_internal_async();
};

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// join the open copies and book ops, so that a capture can end; false, and no join, while a host call is open
bool ggml_cuda_internal_async_cut(ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// before the backend waits for its stream: call the functions of the host calls of the stream, until it is idle
void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx);

// before a graph is queued: the thread that calls the functions of the host calls polls their doorbells
void ggml_cuda_internal_async_arm(ggml_backend_cuda_context & ctx);

// reorder independent compute subgraphs (e.g. MoE shared experts) into open async windows so they overlap side-stream work
void ggml_cuda_internal_async_reorder(ggml_cgraph * cgraph);
