# SYCL development on Intel GPUs

Container workflow for building, validating and profiling the llama.cpp SYCL backend on Intel GPUs (the UHD 770 iGPU now, an Arc Pro B70 later). The container gets only the Intel render nodes; the NVIDIA GPUs stay untouched.

## Image

```sh
podman build -t localhost/llama-sycl-dev:latest -f profiling/intel/Containerfile profiling/intel
```

oneAPI 2026.2 (icpx, oneMKL), oneDNN 2026.1, the GPU runtime from the kobuk-team PPA (compute-runtime 26.44.40734.11, IGC 2.43.10, Level Zero 1.34.0), unitrace, and the build dependencies of a local SYCL runtime.

## Scripts

| Script | Purpose |
|---|---|
| `run.sh [cmd...]` | run a command in the image, with the repo, `/projects/intel-src` and the models mounted |
| `build.sh jit\|bmg` | build llama.cpp into `build-sycl` (JIT) or `build-sycl-bmg` (AOT for BMG-G31); `JOBS`, `TARGETS` |
| `validate.sh ops\|archs\|ppl\|tools [build]` | test-backend-ops in 6 serial groups, test-llama-archs, CPU vs SYCL perplexity, unitrace and IGC dumps; results in `results/<build>/` |
| `build-sycl-rt.sh [reconfigure]` | build the SYCL runtime and the Level Zero adapters from `/projects/intel-src/intel-llvm` into `/projects/intel-src/build-sycl-rt` |
| `spills.py <build log>` | list the kernels with register spills in the log of an AOT build |
| `spill-check.sh <source>` | compile one source ahead of time for one GPU (`DEVICE`) and list its spills, in about 20 s |
| `variant.sh <name> <source>...` | build a `libggml-sycl.so` where some sources get an extra macro (`DEFINE`), to compare kernel variants |
| `fa-bench.cpp` | time the flash attention kernel alone, about 0.3 s per case |
| `perf-compare.py OLD NEW [param...]` | compare two builds from repeated `fa-bench` or `test-backend-ops perf` logs |
| `patches/sycl-debug.patch` | debug switches for the backend (pool poisoning, sync per op, hash per node); not for commit |

```sh
profiling/intel/run.sh env JOBS=8 profiling/intel/build.sh jit
profiling/intel/run.sh profiling/intel/validate.sh ops
```

## Local SYCL runtime

`/projects/intel-src` holds the sources of the Intel stack at the versions of the image:

| Directory | Source | Version |
|---|---|---|
| `intel-llvm` | intel/llvm (SYCL runtime, Unified Runtime) | branch `sycl-rel-7_2` (oneAPI 2026.2, SYCL ABI 9), local fixes on branch `llama-local` |
| `compute-runtime` | intel/compute-runtime (Level Zero / OpenCL driver) | `26.44.40734.11` |
| `igc` | intel/intel-graphics-compiler | `v2.43.10` |
| `level-zero` | oneapi-src/level-zero (loader) | `v1.34.0` |

The runtime build takes about 5 minutes from scratch and seconds after a change. It runs in a clean environment, without the oneAPI variables, so no oneAPI header or library gets into it. The llama.cpp binaries stay as they are: `SYCL_RT=local` puts the local `libsycl.so.9`, UMF and the adapters ahead of the oneAPI ones.

```sh
profiling/intel/run.sh profiling/intel/build-sycl-rt.sh
SYCL_RT=local profiling/intel/run.sh build-sycl/bin/test-backend-ops test -b SYCL0 -o ADD
```

Fix loop: commit the change on `llama-local` in `intel-llvm`, rebuild with `TARGETS=sycl` (or the adapter target), then compare the same test with `SYCL_RT=oneapi` and `SYCL_RT=local`.

## Register spills

`logs/spills-before.txt` lists 167 kernels with spills in the AOT build for the B70. A kernel in the list is not always a kernel that runs: with the default settings the B70 never picks 150 of them.

| Kernels | Max spill | When the B70 runs them |
|---|---|---|
| 96 ESIMD GEMM | 74 | only with `GGML_SYCL_MMID_ESIMD=2` |
| 17 with a 32x64 XMX tile (GEMM, lightning indexer) | 173 | only with a shape mask; `xmx_rank` puts this tile last |
| 37 vector attention with quantized K or V | 28 | never: quantized caches take the DPAS or the tile kernel |
| 12 tile attention (head sizes 40, 64, 72, 80, 96, 512, 576, and 256 with softcap) | 69 | models with these head sizes |
| 2 quantize to Q1_0, 2 fused GLU with 3 columns, 1 RWKV | 39 | yes |

What the vector attention kernel showed on the UHD 770:

- The spill count does not predict the speed. Leaving only the K loop rolled gave more spills in some kernels and still made them faster. Time every variant.
- A kernel with spills depends on what ran before it. After a kernel of head size 512, the one of head size 256 with 2 queries took 29% more time in the same process. The likely cause is the scratch memory, which grows to the largest kernel. Without the spills the effect is gone. Time the cases in more than one order.
- Check that the case reaches the kernel: the vector kernel needs `n_kv` to be a multiple of 256, and a cache with 4099 cells takes the tile kernel.

## To measure on the B70

- Vector attention with an F16 cache, head size 256, 1 query: the B70 picks this kernel, and it had no spill before the loops were left rolled. Compare `fa-bench SYCL0 4096 256,1,f16,f16` and `fa-bench SYCL0 65536 256,1,f16,f16` with the library before and after the change.
- The same for head size 512 (`512,1,f16,f16`). With the loops left rolled most of its register demand is gone, so check also that the large register file still pays off (`use_large_grf` in `fattn-vec.hpp`).

## Known issues

- oneMKL `gemm` is not deterministic run to run on the GPU by default; it shows in the MoE router GEMM. `run.sh` sets `MKL_CBWR=AUTO`, the reproducible mode of oneMKL, which test-llama-archs needs for the roundtrip check. On the UHD 770 it costs 0.7% in decode and nothing in prefill. `MKL_CBWR=` (empty) turns it off for a comparison.
- With `SYCL_CACHE_PERSISTENT=1`, oneAPI 2026.2 crashes in `getSortedImages` (intel/llvm #23200). The local runtime has the fix.
- The iGPU has no memory of its own: it takes system RAM, which the services on this machine also use. Parallel workers (`-j`) and parallel processes can exhaust it; the runtime then returns `OUT_OF_HOST_MEMORY` / `OUT_OF_DEVICE_MEMORY`, and the backend calls `std::exit(1)` from a worker thread, so the other workers print wrong results while the process tears down, then it segfaults. Two GPU hangs (i915 "CS error") happened in such runs, before the Q1_0 fixes; they did not come back in five parallel runs after the fixes. `validate.sh` runs one serial process per op group. If a hang comes back, `sudo cat /sys/class/drm/card1/error` holds the GPU error state.
