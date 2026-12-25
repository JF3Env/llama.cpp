# Defect ledger

This is the project's running record of defects, hardware/OS/toolchain constraints, and disproved optimization hypotheses discovered during the `llama.cpp` RTX 4070 (`AD104` / `sm_89`) optimization work.
It uses a one-file-per-entry ledger layout (`docs/DEFECTS.md` index + one file per entry at `docs/defects/DEF-<NNN>.md`, with no non-entry files inside `docs/defects/`).
Entries are never deleted. A status changes only with measured evidence.

Up to `DEF-029` this ledger covers the CUDA work only. From `DEF-030` on it also lists defects of the SYCL backend on the Intel Arc Pro B70, in a [section of their own](#sycl-backend-on-the-arc-pro-b70). Results and failed attempts of the SYCL work are in [bibliography/STATUS.md](bibliography/STATUS.md), and the lessons of both are in [PLAYBOOK.md](PLAYBOOK.md).

Status values:

- `OPEN`: found, not fixed.
- `FIXED-UNVERIFIED`: a change exists, but its check has not run or has not passed yet.
- `FIXED`: the change exists and the named verification/ABBA/regression check passes.
- `WONTFIX`: kept as is (physical hardware/OS/toolchain ceiling, CLI design split, or disproved optimization hypothesis recorded so future sessions do not repeat it), with the evidence recorded.
- `NOT-A-DEFECT`: investigated; the behavior is expected or an upstream item is redundant/inapplicable, with the measurement recorded.

The summary table is an index in numeric ID order. If a cell disagrees with the latest status line of its entry, the entry line is authoritative.

## Hardware constraints and disproved hypotheses

Hardware ceilings (`DEF-003`, `DEF-006`, `DEF-007`, `DEF-008`, `DEF-009`), host toolchain/CLI rules (`DEF-011`, `DEF-012`, `DEF-013`, `DEF-015`), and reverted optimization experiments (`DEF-017` through `DEF-029`) are tracked in this ledger alongside software bugs (`DEF-001`, `DEF-002`, `DEF-004`, `DEF-005`, `DEF-010`, `DEF-016`) so that negative results and silicon laws survive session boundaries. Sources: `profiling/RTX4070_OPTIMIZATION_REPORT.md`, `profiling/HANDOVER_WAVE9.md`, and `profiling/wave14/` JSON/nsys archives.

## Summary

| ID | Found | Area | Status |
|---|---|---|---|
| [DEF-001](defects/DEF-001.md) | 2026-12-16 | Linux MoE cache, pinned host DMA, hybrid model loading | FIXED |
| [DEF-002](defects/DEF-002.md) | 2026-12-16 | ggml-cuda, q8_1_cache, MoE cache async side streams | FIXED |
| [DEF-003](defects/DEF-003.md) | 2026-12-16 | ggml-cuda, MoE cache_fill SM contention | WONTFIX |
| [DEF-004](defects/DEF-004.md) | 2026-12-13 | ggml-cuda, FP64 SASS penalty on sm_89 | FIXED |
| [DEF-005](defects/DEF-005.md) | 2026-12-13 | ggml-cuda, local memory register spills | FIXED |
| [DEF-006](defects/DEF-006.md) | 2026-12-16 | RTX 4070 hardware, 12 GiB VRAM capacity ceilings | WONTFIX |
| [DEF-007](defects/DEF-007.md) | 2026-12-14 | RTX 4070 hardware, AD104 shared memory 1 KiB CTA reservation | WONTFIX |
| [DEF-008](defects/DEF-008.md) | 2026-12-13 | RTX 4070 hardware, bandwidth, SM count, PCIe, and PDL ceilings | WONTFIX |
| [DEF-009](defects/DEF-009.md) | 2026-12-16 | ggml-cuda, CUDA Graph capture, async streams and dynamic shapes | WONTFIX |
| [DEF-010](defects/DEF-010.md) | 2026-12-14 | NVCC compiler, SMEM addrspace(3) pointer alignment and IQ byte casts | FIXED |
| [DEF-011](defects/DEF-011.md) | 2026-12-13 | CUDA toolchain, ncu profiling binary and clock-control traps | WONTFIX |
| [DEF-012](defects/DEF-012.md) | 2026-12-13 | benchmarking harness, external GPU contention and clock jitter | WONTFIX |
| [DEF-013](defects/DEF-013.md) | 2026-12-14 | Qwen 4 CLI, NTFS-3G FUSE seek jitter and PLE loading (-lzm off) | WONTFIX |
| [DEF-014](defects/DEF-014.md) | 2026-12-16 | speculative decoding, 12 GiB VRAM MoE cache trade-off on UD-IQ4_XS | NOT-A-DEFECT |
| [DEF-015](defects/DEF-015.md) | 2026-12-16 | CLI tooling, llama-completion vs llama-cli flag differences | WONTFIX |
| [DEF-016](defects/DEF-016.md) | 2026-12-16 | ggml-cuda, dsv4-hc Q4_K lane mapping, nt>1 weight re-read, and GDN BF16 precision | FIXED |
| [DEF-017](defects/DEF-017.md) | 2026-12-16 | negative experiment, moe_weighted_reduction into dsv4_hc_post fusion | WONTFIX |
| [DEF-018](defects/DEF-018.md) | 2026-12-14 | negative experiment, mmq split-padded 2x LDS.32 IQ LUT | WONTFIX |
| [DEF-019](defects/DEF-019.md) | 2026-12-14 | negative experiment, IQ2_S SMEM LUT removal in mmq vs addition in mmvq half-warp | WONTFIX |
| [DEF-020](defects/DEF-020.md) | 2026-12-14 | negative experiment, dsv4_hc_post_rms_norm_mul L2 thrash above 128 tokens | WONTFIX |
| [DEF-021](defects/DEF-021.md) | 2026-12-14 | negative experiment, mmvq Q8_0 LDG.128 and cp.async | WONTFIX |
| [DEF-022](defects/DEF-022.md) | 2026-12-14 | negative experiment, mmq-few __funnelshift_r and pipeline variants | WONTFIX |
| [DEF-023](defects/DEF-023.md) | 2026-12-14 | negative experiment, routing narrow Q8_0 from mmq-few to MMVQ | WONTFIX |
| [DEF-024](defects/DEF-024.md) | 2026-12-14 | upstream sync audit, PR #34122 TAG_CONVERT_SCRATCH and inapplicable PRs | NOT-A-DEFECT |
| [DEF-025](defects/DEF-025.md) | 2026-12-13 | negative experiment, L2 persistence window and PTX L1/L2 evict_first hints | WONTFIX |
| [DEF-026](defects/DEF-026.md) | 2026-12-13 | negative experiment, consumer Q8_1, wide small_k, MoE rows_innermost, and atomicAdd router fusion | WONTFIX |
| [DEF-027](defects/DEF-027.md) | 2026-12-16 | negative experiment, IQ4_XS 1-row/warp and 32-row/CTA inline Q8_1, Q8_0 sk_unroll=4, dsv4_hc Q6_K nw=8 | WONTFIX |
| [DEF-028](defects/DEF-028.md) | 2026-12-16 | negative simulation, causal LFU expert eviction vs ClassLRU on UD-IQ4_XS | WONTFIX |
| [DEF-029](defects/DEF-029.md) | 2026-12-16 | negative experiment, CPU execution of MoE cache misses and host KV (-nkvo) on UD-IQ4_XS | WONTFIX |

## SYCL backend on the Arc Pro B70

These entries have no file of their own. The details, the numbers and the tests are in the linked entries of the bibliography. The first three let a recorded graph (SYCL command graph) run again after something had changed that its tensors do not show. All three passed every operator test, and two of them hit a user.

| ID | Found | Area | Defect | Repair and check | Status |
|---|---|---|---|---|---|
| `DEF-030` | 2026-12-24 | ggml-sycl, `ensure_top_k_rows_buf()`, recorded graphs | the buffer was freed when a batch of 512 tokens needed a larger one, at about 32k tokens of context and more. Graphs of small batches that were recorded before still used the old address: SIGSEGV in the driver, later page faults of the GPU and an endless wait | earlier buffers stay until the context ends, `8e09d4470`. `test-graph-replay`, and one conversation up to 403,449 tokens without a fault ([BIB-494](bibliography/BIB-494.md)) | FIXED |
| `DEF-031` | 2026-12-24 | ggml-sycl, weights reordered in place, recorded graphs | the 512-token pass of the drafter was recorded with the weights in the layout of the file, then a small batch reordered them. The replay read them wrong: NaN in the cache of the drafter, 0 drafts accepted, about 200 to 35 tok/s. The text stayed right | counter of layout changes, no conversion while the queue records, `bd70d5f36`. Drafter dead in 3 of 4 trials before, alive in 12 of 12 after ([BIB-494](bibliography/BIB-494.md)) | FIXED |
| `DEF-032` | 2026-12-24 | ggml-sycl, key of a recorded graph | recordings were found by shapes and addresses, and a new buffer can get the address of a freed one | id of the buffer in the hash, `bd70d5f36`. `test-graph-replay` has a case for it: 91 cases OK, and 20 of 92 fail on the build before ([BIB-494](bibliography/BIB-494.md)) | FIXED |
| `DEF-033` | 2026-12-24 | Level Zero runtime, reset of a GPU engine | after a reset of an engine the runtime waits forever and reports no error, so the server hangs | not in our code. `profiling/intel/long_context.py` reads the kernel log and ends with an error. The server itself has no such check ([BIB-494](bibliography/BIB-494.md)) | OPEN |
| `DEF-034` | 2026-12-25 | ggml-sycl, hyper-connections of a prompt | prompts are 1.1% slower since `595cb02d8`: 8192 tokens with 2573 instead of 2600 tok/s. The two launches for up to 8 tokens need their matrices in tiles, and a batch of 512 tokens then reads the same tiles, with 13.6 of 196 ms per batch | none yet. Compare the tiles with the former layout for 512 tokens on `down` and `up` alone | OPEN |
| `DEF-035` | 2026-12-25 | `docs/backend/SYCL.md`, recorded graphs | the page gives 8 as the default of `GGML_SYCL_GRAPH_RECORD_THRESHOLD` (in the table and in the section on SYCL graphs) and 10 as the one of `GGML_SYCL_GRAPH_EVICTION_TIMEOUT`. The code has 2 and 120 since `0ec375ecc` | none yet. Either the page or the code has to change. The advice in the section, 256 / ubatch and the size of the drafts, was found with the default of 8 | OPEN |
| `DEF-036` | 2026-12-25 | ggml scheduler, inputs with 0 bytes | the graph of the target reads the state of its recurrent layers through views of an input that are empty when a single sequence works in place (`s_copy_rows`, `s_copy_tail` in `src/llama-graph.cpp`). `ggml_backend_sched_copy_input()` copies inputs from the host without a wait only if they have more than 0 bytes. An empty one takes the path for results of another backend: it flushes the inputs collected so far and waits for the card. This costs a launch and about 17 us in each pass of the target. Nothing is wrong in the results. The path follows from the code. The profile of the host shows the wait, and a timeline shows two copy launches in front of the target and only one in front of the drafter | none yet. Return at once for 0 bytes, then look for a single copy launch in the timeline ([BIB-500](bibliography/BIB-500.md)) | OPEN |
| `DEF-037` | 2026-12-25 | ggml-sycl, schedule of the experts for batches of more than 8 tokens | the insertion sort that keeps the rows of each expert in a fixed order (`9d1ccba0e`) runs in the memory of the card, one work-item for each expert. The launch takes 590 us instead of 19 us (medians of two timelines, 512 tokens), 22.8 ms in 40 layers or 11% of a batch of a prompt. The results are right, and the time of a round does not change, so no benchmark of the decode speed showed it | none yet. Count the smaller expert numbers instead of sorting, as the CUDA backend does. That gives the same list in about 5 us ([BIB-501](bibliography/BIB-501.md), `CAND-966`) | OPEN |
| `DEF-038` | 2026-12-25 | server and `common/sampling.cpp`, requests with tools | `common_sampler_n_best()` returns 0 for each request with a grammar or a limit for the thinking. A request with tools and `tool_choice: auto` always has a lazy grammar, also while it waits for a tool call and changes nothing. So the target uses the full output head and sends all scores to the host. Each verified row costs 0.99 instead of 0.69 ms behind 400,000 tokens, 1.2 to 2.1 ms per round, and the same 48 prompts run at 291.1 instead of 346.2 tok/s. The results are right. All benchmarks before 2026-12-25 sent requests without tools, so none of them showed it | being written. The list of the best tokens comes from the card, the chosen token is checked against the grammar as today, and all scores of a single row are calculated on demand when the grammar rejects the token ([BIB-486](bibliography/BIB-486.md), section 8, `CAND-970`) | OPEN |
| `DEF-039` | 2026-12-25 | model loader, `--load-mode mlock` with a card | without `--no-host`, `make_cpu_buft_list()` puts each tensor of the CPU into the host buffer of the first device. For SYCL this is memory of the xe driver, which nothing pins. `mlock()` skips mappings of a driver and still reports success (`mlock_fixup()` in Linux 7.0), so there is no warning, and `VmLck` stays 0. The kernel wrote the 10.7 GB of the embedding table to shared memory and back again and again, although 37 GB were free. A prompt of 250,000 tokens was read with 370 instead of about 1,000 tok/s, and single batches of 512 tokens took 4.9 s. The answers were right. A mapped model hides the defect, because its tensors stay in the mapping of the file | `--no-host` in the service: `VmLck` 11,250,256 kB, 70,083 tokens read with 2,376 tok/s. The code is not changed. With `mlock` the loader should take the CPU buffer, or say that it could not lock ([BIB-479](bibliography/BIB-479.md)) | OPEN |

Two older defects of this backend, both repaired on 2026-12-24, are described in [STATUS.md](bibliography/STATUS.md#the-text-did-not-repeat): the order of the rows in the expert schedule (`9d1ccba0e`), whose repair is the reason for `DEF-037`, and a convolution state that was overwritten too early (`7f8a44658`).
