# Defect ledger

This is the project's running record of defects, hardware/OS/toolchain constraints, and disproved optimization hypotheses discovered during the `llama.cpp` RTX 4070 (`AD104` / `sm_89`) optimization work.
It uses a one-file-per-entry ledger layout (`docs/DEFECTS.md` index + one file per entry at `docs/defects/DEF-<NNN>.md`, with no non-entry files inside `docs/defects/`).
Entries are never deleted. A status changes only with measured evidence.

This ledger covers the CUDA work only. Results and failed attempts of the SYCL backend on the Intel Arc Pro B70 are in [bibliography/STATUS.md](bibliography/STATUS.md), and the lessons of both are in [PLAYBOOK.md](PLAYBOOK.md).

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
