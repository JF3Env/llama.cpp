# Bibliography and scientific model registry

This index catalogues the verified mathematical, algorithmic, and hardware foundations behind the `llama.cpp` RTX 4070 (`AD104` / `sm_89`) optimization project.
It uses a one-file-per-entry layout (`docs/bibliography/README.md` + `docs/bibliography/BIB-<NNN>.md`), keeping this top-level index inside `docs/` so no files outside `docs/` are created or modified.

Provenance tags used inside each entry strictly separate literature citations from local code verification and silicon measurements (see [bibliography/README.md](bibliography/README.md)):
- `STANDARD_REFERENCE`: canonical published work or vendor manual cited without claiming unopened page/equation numbers.
- `VERIFIED_SOURCE_CODE`: exact formula, data structure, or kernel mechanism read directly from `/projects/llama.cpp`.
- `MEASURED_LOCAL`: quantitative timing, bandwidth, memory ceiling, spill count, or perplexity measured on this machine's RTX 4070 (`sm_89`, CUDA `13.4.92`, Driver `620.73.04`).
- `DERIVED`: analytical identity or roofline bound derived from verified hardware specs or source definitions.
- `ASSUMED`: empirical heuristic boundary scoped to the tested workloads (`Qwen3.8-27B` and `Qwen4-35B-A3B`).
- `WEB_VERIFIED`: the arXiv abstract page, DOI record (OpenAlex), vendor documentation page or repository was opened and its title and identifiers were checked against the citation. Numbers quoted from a paper are the paper's claims, not local measurements.
- `CANDIDATE`: a technique that is not implemented in this fork. Its gain on the RTX 4070 is an estimate until a `MEASURED_LOCAL` ABBA result exists.

Entry `BIB-033` collects numerical verification methods (certified pruning, exact sums, error budgets, measurement statistics) that keep kernel work bit-reproducible. Entries `BIB-015` to `BIB-032` are a literature survey (2023-2026 plus canonical foundations) of techniques not yet in the fork. Each one was checked against the code and the negative results in [DEFECTS.md](DEFECTS.md), so it does not repeat a disproved hypothesis.

## Summary

| ID | Topic | Provenance | Area |
|---|---|---|---|
| [BIB-001](bibliography/BIB-001.md) | NVIDIA Ada Lovelace (`AD104`, `sm_89`) microarchitecture and roofline model | `STANDARD_REFERENCE`, `MEASURED_LOCAL`, `DERIVED` | hardware architecture, occupancy, roofline |
| [BIB-002](bibliography/BIB-002.md) | FlashAttention tiled online softmax and mask-skipped GPU attention | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `fattn-mma-f16.cuh`, `fattn-common.cuh`, `fattn-vec.cuh` |
| [BIB-003](bibliography/BIB-003.md) | Gated DeltaNet (GDN) linear attention, chunked WY recurrence, and FP16 state compression | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `gated_delta_net.cu`, `gated-delta-net-mma.cu`, `ssm-conv.cu` |
| [BIB-004](bibliography/BIB-004.md) | Sparse Mixture-of-Experts (MoE) routing and overlapped two-pass GPU-host expert caching | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `topk-moe.cu`, `moe-weighted-reduction.cu`, `internal-ops.cu`, `llama-moe-cache.cpp` |
| [BIB-005](bibliography/BIB-005.md) | DeepSeek-V4 / Qwen 4 Hyper-Connections (`dsv4_hc`) and Per-Layer Embeddings (PLE) | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `dsv4-hc.cu`, `fusion.cu`, `qwen4exp.cpp`, `common.cpp` |
| [BIB-006](bibliography/BIB-006.md) | Qwen Sparse Attention (QSA) Lightning Indexer and grouped Top-K selection | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `lightning-indexer.cu`, `top-k-mask.cu`, `top-k.cu`, `rope.cu` |
| [BIB-007](bibliography/BIB-007.md) | Post-training K-Quantization (`Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q3_K`) superblock format | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `vecdotq.cuh`, `mmq-load-tiles.cuh`, `mmq-few.cu`, `mmvq.cu` |
| [BIB-008](bibliography/BIB-008.md) | Importance/Lattice Quantization (`IQ1`, `IQ2`, `IQ3`, `IQ4`) codebooks, integer folding, and LUT staging | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `vecdotq.cuh`, `mmq-load-tiles.cuh`, `mmq-few.cu`, `mmvq.cu` |
| [BIB-009](bibliography/BIB-009.md) | Dynamic `Q8_0`/`Q8_1` activation quantization, intra-graph `q8_1_cache`, and producer fusion | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `common.cuh`, `q8_1-few-store.cuh`, `quantize.cu`, `ggml-cuda.cu` |
| [BIB-010](bibliography/BIB-010.md) | INT8 DP4A vector dot products and `mma.sync` Tensor Core quantized GEMM (`MMVQ`, `MMQ-Few`, `MMQ`) | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `mmvq.cu`, `mmq-few.cu`, `mmq.cu`, `mmq-config-ampere.cuh`, `mmvf.cu` |
| [BIB-011](bibliography/BIB-011.md) | KV cache quantization (`F16`, `Q8_0`, `Q4_0`) and 12 GiB VRAM capacity modeling | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `llama-kv-cache.cpp`, `fattn-vec.cuh`, `profiling/wave14/` |
| [BIB-012](bibliography/BIB-012.md) | Lossless speculative decoding: Multi-Token Prediction (MTP), DFlash, and n-gram suffix extension | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `common/speculative.cpp`, `llama-context.cpp`, `ggml-cuda.cu` |
| [BIB-013](bibliography/BIB-013.md) | Warp-level CUDA primitives, PTX `LOP3`/`PRMT`/`REDUX` bit tricks, and Barrett fast division | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `common.cuh`, `topk-moe.cu`, `mmq.cuh`, `mmq-few.cu`, `cpy.cu` |
| [BIB-014](bibliography/BIB-014.md) | CUDA Graphs, asymmetric first-chunk launch ramp, and rigorous GPU benchmarking protocol | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL` | `ggml-cuda.cu`, `profiling/wave14/abba_iq4xs.py` |
| [BIB-015](bibliography/BIB-015.md) | Query-aware KV page selection (Quest, Twilight, Slow-Fast refresh) for long-context decode | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `DERIVED`, `CANDIDATE` | `fattn-vec.cuh`, `set-rows.cu`, `llama-kv-cache.cpp` |
| [BIB-016](bibliography/BIB-016.md) | QSA/DSA indexer acceleration: fused top-k, seeded top-k, hierarchical and cross-layer index reuse | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `DERIVED`, `CANDIDATE` | `lightning-indexer.cu`, `top-k.cu`, `qwen4exp.cpp` |
| [BIB-017](bibliography/BIB-017.md) | Low-bit rotated KV-cache quantization (TurboQuant, PolarQuant, QJL, KIVI, KVQuant) | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `DERIVED`, `CANDIDATE` | `fwht.cu`, `fattn-vec.cuh`, `llama-kv-cache.cpp` |
| [BIB-018](bibliography/BIB-018.md) | Prefix reuse for hybrid attention + GDN models and multi-agent KV sharing | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `DERIVED`, `CANDIDATE` | `tools/server`, `llama-memory-hybrid*.cpp` |
| [BIB-019](bibliography/BIB-019.md) | GDN state under speculative verification (TreeWY, ReplaySSM, HybridSpec) and low-precision state | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `DERIVED`, `CANDIDATE` | `gated_delta_net.cu`, `common/speculative.cpp` |
| [BIB-020](bibliography/BIB-020.md) | Attention scheduling on Ada: split-KV, Lean/Stream-K attention, FP8/INT8 prefill attention; measured sm_89 mma rates | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `CANDIDATE` | `fattn-vec.cuh`, `fattn-mma-f16.cuh`, `profiling/wave15_research/` |
| [BIB-021](bibliography/BIB-021.md) | Rotation plus cheap-decode weight formats: Hadamard folding, Q2_0/PTQ1_0, small MSE-optimal grids | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `DERIVED`, `CANDIDATE` | `mmvq.cu`, `vecdotq.cuh`, `quantize.cu` |
| [BIB-022](bibliography/BIB-022.md) | Codebook, lattice and trellis weight quantization and their math foundations (Lloyd-Max, E8, TCQ, GPTQ, QTIP) | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `DERIVED`, `ASSUMED`, `CANDIDATE` | `ggml-common.h`, `tools/quantize` |
| [BIB-023](bibliography/BIB-023.md) | Low-bit decode idioms (LOP3, IMAD+XOR, LUT decode) and sm_89 instruction facts | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `CANDIDATE` | `vecdotq.cuh`, `mmq-load-tiles.cuh`, `mmq-few.cu` |
| [BIB-024](bibliography/BIB-024.md) | GPU numeric primitives: invariant division, online normalizer, reproducible sums, top-k, sorting-free sampling | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `CANDIDATE` | `common.cuh`, `top-k.cu`, `argmax.cu`, sampling |
| [BIB-025](bibliography/BIB-025.md) | Speculative decoding cost model, verify-cost slope, adaptive draft length under static graphs, trees, lossless verification variants | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `CANDIDATE` | `common/speculative.cpp`, `ggml-cuda.cu` graph slots |
| [BIB-026](bibliography/BIB-026.md) | Draft sources (suffix automata, MTP re-distillation, target-state drafters) and MoE-aware speculation (expert union, cache-only drafting) | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `CANDIDATE` | `common/speculative.cpp`, `llama-graph.cpp`, `llama-moe-cache.cpp` |
| [BIB-027](bibliography/BIB-027.md) | Lossless MoE expert offloading: draft-aware Belady eviction, cross-layer prefetch, cost-aware admission | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `DERIVED`, `CANDIDATE` | `internal-ops.cu`, `llama-moe-cache.cpp` |
| [BIB-028](bibliography/BIB-028.md) | Lossy MoE compute reduction: dynamic expert count, cache-aware routing, mixed-precision experts, activation sparsity | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `CANDIDATE` | `topk-moe.cu`, `llama-quantize` |
| [BIB-029](bibliography/BIB-029.md) | Kernel-boundary removal on sm_89: regional megakernels, persistent kernels, conditional and device-updatable graph nodes | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `CANDIDATE` | `ggml-cuda.cu`, `fusion.cu`, `mmvq.cu` |
| [BIB-030](bibliography/BIB-030.md) | Performance modeling: roofline, instruction roofline, Little's law, short-burst floor, Ada microbenchmark constants | `WEB_VERIFIED`, `MEASURED_LOCAL`, `DERIVED`, `ASSUMED` | `profiling/` |
| [BIB-031](bibliography/BIB-031.md) | Benchmark methodology: variance components, paired interleaving, bootstrap ratio intervals, clock/power control | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `CANDIDATE` | `profiling/wave14/abba_iq4xs.py` |
| [BIB-032](bibliography/BIB-032.md) | Small-batch GEMM/GEMV decomposition: Stream-K runtime model, fused fixup, GEMV/MMQ crossover, autotuning | `WEB_VERIFIED`, `VERIFIED_SOURCE_CODE`, `MEASURED_LOCAL`, `CANDIDATE` | `mmq.cuh`, `mmq-config-ampere.cuh`, `mmvq.cu` |
| [BIB-033](bibliography/BIB-033.md) | Numerical verification methods for kernel work: certified block pruning with exact fallback, order-independent fixed-point sums, counter RNG, stage error budgets, quantization correlation ceiling, trace accounting, best-of-N significance | `STANDARD_REFERENCE`, `VERIFIED_SOURCE_CODE`, `DERIVED`, `CANDIDATE` | `lightning-indexer.cu`, `fattn-vec.cuh`, sampling, `profiling/` |

## Candidate techniques ranked for this machine

The ranking orders `CANDIDATE` techniques by expected gain on the RTX 4070 for the project workloads (`Qwen3.8-27B`, `Qwen4-35B-A3B` with `-lzm off`, speculative MTP/DFlash, `UD-IQ4_XS` with PCIe-streamed experts), divided by effort and risk. Gains quoted are from the cited papers or `DERIVED` bounds, not local measurements. Lossless means the greedy SHA-256 output gate must stay exact. Each technique has a stable `CAND-NN` id. Cite it in commit messages, `DEF` entries and wave reports. When one is implemented and measured, mark it here as done with its commit and ABBA result, and move its entry's tag from `CANDIDATE` to `MEASURED_LOCAL`. If it loses, open a `DEF` entry for the negative result.

Tier 0: measure first. These are cheap, need no engine change, and decide the order of the tiers below.
1. `CAND-01` Verify-cost slope $\beta$ per graph slot: `llama-bench -p 1,2,4,5,8,16 -n 64 -d 512 -r 5` (`BIB-025`). If $\beta \approx 0.25$, as measured on an RTX 3090, verify cost limits the speculative path more than acceptance does.
2. `CAND-02` Per-node graph floor $t_b$, read from the gap histogram of a real decode nsys trace (busy-union accounting, `BIB-033` method 6) or from the `cudaGraphsPerfScaling` sample, times the node count per token (`BIB-029`). This gives the upper bound for all fusion work.
3. `CAND-03` Indexer + top-k share of Qwen4 decode at 32K-256K (`BIB-016`), and attention share of Qwen3.8-27B decode at depth (`BIB-015`).
4. `CAND-04` `Q2_0` vs `IQ2_S`/`IQ2_XXS` MMVQ on the Qwen4 expert shapes (`BIB-021`).
5. `CAND-05` Benchmark harness: GPU-busy guard, NVML clock and power logging, variance components and a bootstrap interval on the ratio (`BIB-031`), plus a sign test, order-statistic median intervals and a best-of-N threshold for sweeps (`BIB-033` method 7). A "3/3" win has one-sided sign-test $p = 0.125$.
6. `CAND-06` Pruning share of a certified exact top-k for the Qwen4 indexer at 64K-256K (`BIB-033` method 1a).

Tier 1: lossless, largest expected gain.
1. `CAND-07` Rollback-free GDN verification (TreeWY / ReplaySSM ring buffer, `BIB-019`) together with adaptive verify length over the 4 graph slots (`BIB-025`). This targets the speculative path, the fork's largest t/s multiplier. The literature reports 1.3x end to end for hybrid GDN-MoE models (HybridSpec), and it is the prerequisite for trees.
2. `CAND-08` Draft-aware Belady eviction plus residual-corrected next-layer prefetch for `UD-IQ4_XS` (`BIB-027`). The paper reports that 96% of the oracle gain is reachable with a 16-token lookahead. The miss cost model is $T_{\text{miss}} = 320 (1 - h) \cdot 85$ us per token.
3. `CAND-09` Cache-only self-drafting for offloaded MoE (CCAMoE, `BIB-026`). It needs no draft weights in VRAM, which removes the `DEF-014` trade-off by construction.
4. `CAND-10` Suffix-automaton drafting over context plus the global history (`BIB-026`). It is host-side, needs no VRAM, and replaces the fixed 8-gram tail.

Tier 2: lossless, medium gain or higher effort.
1. `CAND-11` Regional persistent kernel for the Qwen4 MoE block (`BIB-029`). The small GEMVs there sit on the short-burst floor (`DEF-021`), and PDL does nothing on sm_89. Ada-class papers report +14-24% at batch 1. The effort is high, and `DEF-017` and `DEF-027` show which fusions lose.
2. `CAND-12` Fused in-kernel Stream-K fixup for the MMQ configs that still launch `mul_mat_q_stream_k_fixup` (`BIB-032`), mainly for prefill and verify widths.
3. `CAND-13` Top-k fused into the existing 4-head QSA indexer, plus seeded top-k made exact by certified block pruning (`BIB-016`, `BIB-033`). This only matters at depth.
4. `CAND-14` Fused Gumbel-max / deterministic top-p sampling in the LM-head epilogue (`BIB-024`). This only matters for `--temp > 0` workloads.
5. `CAND-15` Speculative conditional WHILE nodes and device-updatable kernel nodes to avoid re-capture (`BIB-029`, `DEF-009`). This conflicts with the `cudaGraphExecUpdate` path.

Tier 3: long context and multi-agent.
1. `CAND-16` Quest-style page selection for the 16 attention layers of Qwen3.8-27B at depth (`BIB-015`).
2. `CAND-17` GDN state checkpoints at chat-message boundaries with cost-aware eviction (`BIB-018`).
3. `CAND-18` Low-bit rotated KV (`TQ3`/`TQ4` on the existing FWHT, `BIB-017`). This lets the 12 GiB VRAM hold a longer context; it is near-lossless, not exact.

Tier 4: weight formats (requantization, quality checks with KLD).
1. `CAND-19` Hadamard-folded Qwen4 plus cheap-decode types on issue-bound tensors (`BIB-021`). First validate CUDA numerical equivalence of #34647.
2. `CAND-20` A learned 16-entry int8 table, or a GPTQ/LDLQ error-feedback pass in `llama-quantize` (`BIB-022`, `BIB-023`).

Tier 5: lossy, opt-in only.
1. `CAND-21` Static or dynamic expert count below 8 (`BIB-028`). The fast router kernel is specialized for `k = 8`.
2. `CAND-22` Cross-layer index reuse (IndexCache) and HISA coarse level (`BIB-016`).
3. `CAND-23` Judge or fuzzy acceptance in speculation (`BIB-025`).

Not worth it on this machine (evidence in the cited entries):
- L2 persistence windows and `evict_first` hints on weights (`DEF-025`).
- More bytes in flight via `LDG.128` / `cp.async` on short GEMVs (`DEF-021`).
- FP8 `mma` instead of INT8 for decode GEMV. The rates are equal (264 TOPS, `BIB-020`) and decode is memory-bound. FP8 is useful only for prefill attention (`BIB-020`).
- Green-context SM partitioning and nano-batching at batch <= 16 (`BIB-029`).
- Cluster, DSMEM, TMA and wgmma techniques (sm_90+ only).
- Trees at batch >= 8 (DominoTree, `BIB-025`).
