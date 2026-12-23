# Handoff: Qwen4-35B-A3B Native SYCL Optimization on Intel Arc Pro B70

Written on 2026-12-24 (00:02 CET / 2026-12-23 23:02Z). All previous agents, timers, builds, and GPU workloads are **100% stopped and paused** (`lsof /dev/dri/card0 /dev/dri/renderD129` is free; 0 `llama-*`, `ninja`, `icpx`, or `ocloc` processes running; `llama-server.service` is `inactive`). Previous handoff archived at `profiling/intel/HANDOFF-2026-12-22.md`.

Note on host load: an unrelated external user process was observed using ~175% CPU during the evening. Always run a quick exclusivity check (`lsof /dev/dri/card0 /dev/dri/renderD129`, `cat /sys/class/drm/card0/device/tile0/gt0/freq0/act_freq`, `uptime`) before timed runs.

---

## 0. FIRST MANDATORY ACTION (USER-AUTHORIZED BEFORE ANY NEW WORK)

The user explicitly instructed (`2026-12-24 00:04 CET`): **commit all current content, create a git tag on it, and push to the user's fork so nothing can be lost before making any further changes.**

- **Pre-authorized target remote:** push **ONLY** to remote **`fork`** (`https://github.com/JF3Env/llama.cpp.git`). **NEVER push to `origin` (`ggml-org/llama.cpp`).**
- **What to include in the recovery commit + tag:**
  1. All modified tracked code files in `/projects/llama.cpp` (`c008`) and all documentation files under `docs/` (`BIB-001..473`, `BIBLIOGRAPHY.md`, `RESEARCH_SUMMARY.md`).
  2. The 3 small handover files (1.8 MB total, currently git-ignored under `profiling/`): `profiling/intel/HANDOFF.md`, `profiling/intel/step_bench.py`, and `profiling/intel/w09_handover.patch` (either force-added onto a dedicated recovery branch/tag such as `recovery/checkpoint-handover-2026-12-24` + tag `checkpoint-handover-2026-12-24`, or additionally applying `w09_handover.patch` on a second recovery branch/tag `recovery/checkpoint-w09-2026-12-24` + tag `checkpoint-w09-2026-12-24` so both `c008` and `w09` are preserved in git history).
- **What NOT to commit:** do **NOT** commit the `8.0 GB` `profiling/` directory as a whole (models/logs/traces) and do **NOT** commit the `bench-models` symlink.
- **Pre-push checks (`AGENTS.md`):** confirm `0` occurrences of any personal home directory path in all staged files (already verified `0` across `docs/`, `HANDOFF.md`, `step_bench.py`, and `w09_handover.patch`), pure ASCII, and use `Assisted-by: <assistant name>` (never `Co-authored-by:`).
- Push the branch(es) and tag(s) to `fork`, verify via `git ls-remote fork`, and only then begin Step 1 below.

---

## 1. User Goal and Hard Constraints

- **Target:** `>= 400 tokens/s` on **Intel Arc Pro B70** (`BMG-G31`, Xe2, 32 GiB GDDR6, 31.89 GiB usable VRAM, 64 GiB DDR5 RAM, PCIe Gen4 x8, boost ceiling 2,800 MHz, board power limit 312 W) with **`-c 409600`** (409,600 context mandatory in final production service).
- **Backend:** **Native Intel SYCL only (NO Vulkan)**.
- **Non-Negotiable Quality Policy (R2):**
  - **NO more aggressive quantization** (`IQ1`/`IQ2`/`IQ3` banned; **do NOT downgrade dense `Q8_0` weights to `Q6_K` or `Q5_K`**).
  - **NO loose `PPL <= 3.85` gate** (it silently hides 2.2%+ quality regression). Validate strictly with **`llama-perplexity --kl-divergence`** against a fixed `FP32` `--save-all-logits` reference.
  - **INCREASE quality:** keep 30L Gated DeltaNet (`GDN`) state in **`FP32`**, KV cache in **`q8_0`** (`-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0`), `FP64` `RoPE` phase reduction for 400k, and promote **`UD-Q4_K_XL`** (`100%` dense `Q8_0`, `0%` `IQ4_XS`, proven to fit 100% in 31.89 GiB VRAM at `-c 409600 -ub 512`).
- **Engineering & Communication Discipline:**
  - **Measure one change at a time** with identical model, drafter, prompt, `-c`, and env vars.
  - **Only report integrated code + clean measured numbers on the B70** as progress (no theoretical projections presented as progress).
  - **Git & privacy (`AGENTS.md`):** ask user confirmation before `git commit` or `git push`; NEVER push to `origin` (`ggml-org/llama.cpp`) -- only push to `fork` (`JF3Env/llama.cpp`); pure ASCII; **NEVER write personal home directory paths into any file or commit**.
- **Production deployment targets:** `/projects/llama.cpp/build-sycl-bmg/bin/llama-server`, `/etc/systemd/system/llama-server.service` (`127.0.0.1:8081`, `--alias qwen4-35b-a3b`, `-c 409600`), `/etc/default/llama-server`, integrated into OpenCode (`qwen4-local/qwen4-35b-a3b`).

---

## 2. State of Repository, Patches, Models, and Docs

### Git & Patches (`/projects/llama.cpp`)
- Checked-out branch: `sycl/spills` at **`2fc906ce0715494fea1346dafe8343b7dc3b1355`** (`HEAD` and `.git/index` untouched).
- Working tree in `/projects/llama.cpp`: holds certified **`c008`** code (`71` modified code files, `136.7425 tok/s` clean-room `N=1` decode, `0` spills) plus sanitized `docs/` (`BIB-001..473`, `BIBLIOGRAPHY.md`, `RESEARCH_SUMMARY.md`).
- Clean sanitized recovery snapshots already pushed to `fork` (`JF3Env/llama.cpp`, 0 personal paths in history):
  - `recovery/checkpoint-stage4-c007` & tag `checkpoint-stage4-c007`: `0ec375ecce486db83d0850c74b6f991b40a42d4a`
  - `recovery/checkpoint-c008` & tag `checkpoint-c008`: `3cc91bd6891f28e91b895be2e0995c9cfe1e416b`
- **Latest worker `w09` patch (diff vs `2fc906ce0`, 1.8 MB, 103 files):**
  - `/projects/llama.cpp/profiling/intel/w09_handover.patch`
  - Contains: `w09_c001` (`F32` GDN default, `FP64` RoPE, quantize clamp, deterministic oneDNN/topk-radix/dmmv fences), Steps 3-4 (`2..8`-token ESIMD MoE dedup, `B=5..8` guard lifts, multi-token GDN SLM, `dsv4-hc.cpp` zero-spill), Step 5 (`fast_topk` + `LLAMA_DISABLE_FAST_TOPK=1` + `SYCL_TOP_K_SCAN_MERGE_MAX_K=4`), Step 6 (`PR #35371`), Step 7a (`decode_graph_slots`), and `fattn-dpas.cpp` updates.
  - **CRITICAL WARNING:** `w09_handover.patch` currently contains **TWO measured regressions** (Step 5 `fast_topk` = `-55.2 tok/s`, and Step 7a `decode_graph_slots` = `-53.7 tok/s`) that were just isolated right before handover. Revert/fix both immediately before building on top of it!

### Models on Disk (`/ai/models/llm/Qwen4-35B-A3B/`)
- **Target `UD-IQ4_XS`:** `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (+ shard 2)
- **Target `UD-Q4_K_XL` (higher quality, target for production):** `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (shard 2 symlinked to identical SHA-256 `UD-IQ4_XS` shard 2)
- **FIXED `DFlash-2` drafters WITH `dflash.target_feature_tap = attn_input`** (reconverted from `RadixArk/Qwen4-35B-A3B-Dflash2` via `convert_hf_to_gguf.py --target-model-dir` per `PR #33695` / commit `6d44fea7e`; lifted GSM8K acceptance from `1.65` to `5.28` tokens/round!):
  - `dflash-Qwen4-35B-A3B-BF16-attn.gguf` (765 MB)
  - `dflash-Qwen4-35B-A3B-Q8_0-attn.gguf` (412 MB)
  - `dflash-Qwen4-35B-A3B-Q4_K_M-attn.gguf` (230 MB)
- **DO NOT USE LEGACY DRAFTERS:** `dflash-Qwen4-35B-A3B-Q8_0.gguf` and `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (without `-attn`) are MISSING `dflash.target_feature_tap`, causing `common/speculative.cpp:1146` to feed `hc_stream_mean` instead of `attn_input`. `--override-kv` does NOT fix this because `llama_model_meta_val_str()` reads raw `model->gguf_kv` (`src/llama-model.cpp:1649,3862`).

### Tools & Documentation
- Benchmark harness: `/projects/llama.cpp/profiling/intel/step_bench.py` (updated to use `/ai/models/llm/Qwen4-35B-A3B/*-attn.gguf`, runs GSM8K `think=on` + C++20 LRU cache CODE `think=off` at `-c 409600 -ub 512`).
- Research index (reference only, do not treat unmeasured ideas as progress): `docs/RESEARCH_SUMMARY.md`, `docs/BIBLIOGRAPHY.md`, `docs/bibliography/BIB-001.md..BIB-473.md` (100% ASCII, 0 personal paths).
- Live service config (currently `inactive`, still pointing to old `UD-IQ4_XS -c 65536 draft-mtp`): `/etc/systemd/system/llama-server.service` and `/etc/default/llama-server`.

---

## 3. Clean Measured Scoreboard on B70 (Real Numbers Only)

### A. Clean-Room Certified `N=1` Pure Decode (`UD-IQ4_XS`)
- Baseline (`2fc906ce0`): `88.3334 tok/s` (~2,380 launches/tok)
- `combiner_w07_c008` (current `/projects/llama.cpp` working tree): **`136.7425 tok/s`** (`0` spills, 834 launches/tok, `Qwen4 PPL = 3.7868`)
- `w09_c001` (with `F32` GDN default): **`132.889 tok/s`** (`1931/1931` fusion, `6/6` ops, `174/174` archs, **`Qwen4 PPL = 3.7521`** -- strictly better PPL than both `3.7670` base and `3.7868` `c008`!)

### B. Speculative `-c 409600 -ub 512` Apples-to-Apples (`step_bench.py`, Clean `gpu_procs=0`, `act_freq=[0,0]`)
Common flags: `-c 409600 -ub 512 -b 512 -np 1 -t 10 -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-vocab 32768`, `GGML_SYCL_ENABLE_GRAPH=1`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`.

| Run | Target | Drafter | `p_min` | GSM8K (`mean_len`) | LRU CODE (`mean_len`) | Verdict |
|---|---|---|---|---|---|---|
| Step 4 Polish | `UD-IQ4_XS` | `Q8_0-attn` | `0.0` | `227.31` (`5.28`) | `169.18` (`4.31`) | Clean post-Step 4 baseline |
| **Step 5 OFF (`LLAMA_DISABLE_FAST_TOPK=1`)** | `UD-IQ4_XS` | `Q8_0-attn` | `0.0` | **`262.34` (`5.28`)** | **`192.97` (`4.31`)** | **Current clean peak on `step_bench.py`!** |
| Step 5 ON (`fast_topk`) | `UD-IQ4_XS` | `Q8_0-attn` | `0.0` | `207.16` (`5.28`) | `158.03` (`4.31`) | **REGRESSION #1 (`-55.2` / `-34.9 tok/s`)** |
| **Step 6 (`PR #35371`, `fast_topk` ON)** | `UD-IQ4_XS` | **`Q4_K_M-attn`** | `0.0` | **`231.92` (`5.28`)** | **`180.09` (`4.25`)** | **`+38.7 tok/s` real win over `Q8_0` (`193.22`), same `5.28` acc!** |
| Step 7a (`decode_graph_slots`, `fast_topk` ON) | `UD-IQ4_XS` | `Q4_K_M-attn` | `0.0` | `178.23` (`5.28`) | `148.20` (`4.25`) | **REGRESSION #2 (`-53.7` / `-31.9 tok/s`, identical flags!)** |
| Step 7a (`p_min` sweep) | `UD-Q4_K_XL` | `Q4_K_M-attn` | `0.0` / `0.45` / `0.55` | `151.91` / **`171.26` (`5.41`)** / `169.44` | `143.36` / `140.46` / **`173.45` (`4.29`)** | `UD-Q4_K_XL` fits 100% in VRAM at 400k, still carrying both regressions + missing `Q5_K`/`Q6_K` `BN=16` & `Q8_0` `dsv4_hc_pre` |

Additional clean unit/microbench facts:
- `TOP_K(k=40)` with `SYCL_TOP_K_SCAN_MERGE_MAX_K=4`: `1,587.29 us -> 25.23 us` (`62.9x` faster).
- `test-llama-archs` (`qwen4exp`): `OK` (`NMSE = 1.67e-08` vs CPU).

### C. Not Yet Measured Cleanly
- Step 6 (`PR #35371` + `Q4_K_M-attn`) **WITHOUT** Step 5 `fast_topk` and **WITHOUT** Step 7a regressions (both `UD-IQ4_XS` and `UD-Q4_K_XL`).
- Clean `-c 409600 -ub 512 -np 2..4 -kvu` on `UD-Q4_K_XL`.
- Prose head-to-head: `draft-mtp` (2-3 drafts + `FR-Spec`) vs fixed `attn_input` `DFlash-2`.
- Prompt-processing determinism isolation (`p10_fusion`: toggle `-fa on` with `q8_0` KV, and `GGML_SYCL_MMID_SCHED=1`, one at a time).
- Strict `--kl-divergence` (`llama-perplexity --chunks 4 -c 4096`) against fixed `FP32` `--save-all-logits` reference + 395k-400k NIAH retrieval.

---

## 4. Hard-Won B70 Hardware & Code Traps (Do Not Repeat)

1. **Wrong env var name:** Code reads **`GGML_SYCL_ENABLE_GRAPH`** (`ggml-sycl.cpp:455`, default `0`), NOT `GGML_SYCL_GRAPH`. Also always set `UR_LOADER_USE_LEVEL_ZERO_V2=0` and `SYCL_UR_USE_LEVEL_ZERO_V2=0`.
2. **Cache hints on Xe2 (`BMG-G31`):** **NEVER** use `L2::uncached` (`L1UC_L2UC`) on bulk weights -- it disables L2 MSHRs and drops GDDR6 bandwidth `~4x` (`130 -> 91.38 tok/s`). `cache_hint_L2<streaming>` is a compile-time `static_assert` error in oneAPI `2026.2`. Use `L1UC_L2C` / `L1S_L2C` only.
3. **Dynamic precision for `B > 8` (`-np 2..4`, 400k prefill):** Use `GGML_SYCL_DYNAMIC_PRECISION=BF16` (NOT `F16`, which overflows on SwiGLU outliers > 65,504; default `F32` forces 120 host `stream->wait()` syncs and disables SYCL Graphs at `B > 8`).
4. **Do NOT use `GGML_SYCL_MMID_ESIMD=2` (`KS=4`):** spills `2,112-4,736 B/thread` across all 96 MoE kernels. Keep `KS=1` (`0 B` spill) and specialize `BN=16` (`128-GRF`, `2.0x` occupancy).
5. **GDDR6 thermal ceiling:** monitor `vram_ch_0..15` (`vram_ch_4/14` run `+10-12 C` hotter); keep `max < 82 C` (`> 85 C` triggers silent EDC/CRC-8 degradation).
6. **`llama-perplexity` & `llama-passkey` OOM traps:** NEVER run `llama-perplexity -c 409600` (allocates 378.91 GiB host RAM -> OOM on 64 GiB host; use `-c 4096 --chunks 4` = 3.79 GiB `.kld` using `profiling/wikitext/wikitext-2-raw/wiki.test.raw`). NEVER run `examples/passkey/passkey.cpp` (line 85 ignores `-c` and allocates 1,048,576 context -> instant VRAM OOM).
7. **`-ot token_embd.weight=SYCL0`:** Keeps `token_embd.weight` (`272.81 MiB` `IQ4_NL` in `UD-Q4_K_XL`) resident on `SYCL0` so `DFlash-2` runs in 1 single GPU split with zero PCIe split bounces. NEVER change `ggml-sycl.cpp:9401` (`get_op_batch_size(GET_ROWS) = 0`), which would DMA 273-333 MiB per pass over PCIe.

---

## 5. Recommended Immediate Next Steps

0. **Backup first (user-authorized):** Commit all current code + `docs/` + the 3 small handover files (`HANDOFF.md`, `step_bench.py`, `w09_handover.patch`, excluding the `8.0 GB` `profiling/` blobs and `bench-models` symlink), tag the commit, and push **ONLY to `fork`** (`JF3Env/llama.cpp`) as specified in Section 0.
1. **Recover the lost ~109 tok/s first:** Apply/inspect `profiling/intel/w09_handover.patch` (in a clean branch/worktree), **revert or disable Step 5 (`fast_topk`) and Step 7a (`decode_graph_slots`)**, and run `step_bench.py` cleanly on **Step 6 (`PR #35371` + `dflash-Qwen4-35B-A3B-Q4_K_M-attn.gguf`, `LLAMA_DISABLE_FAST_TOPK=1`)** for both `UD-IQ4_XS` and `UD-Q4_K_XL` at `-c 409600`.
2. **Close the `UD-Q4_K_XL` 8-token verify gap (`~19 ms -> 11-13 ms`):**
   - Profile `-p 8 -n 0 -d 0 -r 50` AND `-d 4096` cleanly (`gpu_procs=0`).
   - Enable `Q8_0` in `dsv4_hc_pre_k256` (`dsv4-hc.cpp:1098`, `80/80` trunk matrices in `UD-Q4_K_XL` currently skip fusion -> `+240` extra launches).
   - Specialize `fused-gemm-esimd.cpp` `KS=1` to `BN=16` (`128-GRF`, `2x` occupancy for all 7 Qwen4 formats including `Q5_K`/`Q6_K`) and eliminate `esimd.hpp` `xmx_mul_mat` `NC=8` spills (`BIB-452`, `BIB-453`, `BIB-458`).
   - Fuse `GET_ROWS(pooled_Q8_0) + LIGHTNING_INDEXER` guarded by `q->ne[2] <= 32` (`-2.0..-4.9 ms` at 400k, `BIB-417/426/464`), bump `kpool_pad` to `1024` (`src/llama-memory-hybrid-idx.cpp:378`), `MAX_SYCL_GRAPHS = 64`, `FA_DPAS_MAX_Q = 32` (`fattn-dpas.cpp:19`).
3. **Hit `>= 400 tok/s @ -c 409600` losslessly:** Wire 400k `FlatSam` (`ngram-suffix`) ahead of `DFlash-2` (fixing `common/common.h:454` `need_n_rs_seq()`), measure `-np 1` and `-np 2..4 -kvu` on `UD-Q4_K_XL`, and run the prose head-to-head (`draft-mtp` 2-3 drafts vs `DFlash-2 attn_input`).
4. **Certify quality & determinism:** Isolate `p10_fusion` prompt-processing determinism (`-fa on` with `q8_0` KV, `GGML_SYCL_MMID_SCHED=1`), run strict `--kl-divergence` (`--chunks 4 -c 4096`) against fixed `FP32` reference, run 395k-400k multi-needle NIAH via `llama-server`, and verify `spills.py` + `validate.sh`.
5. **Deploy R3 production service:** Rebuild `/projects/llama.cpp/build-sycl-bmg/bin/llama-server`, update `/etc/systemd/system/llama-server.service` (`UD-Q4_K_XL`, `-c 409600 -ub 512`, `LimitMEMLOCK=infinity`, `OOMScoreAdjust=-500`) and `/etc/default/llama-server`, start service, and verify live HTTP + OpenCode.
