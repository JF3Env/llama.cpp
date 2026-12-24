# Status of ideas and claims: SYCL backend on the Arc Pro B70

This file says what was tried on the B70, with which result, and what is still open. It is the only place that keeps the state of an idea. The index and the entries say what an idea is, not whether it works. Results of the CUDA work on the RTX 4070 are in [DEFECTS.md](../DEFECTS.md). How to measure is in [PLAYBOOK.md](../PLAYBOOK.md).

Last update: 2026-12-24.

## How to read it

States:
- `in use`: part of the current code. The effect of this single change was not measured.
- `helps`, `slower`, `no effect`: measured alone, in sessions that alternate between both variants.
- `refuted`: a measurement, a count or the source contradicts the claim.
- `not established`: stated in this repository, but the evidence does not carry it.
- `open`: not tried yet.

Rules:
- A state changes only with a named result: date, build, and result file or command.
- Rows are not deleted. A newer result goes into the same row, with its date.
- Times are milliseconds per speculative round unless a row says otherwise. Lower is better.
- File names are results of `profiling/intel/spec_bench.py`. They begin with date and time, and they stay on the measuring machine in `profiling/intel/results/spec/`, because they hold model answers.

Setup of all rows dated 2026-12-24, unless a row says otherwise: Arc Pro B70, oneAPI 2026.2, recorded graph on, `-c 409600`, KV cache in Q8_0, DFlash-2 drafter in Q8_0, 7 draft tokens, draft vocabulary 32768 unless the row says otherwise, one request at a time, temperature 0. The rest changed during the day:

| Files by time | Code | Level Zero adapter | Drafter | Embedding table |
|---|---|---|---|---|
| up to `20261224-025146` | `w09` (commit `3703f5830`) or the build in the row | V1, unless the row says V2 | RadixArk | mapped file, later also host memory of SYCL |
| `20261224-033659` to `20261224-053734` | the build in the row | V2, the default | RadixArk | host memory of SYCL |
| from `20261224-060406` on | the build in the row | V2 | RadixArk, from `20261224-075704` on Prexon v9 | rows gathered on the CPU |

About 1.5 CPU cores were busy with a [driver loop](#a-driver-loop-keeps-the-host-busy) in all runs.

## Reference speed

Best result so far with UD-Q4_K_XL: **235.0 tok/s** as the mean of prose, code and math, with the dense kernel in FP32 and a drafter that scores all tokens (`--spec-draft-vocab 0`). The code is not committed. All rows are from `20261224-090808-dense-vocab`, 2 blocks, 8 prompts per category, each with and without thinking, 512 tokens:

| Build, draft vocabulary | Tokens per round | ms per round | Prose | Code | Math | Mean tok/s |
|---|---|---|---|---|---|---|
| `22b6a92ac`, 32768 | 3.13 | 17.316 | 131.2 | 229.9 | 288.5 | 216.6 |
| with the dense kernel in FP32, 32768 | 3.17 | 17.477 | 129.3 | 237.9 | 283.0 | 216.7 |
| same, 65536 | 3.33 | 17.632 | 132.9 | 247.9 | 317.5 | 232.8 |
| same, all 248320 | 3.52 | 18.784 | 129.1 | 252.5 | 323.3 | 235.0 |

- Tokens per round are all tokens divided by all rounds here. The mean of the three texts is larger (3.84, 4.17 and 4.51 for the three sizes of the vocabulary), because prose needs more rounds.
- The first build gave 231.7 tok/s at 17.40 ms and 186 W in the run before, with 4 prompts per category (`20261224-080653-moe-tiles`). The time per round is the same, but the prompts differ. So compare speeds only inside one file.
- The gain from 65536 to all tokens, 0.9%, is too small to be certain after two blocks.

Older runs:

| Target, code | Prompts | Tokens per round | Accepted | ms per round | tok/s | File |
|---|---|---|---|---|---|---|
| UD-Q4_K_XL, `22b6a92ac` | prose | 2.30 | 18.7% | 17.2 | 132.6 | `20261224-080653-moe-tiles` |
| UD-Q4_K_XL, `22b6a92ac` | code | 4.58 | 51.4% | 17.7 | 257.5 | same |
| UD-Q4_K_XL, `22b6a92ac` | math | 5.40 | 62.6% | 17.7 | 305.1 | same |
| UD-IQ4_XS, `w09` | prose | 2.12 | 16.1% | 20.5 | 103.6 | `20261224-004537-base-UD-IQ4_XS` |
| UD-IQ4_XS, `w09` | code | 4.47 | 49.6% | 21.8 | 205.4 | same |
| UD-Q4_K_XL, `w09` | prose | 2.15 | 16.5% | 22.6 | 95.3 | `20261224-011906-lazy-xl`, sessions with a warm table |
| UD-Q4_K_XL, `w09` | code | 5.07 | 58.4% | 23.8 | 213.5 | same |
| UD-Q4_K_XL, `w09` | math | 4.99 | 57.4% | 23.5 | 213.6 | same |
| UD-Q4_K_XL, `w09`, cold table | prose | 2.25 | 17.9% | 29.9 | 75.2 | `20261224-004807-base-UD-Q4_K_XL` |
| UD-Q4_K_XL, `w09`, cold table | code | 4.38 | 48.4% | 29.0 | 150.8 | same |
| UD-IQ4_XS, `w09` | synthetic | 5.06 | - | 20.4 | - | `20261224-005840-ablation-iq4` |
| UD-Q4_K_XL, `w09` | synthetic | 5.06 | - | 22.6 | - | `20261224-010800-ablation-xl` |

- The tokens per round depend on the prompts: the `lazy-xl` run used 2 prompts per category and 384 tokens, the others 4 prompts and 512 tokens. Compare lengths only inside one file, and best request by request.
- "Cold table" means that a part of the model was read from the disk during decode, see [below](#the-per-layer-embedding-table-left-the-memory). The page cache was not watched during the `base` run, so for these two rows it is a conclusion from the speed and from the CPU time of the server.
- Distance to the limit (`DERIVED`): a round reads about 5.0 GB for the target and 0.34 GB for the drafter with 32768 tokens. In 17.4 ms the target alone is 47% of the nominal bandwidth of the card (608 GB/s), and both are 51%. It was 36% for the target with `w09`. SGLang on an RTX PRO 6000 Blackwell Server (1597 GB/s) needs about 11.4 ms for each further round ([research notes](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/docs/research-notes.md)), which is 37 to 38% with the tensor sizes of its checkpoint and our count of experts. basalt on an RTX 5090 reaches 37 to 42% for the target.
- With the texts and drafts of the best run, 400 tok/s need rounds of 11.0 ms. Its round of 18.8 ms reads 5.9 GB, which alone takes 9.9 ms at 595 GB/s. With output heads in two stages it would be 5.3 GB and 8.9 ms, so the kernels would have to use 81% of the read bandwidth. The best published engines reach 61 to 66%. See [PLAYBOOK.md](../PLAYBOOK.md#the-floor).
- Synthetic runs accept a fixed number of tokens. Their text turns into a loop (2 to 6% distinct groups of three words, against 92 to 100% with real prompts), so they show the time of the kernels and not the speed that a user sees.

Prompt speed with `llama-bench`, UD-Q4_K_XL, before and after the expert tiles (commit `28e44a5e0`):

| Tokens in the prompt | 32 | 128 | 512 | 2048 |
|---|---|---|---|---|
| before, tok/s | 489 | 1545 | 2826 | 2726 |
| after, tok/s | 758 | 2243 | 3285 | 3094 |

One batch of 512 tokens before this change, 177.5 ms of busy time:

| Part | ms |
|---|---|
| expert GEMMs with their helpers | about 73 |
| gated delta net | 31.4 |
| oneDNN GEMM | 23.5 |
| Q8_0 weights dequantized | 10.6 |
| hyper-connections, before and after the blocks | 6.6 + 5.3 |
| norm with multiplication | 4.7 |
| conversion to FP16 | 4.6 |
| weighted sum of the experts | 3.6 |
| attention | 3.4 |

### Where the time of a round goes

One round of UD-Q4_K_XL with 8 tokens and the drafter, from two timelines of 2026-12-24 with the V2 adapter. The first is from 04:00, before the expert tiles, with 32768 draft tokens (mean of 337 equal rounds). The second is from 14:25, with the tiles, the dense kernel in FP32 and 65536 draft tokens (mean of 329 equal rounds). The bytes are divided by 595 GB/s (`DERIVED`).

| Part | 04:00 | 14:25 | Launches, 14:25 | Bytes alone | Above the bytes, 14:25 |
|---|---|---|---|---|---|
| experts, with their helpers | 7.93 ms | 5.54 ms | 120 | 4.38 ms | 1.16 ms |
| dense products, target and drafter | 5.23 ms | 5.79 ms | 347 | 3.30 ms | 2.49 ms |
| output heads: target 1.36 ms, drafter 0.27 ms | 1.49 ms | 1.63 ms | 2 | 0.89 ms | 0.74 ms |
| hyper-connections before and after the blocks | 1.14 ms | 1.12 ms | 161 | 0.31 ms | 0.81 ms |
| sparse attention with its selection and cache writes | 1.09 ms | 1.13 ms | 220 | 0.05 ms | 1.08 ms |
| gated delta net with convolution and copies | 0.94 ms | 0.90 ms | 127 | 0.21 ms | 0.69 ms |
| quantization of activations | 0.46 ms | 0.10 ms | 48 | 0 | 0.10 ms |
| router, choice and sum of the experts | 0.43 ms | 0.40 ms | 80 | 0.14 ms | 0.26 ms |
| kernels of the drafter only | 0.39 ms | 0.09 ms | 28 | 0 | 0.09 ms |
| all other small kernels | 0.48 ms | 0.38 ms | 237 | 0 | 0.38 ms |
| sum | 19.6 ms, 1719 launches | 17.1 ms | 1370 | 9.3 ms | 7.8 ms |

The same round of 14:25 in the order of its parts:

| Section | Launches | Busy | Bytes alone |
|---|---|---|---|
| 40 layers of the target with the embeddings: 26 launches for a layer with a delta net, 37 with attention | 1191 | 14.12 ms | 7.97 ms |
| output head of the target | 2 | 1.36 ms | 0.70 ms |
| best token, states for the drafter, copy to the host | 8 | 0.03 ms | 0 |
| drafter: update of its context | 25 | 0.13 ms | 0.05 ms |
| drafter: five layers | 104 | 1.06 ms | 0.44 ms |
| drafter: output head with 65536 tokens | 2 | 0.27 ms | 0.19 ms |
| drafter: 16 best tokens, path, copy to the host | 38 | 0.09 ms | 0 |

What the comparison shows:
- The dense kernel in FP32 did not make the dense products shorter. In the target the products and their quantization became 0.16 ms shorter, in the drafter 0.20 ms longer. Matrices that get about 512 threads are too slow ([BIB-478](BIB-478.md)).
- The new kernels are 16 to 29% slower in the model than alone in a chain, and an expert block takes 139 instead of 124 us. This is about 1.2 ms per round, and the reason is not known.
- One round changes 626 times between 128 and 256 registers per thread. A change costs 0.75 us in a chain ([BIB-476](BIB-476.md)).

## Measured comparisons

### UD-Q4_K_XL with real prompts, since 03:00

Milliseconds per round, unless the row says otherwise. Each row compares two builds or settings in alternating sessions.

| Change | Commit | State | Before | After | File |
|---|---|---|---|---|---|
| V2 adapter instead of V1 | setting | helps | 21.22 | 20.75, 2.2% less, first block left out | `20261224-033659-series2-UD-Q4_K_XL` |
| fusions check that their inputs are still in memory | `7f07e4d7e` | no effect, it repairs wrong results | 20.75 | 20.78 | `20261224-052714-overlap`, one of two sessions had a stall |
| rows of the embedding table gathered on the CPU | `ec52573b2` | helps | 20.75 | 20.21, same text | `20261224-060406-gather` |
| the same while another process takes memory | `ec52573b2` | helps | 38.8 | 21.0 | commit message |
| Prexon v9 instead of the RadixArk drafter | file | helps | 184.3 tok/s | 187.6 tok/s, tokens per round +2.44% (+0.89 to +4.02), same 20.18 ms | `20261224-062828-drafter-v9`, 16 prompts per category |
| expert weights in tiles, 16-bit activations | `28e44a5e0` | helps | 20.231 (195.4 tok/s, 215 W) | 17.401, 14.0% less (231.7 tok/s, 186 W) | `20261224-080653-moe-tiles`, repeated in `20261224-075704-moe-tiles` |
| dense kernel in FP32 for up to 8 tokens | not committed | no effect on the time. The error is a third lower, see [below](#numerical-error) | 17.316 (216.6 tok/s) | 17.477 (216.7 tok/s) | `20261224-090808-dense-vocab`, [BIB-478](BIB-478.md) |
| draft vocabulary of 65536 instead of 32768 tokens | setting | helps | 216.7 tok/s, 17.477 | 232.8 tok/s, 17.632, tokens per round +5% | same |
| draft vocabulary of all tokens instead of 32768 | setting | helps | 216.7 tok/s, 17.477 | 235.0 tok/s, 18.784, tokens per round +11% | same |

- The gain of the drafter is below the bar of +3% that was set before the test. It was adopted anyway, because it costs nothing. The contest had promised +15.9%.
- The tiles made the time 14.0% shorter, which is 16.3% more speed. The speed rose by 18.6%. The rest comes from other texts with slightly longer drafts, so it is noise.
- UD-IQ4_XS with one math prompt and the old `step_bench.py`: the old build gives 258.8, 263.5 and 262.5 tok/s after a first cold run with 184.5, the present code 267.8, 267.6, 272.3 and 273.7. With V2 and the v9 drafter it gives 251 to 280. The gain is only about 4%, because the tiles do not support IQ4_XS.
- The same old benchmark with UD-Q4_K_XL, single prompts from GSM8K and for code: the old build with its best settings 203.6 to 216.5 and 176.2 to 184.7 tok/s, the present code with these settings 262.6 to 263.7 and 233.2 to 237.0, with today's settings 279.9 to 288.2 and 236.4 to 253.0. So the final target gained about 35% since the handoff.

### First series, `w09` and older code

The change is given twice: for the medians of all sessions, and as the paired mean without the first block with its 95% interval. The first session of a run was often much slower than the others (23.3 instead of 20.4 ms, 32.9 instead of 25.2 ms). Leaving it out was decided after looking at the data, so a small effect needs one more run.

| Change | Target | State | Medians | Paired, first block left out | File |
|---|---|---|---|---|---|
| none, the same build twice | UD-IQ4_XS | noise level | +0.7% | +0.7% (-0.3 to +1.7) | `20261224-003721-aa-pcores-c008-iq4` |
| `c008` code to `w09` code | UD-IQ4_XS | helps | -17% | -17% (-19 to -15) | same |
| server threads only on the performance cores | UD-IQ4_XS | no effect | +1.1% | +0.8% (-1.9 to +3.6) | same |
| recorded graph off (`GGML_SYCL_ENABLE_GRAPH=0`) | UD-IQ4_XS | helped with V1, not measured with V2 | -3.9% | -3.8% (-6.1 to -1.4) | `20261224-005840-ablation-iq4` |
| Level Zero V2 adapter (`SYCL_UR_USE_LEVEL_ZERO_V2=1`) | UD-IQ4_XS | helps, confirmed on UD-Q4_K_XL above | -6.1% | -6.0% (-7.3 to -4.7) | same |
| graph slots of the decoder off | UD-IQ4_XS | no effect | +0.9% | +1.1% (-0.4 to +2.6) | same |
| fast top-k off (`LLAMA_DISABLE_FAST_TOPK=1`) | UD-IQ4_XS | no effect | -0.5% | -0.4% (-2.1 to +1.3) | same |
| expert down projection without the grouped GEMM (`GGML_SYCL_MMID_SCHED=0`) | UD-Q4_K_XL | slower | +3.6% | not usable, two sessions were disturbed by page faults | `20261224-010800-ablation-xl` |

- The rows for the graph and the adapter contradict the older advice "graph on, V2 adapter off". For the adapter, that advice came from the UHD 770, where a submission through V2 cost about 5 us instead of 1.4 us. On Battlemage the SYCL runtime picks V2 by itself ([intel/llvm, `EnvironmentVariables.md`](https://github.com/intel/llvm/blob/sycl/sycl/doc/EnvironmentVariables.md)), so `SYCL_UR_USE_LEVEL_ZERO_V2=0` had turned the default off. V2 is now in use. A launch in a chain costs 0.59 us in a recorded graph and 1.5 to 1.8 us without one ([BIB-476](BIB-476.md)), so with V2 the graph should win. This is not measured in the model.
- `GGML_SYCL_MMID_SCHED=0` also gave another text in 12 of 12 requests, so the two expert paths do not compute identical logits. Both are replaced by the tiles for Q4_K, Q5_K and Q6_K.

## The per-layer embedding table left the memory

State: repaired on 2026-12-24 (commit `ec52573b2`). It affected both targets, because they share the same table file. The mechanism is in [BIB-479](BIB-479.md).

- The table `per_layer_token_embd.weight` (IQ4_NL, 10,986 MiB) does not fit on the card. Each token reads 16 rows of 72 bytes at random places, so a round of 8 tokens touches up to 128 different pages.
- Now the CPU copies these rows into an input tensor, and `-lzm off` keeps the table in the memory of the process. A round takes 20.2 ms with 0.00 major page faults, and 21.0 ms while another process takes memory.

It failed in two other ways before.

**As a mapped file (`w09`).** `llama_model` loaded the table into the page cache before it created the device buffers. During the load the kernel often dropped it again, although 12 to 17 GiB of memory were free. Seen in one session: 100% cached, 58% six seconds later, 44% after 19 seconds. While this preload was on, the batched prefetch of the rows was off, so each missing page was a separate read of 4 KiB. UD-Q4_K_XL with real prompts, `20261224-011906-lazy-xl`:

| Loading mode | Table during decode | Major faults per round | ms per round | tok/s, mean of prose, code and math |
|---|---|---|---|---|
| preload (default of `w09`) | 1 to 3% cached | 77 | 28.65 | 144.1 |
| batched prefetch (`LLAMA_LAZY_PRELOAD=0`) | 1 to 3% cached | 0.8 | 23.90 | 168.7 |
| `-lzm off` | cached, but the process itself was partly swapped out | 24 | 25.56 | 168.6 |
| `-lzm off` | 100% cached | 0.1 | 23.01 | 174.1 |
| batched prefetch | 100% cached | 1.6 | 23.15 | 173.2 |
| preload | 100% cached | 0 | 23.01 | 174.1 |

So the state of the page cache decided, not the mode. The cached share and the swap come from a sampler on the host next to the benchmark, the fault counts from the benchmark.

**In host memory of SYCL, read by the GPU.** This memory is not pinned on the xe driver. The kernel moved the whole table to the swap space, and the GPU waited up to 20 s for its return. Sessions changed between 20.8 and 41.7 ms per round (`20261224-021820-series1-UD-Q4_K_XL`).

The problem was found before: [BIB-350](BIB-350.md) measured 179 us per token for a cold table and 3 us for a warm one. The preload was the first repair (`CAND-670`, [BIB-352](BIB-352.md)), and [BIB-365](BIB-365.md) then assumed that the pages stay.

Consequence for older numbers: a result without a fault count can be 5 to 7 ms per round too slow. With a warm table the difference between the two targets was about 2.2 ms per round (synthetic mode), not 7 to 9 ms.

## A driver loop keeps the host busy

State: found 2026-12-24, not repaired (it was still running at 09:15), its effect on the results is not known.

- A GeForce GTX 970 is still in the machine. The installed driver (`nvidia-driver-620-open`) does not support it. The kernel module loads, fails and is dropped about three times per second, and the udev rule `71-nvidia.rules` loads it again each time. The kernel log shows this since the start of the machine on 2026-12-22.
- `systemd-udevd` and `modprobe` need about 1.5 cores for it. The benchmark files show the same: the median of `other_cores` is 1.5 to 1.7 in all runs of the day with more than two requests.
- Comparisons between variants stay valid, because both sides had this load. Absolute times may improve without it.
- It did not evict the page cache while the machine was idle: the counters of `kswapd` did not move in ten seconds.
- `/etc/modprobe.d/zz-no-nvidia.conf` contains `install nvidia /bin/false`, but kmod ignores this line, because the module has a `softdep`. A change that should work, not tested: disable the udev rule (a link from `/etc/udev/rules.d/71-nvidia.rules` to `/dev/null`) and add `blacklist nvidia`.

## Numerical error

Mean divergence of UD-Q4_K_XL from the same weights in FP32 on the CPU, context 512, 16 chunks, measured 2026-12-24. Smaller is better, and the error of the mean is 0.0004 to 0.0006. The method and more variants are in [BIB-480](BIB-480.md).

| Build | Batch of 8 | Batch of 512 | Same best token, batch of 8 |
|---|---|---|---|
| before the tiles (`table-gather`) | 0.0160 | 0.0102 | 95.6% |
| expert tiles, commit `22b6a92ac` | 0.0164 | 0.0104 | 95.4% |
| with the dense kernel in FP32, not committed | 0.0105 | 0.0094 | 96.7% |
| CPU backend with the quantized file | 0.0261, batch not noted | | 94.0% |

- The tiles did not change the error. The dense kernel lowers it most for batches of 8, the batches of speculative decoding.
- About 0.009 remains in every variant, and its source is not known.

## In the code, measured only together

These changes separate `c008` from `w09`. Only their sum was measured (row `c008` to `w09` above). The graph slots of the decoder and the fast top-k belong to the same step, and they were also measured alone.

| Change | Entries |
|---|---|
| expert gate and up kernel that decodes each distinct expert once; replaced by the tiles for Q4_K, Q5_K and Q6_K | [BIB-040](BIB-040.md), [BIB-266](BIB-266.md) |
| fused hyper-connection kernel for Q8_0 weights and up to 16 columns | [BIB-050](BIB-050.md) |
| fused output step of the gated delta net for several tokens, with replay of the state | [BIB-147](BIB-147.md), [BIB-266](BIB-266.md) |
| fused row gather and scoring of the sparse attention index | [BIB-415](BIB-415.md), [BIB-417](BIB-417.md) |
| room for 64 recorded graphs instead of 16 | [BIB-043](BIB-043.md) |
| draft vocabulary of 32768 tokens for DFlash-2 | [BIB-392](BIB-392.md), [BIB-430](BIB-430.md) |
| IQ4 decoding with bit logic instead of table lookups | [BIB-036](BIB-036.md) |

## Claims that were checked

| Claim | Where | State | Evidence |
|---|---|---|---|
| Speculative decoding or a kernel change has "KL = 0.000000" | 64 entries, each with a note | refuted | Against the same weights in FP32 every GPU build has a mean divergence of 0.009 to 0.016, and it depends on the batch size ([BIB-480](BIB-480.md)). The rule of speculative decoding is lossless only if a token gets the same logits in every batch size. Here the output length at temperature 0 changes with `--spec-draft-p-min` on the same build. Upstream issues [#33941](https://github.com/ggml-org/llama.cpp/issues/33941) and [#33751](https://github.com/ggml-org/llama.cpp/issues/33751) report the same kind of difference. |
| Fast top-k and graph slots cost 35 to 55 tok/s | [BIB-466](BIB-466.md), handoff | refuted | No effect in alternating sessions, see above. The old numbers were single runs of 0.6 to 1.8 s on a busy host. |
| 262 tok/s is the clean peak (UD-IQ4_XS, one math prompt) | handoff | holds | It repeats: 258.8, 263.5 and 262.5 tok/s with the same old build. The 187.9 tok/s that spoke against it were a first, cold run, and a new first run gave 184.5. This file called the number not established until 2026-12-24, which was wrong. It is one math prompt, not the mean over prose, code and math. |
| UD-Q4_K_XL is 7 to 9 ms per round slower because of its Q5_K and Q6_K kernels | older plans | refuted | 2.2 ms with a warm table. The kernels are busy for 20.0 ms against 17.5 ms per round. |
| DFlash-2 beats MTP on prose by 15% | [BIB-447](BIB-447.md) | not established | Calculated with 3.28 to 3.92 tokens per round. Measured: 2.12 to 2.25. MTP was not measured in the same run. |
| A draft vocabulary of 32768 covers 96 to 98% of the tokens | [BIB-056](BIB-056.md), [BIB-063](BIB-063.md), [BIB-382](BIB-382.md) | refuted | The list is a range of token ids, not a ranking by frequency. Counted on five kinds of text: 83 to 95%. Counted on 212 answers of the target: 91.6% as the mean of prose, code and math ([BIB-482](BIB-482.md)). |
| 8 tokens use about 43.6 distinct experts per layer | [BIB-446](BIB-446.md) | refuted | Counted on model answers: 29.9 for prose and 32.5 for code. |
| Greedy sampling copies all logits (7.95 MB) in each round | [BIB-466](BIB-466.md) | refuted | `build_sampling()` in `src/llama-graph.cpp` returns only the best tokens. The full copy comes back with a grammar, a request for probabilities or a logit bias, which includes `ignore_eos`. |
| The V2 adapter must be off (`SYCL_UR_USE_LEVEL_ZERO_V2=0`) | [BIB-039](BIB-039.md), [BIB-098](BIB-098.md), [BIB-286](BIB-286.md), [BIB-428](BIB-428.md), [BIB-433](BIB-433.md), [BIB-437](BIB-437.md), [BIB-446](BIB-446.md), [BIB-467](BIB-467.md) | refuted | V2 is 2 to 6% faster in alternating sessions with both targets. |
| The dense kernel in FP32 saves 0.6 to 0.9 ms per round | [BIB-478](BIB-478.md) until 2026-12-24 | refuted | No change in alternating sessions, see above. The estimate compared old kernels in the model with new ones in a chain. |
| One persistent kernel is cheaper than many launches | [BIB-055](BIB-055.md) | refuted on this card | A barrier over all work-groups costs 2.5 to 5 us, a launch in a recorded graph 1.0 to 1.3 us with its work ([BIB-476](BIB-476.md)). |
| A launch in a recorded graph costs 0.205 us | [BIB-375](BIB-375.md), [BIB-405](BIB-405.md), [BIB-411](BIB-411.md) | refuted | 0.59 us (V2) or 0.95 us (V1) between dependent kernels, 1.1 to 1.3 us for the fixed cost of a launch that reads memory ([BIB-476](BIB-476.md)). |
| Kernels read at 616 to 897 GB/s | [BIB-111](BIB-111.md), [BIB-257](BIB-257.md), [BIB-334](BIB-334.md) | refuted | The card reads 595 to 601 GB/s. The launch cost was subtracted from times that do not contain it. |
| Memory from `sycl::malloc_host` is pinned | many entries, for example [BIB-045](BIB-045.md), [BIB-187](BIB-187.md), [BIB-428](BIB-428.md) | refuted | The kernel can swap it out ([BIB-479](BIB-479.md)). |
| The CPU backend, or the GPU with `GGML_SYCL_DYNAMIC_PRECISION=F32`, is an exact reference | [BIB-457](BIB-457.md), [BIB-467](BIB-467.md) | refuted | Both have a larger error than the normal GPU build: 0.026 and 0.015 against 0.010 ([BIB-480](BIB-480.md)). |
| Fewer registers or spills make a kernel faster | [BIB-445](BIB-445.md), [BIB-449](BIB-449.md), [BIB-452](BIB-452.md), [BIB-453](BIB-453.md), [BIB-458](BIB-458.md), [BIB-464](BIB-464.md), [BIB-469](BIB-469.md), [BIB-470](BIB-470.md) | not established | Compiler output only. In the vector attention kernel, variants with more spills were faster. |

## Older results on this card

These come from single runs or single traces of the earlier effort. Use them as hints and repeat them before you build on them.

| Change | Result | Entry |
|---|---|---|
| Uncached L2 hint (`L1UC_L2UC`) on weight loads | much slower: 130.0 to 91.4 tok/s, expert kernel 26.5 to 63.7 us | [BIB-348](BIB-348.md) |
| Attention kernel with one staging step (`ST = 1`) | slower: 18.5 to 23.6 us for each call | [BIB-340](BIB-340.md) |
| A candidate that was faster on a slice of 4 layers | 7.9% slower on all 40 layers | [BIB-058](BIB-058.md) |
| 128 registers forced on the expert kernels of IQ4_XS and Q4_K | spills, slower | [BIB-358](BIB-358.md) |
| Tracing with the Intel PTI library | adds about 9.7 us to each launch, so idle time in a trace is too long | [BIB-363](BIB-363.md) |

## Measured by others on this model

Other engines, other cards and other quantizations, so only the comparison inside each row counts. Sources and details are in [BIB-475](BIB-475.md), [BIB-485](BIB-485.md) and [BIB-487](BIB-487.md).

The best comparison is Arcane, a SYCL engine that publishes rounds and rows for the same target file on one Arc Pro B70 ([BIB-487](BIB-487.md)). Its kernels have the same precision as ours in the mode Balanced. The prompts are three short ones, for code, math and prose:

| Mode with UD-Q4_K_XL | Mean tok/s | ms per round, verified rows | Remark |
|---|---|---|---|
| Lossless | 250.7 | 18.5 ms, 7.3 rows (math) | KV cache in F16, the same text with and without the drafter |
| Balanced | 277.9 | 15.0 ms, 7.1 rows (math); 12.3 ms, 4.1 rows (prose) | - |
| Speed | 301.7 | - | also accepts drafts that are not the best token, so the answers change |

The highest speed for this card comes from Strata. It reports 299.9 tok/s with UD-IQ4_XS, DFlash-2 and all its options on an Arc Pro B70, and 177 to 196 tok/s with UD-Q4_K_XL and its normal settings ([BIB-485](BIB-485.md)). Its prompts ask for the explanation of a long synthetic program, so the speeds cannot be compared with ours. Its rounds take 10.45 ms with 5 verified tokens on average. The notes of its release 0.2.37 also state a peak of 324.3 tok/s for UD-Q4_K_XL on a B70 with Windows, but not for which text, so this number is not used here.

On a card of the same class, Radiance reaches 272 tok/s on one Radeon AI PRO R9700 (32 GB, 640 GB/s) with its own 4-bit format and the RadixArk drafter ([model card](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2)). Mean over its own prompts, one request at a time:

| Drafter | none | MTP, 2 tokens | DFlash-2, 3 tokens | DFlash-2, 7 tokens | DFlash-2, adaptive |
|---|---|---|---|---|---|
| tok/s | 138 | 215 | 248 | 255 to 260 | 272 |

In one adaptive run prose reached 191, code 302 and math 341 tok/s. A build with 3.2 bits per expert weight reached 280 tok/s. No result of 400 tok/s for one request on one card of this class was found. Such speeds are published for two R9700 cards (441 tok/s) and for the RTX 5090 with three times the bandwidth (prose 409, code 638, math 757 tok/s, basalt).

| Question | Result |
|---|---|
| Do other DFlash-2 files for this target accept more tokens? | the winners of the Prexon contest do: 3.67 instead of 3.19 tokens per round on 2000 mixed prompts, +13 to 15% on chats and code requests, +7% on math questions. They were trained on the same kind of prompts. Measured here with 16 prompts per category the gain is only +2.44% (+0.89 to +4.02). Five other files are within -1.2 to +1.9% on English and code |
| Does the MTP head as first token of the block help (DMTP)? | no: 2 to 7% fewer tokens per round on English and code, 4.5 to 6.1% slower over all prompts |
| Does a drafter help on open-ended English prose? | hardly: 141 tok/s with RadixArk, 138 without a drafter, 1.90 tokens per round |
| Verify fewer tokens when the drafter is not sure? | SGLang on an RTX PRO 6000: +3.8% speed at first, no gain after the kernels for 8 tokens were tuned. Radiance on an R9700: about +5 to 7%. Arcane verifies 4.1 rows on prose and 7.1 on math; its gain alone is not stated |
| Draft tree with a recurrent state for each node? | CJK report: 2.82 to 3.03 tokens per round, but only +1.7% speed (-1.1 to +4.4); a tuned chain stayed faster. Arcane on a B70: about +4% speed with a tree that needs no more rows than the chain |
| Draft vocabulary of 65536 tokens, chosen from model answers, against the full head? | +2.5% speed (+0.7 to +4.4), 2.98 to 2.95 tokens per round |

## Open ideas, in order

The expected effects are estimates (`DERIVED` or `ASSUMED`) for the best run above: rounds of 18.8 ms, all draft tokens, 235 tok/s. 1 ms less is 5.6% more speed. The order follows the goal: more than 400 tok/s for UD-Q4_K_XL as the mean over prose, code and math.

| # | Idea | Expected | Why | Test that decides | Links |
|---|---|---|---|---|---|
| 1 | Output heads in two stages, for the target (`CAND-927`) and the drafter (`CAND-928`) | 2.2 ms, or 266 tok/s | both heads read 417 MB in 1.35 ms each. A copy with 2 bits finds the finalists and reads 129 MB | in work. Drop it if one head needs more than 0.6 ms in the model. Compare the tokens with the full head | [BIB-486](BIB-486.md) |
| 2 | Find out why kernels are slower in the model than alone | up to 1.2 ms | the same kernels take 16 to 29% more time in the model | the chain with 6 to 8 GB of different weights instead of 512 MB. If it gets slower, the translation of addresses is the reason, and larger pages or another order of the tensors may help | [BIB-478](BIB-478.md) |
| 3 | Hyper-connections: weights stored by columns, up projection and Hadamard transform in one launch | 0.6 ms | 1.12 ms for these kernels and 0.74 ms for their down projections. Two other engines gained 0.35 to 0.5 ms with such kernels | the launches alone, then the model | [BIB-485](BIB-485.md), [BIB-487](BIB-487.md) |
| 4 | Matrices with about 512 threads get 1024 or the integer path back | 0.2 to 0.6 ms | 4.5 MB take 27.7 us instead of about 9. It concerns 160 launches, and the drafter most | a chain with 256 to 2048 inputs for each thread | [BIB-478](BIB-478.md) |
| 5 | Shared expert inside the launches of the routed experts | up to 0.5 ms | its three small products and one quantization are launches of their own. Strata puts it into the down projection of the experts | the expert block alone, with and without it | [BIB-485](BIB-485.md), [BIB-055](BIB-055.md) (`CAND-78`) |
| 6 | Draft tree with the same 8 rows (`CAND-930`) | +4% speed | unsure positions get a second candidate, and rows at the end of the chain, which are rarely reached, are dropped. It changes the graph of the target, so it is much work | replay logged lattices: a tree and a chain with the same number of rows. Below +3% tokens it is not worth it | [BIB-487](BIB-487.md), [BIB-474](BIB-474.md) |
| 7 | Input of the delta net in one launch | 0.43 ms | eight helpers per layer (rows, copies, transpose, convolution, small projection) take 13.3 us | the chain of these kernels against one kernel | [BIB-009](BIB-009.md), [BIB-487](BIB-487.md) |
| 8 | No selection in the sparse attention while all blocks fit (`CAND-923`) | 0.43 ms | below about 2048 tokens the selection keeps every block, but its kernels still run | logits before and after against the FP32 reference | [BIB-484](BIB-484.md), [PR #33873](https://github.com/ggml-org/llama.cpp/pull/33873) |
| 9 | Draft length for each round (`CAND-921`) | +1.7 to +2.7% speed, on prose +9 to +14%, if a row costs 0.85 ms as in Arcane. With 0.35 ms nothing | on prose most of the 7 tokens are wrong, and each one costs bytes and time | `--spec-draft-n-max` 3, 4, 5 and 7 in alternating sessions. It also gives the time per verified token, which nobody measured here | [BIB-483](BIB-483.md), [BIB-487](BIB-487.md), [PR #33429](https://github.com/ggml-org/llama.cpp/pull/33429), [PR #35503](https://github.com/ggml-org/llama.cpp/pull/35503) |
| 10 | Neighboring kernels with the same number of registers (`CAND-931`) | 0.47 ms at most | 626 changes per round, 0.75 us each. Arcane gained 1.7% with one number for all kernels | first a test that `maximum_registers` works for ESIMD in an ahead-of-time build | [BIB-476](BIB-476.md), [BIB-487](BIB-487.md) |
| 11 | Next dense matrix loaded into the L2 cache by kernels that leave the bus idle (`CAND-926`) | 0.4 ms for the delta net and the attention, up to 0.8 ms | the bus is idle for half of the round. Against it: such hints were slower on the RTX 4070, and no engine states an effect on this card | the delta net kernel and `ssm_out` as a chain, with and without hints; drop it below 4 us for each pair | [BIB-485](BIB-485.md), [BIB-029](BIB-029.md) |
| 12 | Small steps: drafter weights with 4 bits (0.2 ms), K and V in one launch (0.07), router matrix in BF16 (0.07, `CAND-925`), activation written with 8 bits by the kernel that makes it (0.1), delta net states written while the drafter starts (0.1) | 0.5 ms together | each one is a small share of the round | each one alone in the model is below the noise. Test them together | [BIB-141](BIB-141.md), [BIB-484](BIB-484.md), [BIB-485](BIB-485.md) |
| 13 | One synchronization for all outputs of a round, and a graph slot of its own for each of the two DFlash-2 graphs | a part of the 0.5 to 0.8 ms of waiting | several small copies and waits per round. Both graphs of the drafter share one slot, so each round builds both again | idle time between the last target kernel and the first draft kernel; count of reused graphs | [PR #30196](https://github.com/ggml-org/llama.cpp/pull/30196), [PR #31156](https://github.com/ggml-org/llama.cpp/pull/31156) |
| 14 | MTP with 2 to 4 tokens, or no speculation, for prose | not known | DFlash-2 accepts 16 to 19% on prose, and an MTP round verifies fewer tokens. On two R9700 cards MTP was 8% faster on prose and 2% slower on code. Both target files contain the MTP weights of 2026-12-07, which accept more | real prompts; leave out `-md` for MTP. Do it after idea 9 | [BIB-450](BIB-450.md), [BIB-447](BIB-447.md) |
| 15 | Draft vocabulary from a ranked list with 65536 tokens (`CAND-919`) | nearly the tokens of the full head for 0.2 ms more than the short list | it covers 97.9% of our answers | only if idea 1 fails for the drafter | [BIB-482](BIB-482.md) |
| 16 | Build without `GGML_SYCL_F16`, with `GGML_SYCL_DYNAMIC_PRECISION=BF16` | not known | [PR #35498](https://github.com/ggml-org/llama.cpp/pull/35498) reports 6.5% on a B70 with another model. The dense kernel reads BF16 weights directly now, so less is left to gain | one extra build, then a KLD check | |
| 17 | Text lookup behind a full block (`CAND-922`) | code edits +4 to +5% tokens, nothing on prose and math | more tokens on repeated text | code prompts only, needs fast kernels for more than 8 rows | [BIB-483](BIB-483.md), [BIB-420](BIB-420.md) |
| 18 | Fine-tune the drafter on answers of UD-Q4_K_XL | 1 to 3% | useful only for a kind of text that stays weak with the best public file; one or two days for answers and features | paired comparison on unseen prompts; keep it only above +3% | [BIB-475](BIB-475.md) |
| 19 | Draft during the verification | at most the draft time, about 1 ms | one card does both | needs a drafter trained for it | arXiv:2609.27396 |

What this adds up to (`DERIVED`):

| Step | ms per round | tok/s |
|---|---|---|
| best run now | 18.8 | 235 |
| idea 1 | 16.6 | 266 |
| ideas 3, 4, 5, 7, 8 and 10, with 0.35 and 0.3 ms for ideas 4 and 10 | 14.0 | 315 |
| idea 2, if all of it can be repaired | 12.8 | 345 |
| ideas 6 and 9, together +6% | 12.8 | 366 |

The goal needs 11.7 ms per round with these 6% more tokens. The round would read 5.3 GB, or 8.9 ms, so the kernels would have to use 76% of the read bandwidth. Arcane uses about 61% on this card, Strata 64%, and basalt would use 61 to 66% by the model in [PLAYBOOK.md](../PLAYBOOK.md#the-floor). So the list does not reach the goal by itself. It needs kernels that overlap their arithmetic with the reads of the next one, or a drafter that accepts more.

## Ideas that were tried

Moved from the list above, with their result.

| Idea | State | Result | Links |
|---|---|---|---|
| Drafter file of the Prexon contest, version 9 | helps, in use | +2.44% tokens per round instead of the expected 5 to 15% | [BIB-475](BIB-475.md) |
| Prefetch the rows of the embedding table in every mode, load the table after both contexts exist | replaced | the CPU gathers the rows (commit `ec52573b2`) | [BIB-479](BIB-479.md) |
| Embedding table in host memory of SYCL, read by the GPU | dropped | stalls of up to 20 s, because the memory is not pinned | [BIB-479](BIB-479.md) |
| V2 adapter with the recorded graph off | V2 in use, graph off not measured with it | a launch in a chain costs 0.59 us with a graph and 1.5 to 1.8 us without one | [BIB-476](BIB-476.md) |
| One persistent kernel for many operations | refuted | a barrier over all work-groups costs more than a launch | [BIB-476](BIB-476.md), [BIB-055](BIB-055.md) |
| Fewer launches in the grouped GEMM for the expert down projection | obsolete for Q4_K, Q5_K and Q6_K | the tiles replaced this path | [BIB-477](BIB-477.md), [BIB-452](BIB-452.md) |
| Dense launches with few rows, which use a small part of the card | now idea 4 | - | [BIB-042](BIB-042.md), [BIB-478](BIB-478.md) |
| Dense products in FP32 without a launch for the quantization | no effect on the time, smaller error | alone the kernels for the large matrices reach 82 to 87% of the bandwidth, in the model 70 to 75% | [BIB-478](BIB-478.md) |
| Larger draft vocabulary from ranges of ids, or all tokens | helps | +7.4% and +8.4% speed | [BIB-482](BIB-482.md) |
| Bound of the output head from the upper 4 bits and the norms (`CAND-924`) | replaced by idea 1 | it saves a quarter of the bytes for greedy requests and nothing for top-k | [BIB-484](BIB-484.md), [BIB-486](BIB-486.md) |

## Dropped without a test here

The evidence comes from others. The last column says what would bring the idea back.

| Idea | Why it was dropped | Reopen when | Links |
|---|---|---|---|
| Better path through the candidate lattice of DFlash-2 | the most probable path accepted 0.8 to 4.5% fewer tokens than the greedy walk on nine benchmarks; the best possible rule gains about 1% at most in a simulation | a replay of logged lattices shows +3% tokens | [BIB-474](BIB-474.md) |
| DMTP: the MTP head gives the first token of the block | section above | a paired comparison shows a gain on English prose | [BIB-475](BIB-475.md) |
| Draft trees | reopened on 2026-12-24 as idea 6: Arcane gained about 4% with a tree in the same 8 rows. Trees with more rows stay dropped, because every branch needs its own recurrent state and more bytes | - | [BIB-475](BIB-475.md), [BIB-485](BIB-485.md), [BIB-487](BIB-487.md), arXiv:2604.12989 |
| Restart of the drafter from rejected tokens (ReAnchor) | +15% tokens in the paper, but two thirds of it need a tree | a drafter with a tree is in use | [BIB-483](BIB-483.md) |
| Blocks longer than 8 with this drafter | a drafter that runs longer than its training loses 4 to 7% tokens | a drafter trained on 16 is as good on prose | [BIB-483](BIB-483.md) |
| Entropy coding of the weights | the codes are nearly random, 0.35 ms at most with a decoder that costs nothing | - | [BIB-484](BIB-484.md) |
| Fewer experts by skipping or replacing them (MoE-Spec, AcceptMoE, XShare) | not exact, against the rules of the project | the rules change | [BIB-484](BIB-484.md) |
