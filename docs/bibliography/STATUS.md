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
- File names are results of `profiling/intel/spec_bench.py`. They stay on the measuring machine in `profiling/intel/results/spec/`, because they hold model answers.

Setup of all rows dated 2026-12-24, unless a row says otherwise: Arc Pro B70, `w09` code (commit `3703f5830`), oneAPI 2026.2, Level Zero V1 adapter, recorded graph on, `-c 409600`, KV cache in Q8_0, RadixArk DFlash-2 drafter in Q8_0, 7 draft tokens, draft vocabulary 32768, one request at a time, temperature 0. About 1.5 CPU cores were busy with a [driver loop](#a-driver-loop-keeps-the-host-busy) in all runs.

## Reference speed

| Target | Prompts | Tokens per round | Accepted | ms per round | tok/s | File |
|---|---|---|---|---|---|---|
| UD-IQ4_XS | prose | 2.12 | 16.1% | 20.5 | 103.6 | `20261224-004537-base-UD-IQ4_XS` |
| UD-IQ4_XS | code | 4.47 | 49.6% | 21.8 | 205.4 | same |
| UD-Q4_K_XL | prose | 2.15 | 16.5% | 22.6 | 95.3 | `20261224-011906-lazy-xl`, sessions with a warm table |
| UD-Q4_K_XL | code | 5.07 | 58.4% | 23.8 | 213.5 | same |
| UD-Q4_K_XL | math | 4.99 | 57.4% | 23.5 | 213.6 | same |
| UD-Q4_K_XL, cold table | prose | 2.25 | 17.9% | 29.9 | 75.2 | `20261224-004807-base-UD-Q4_K_XL` |
| UD-Q4_K_XL, cold table | code | 4.38 | 48.4% | 29.0 | 150.8 | same |
| UD-IQ4_XS | synthetic | 5.06 | - | 20.4 | - | `20261224-005840-ablation-iq4` |
| UD-Q4_K_XL | synthetic | 5.06 | - | 22.6 | - | `20261224-010800-ablation-xl` |

- The best state so far for UD-Q4_K_XL is a mean of 174 tok/s over the three categories: 2 prompts per category, each with and without thinking, 384 tokens. The `base` runs used 4 prompts and 512 tokens, so their lengths are not comparable with it. They are also older than the fix of the math filter, so they have no math prompts.
- "Cold table" means that a part of the model was read from the disk during decode, see [below](#the-per-layer-embedding-table-is-read-from-disk). The page cache was not watched during the `base` run, so for these two rows it is a conclusion from the speed and from the CPU time of the server.
- Distance to the limit (`DERIVED`): a round of UD-Q4_K_XL reads about 5.0 GB. In 23.0 ms that is 36% of the nominal bandwidth of the card (608 GB/s). SGLang with the same model on an RTX PRO 6000 Blackwell Server (1597 GB/s) needs about 11.4 ms for each further round ([research notes](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/docs/research-notes.md)). With the tensor sizes of its checkpoint and our count of experts that is 37 to 38%. basalt on an RTX 5090 reaches 37 to 42%. With 4.07 tokens per round, 400 tok/s need 81%. A round as good as that of basalt would take 14 to 15 ms on the B70, see [PLAYBOOK.md](../PLAYBOOK.md#the-floor).
- Synthetic runs accept a fixed number of tokens. Their text turns into a loop (2 to 6% distinct groups of three words, against 92 to 100% with real prompts), so they show the time of the kernels and not the speed that a user sees.

## Measured comparisons

The change is given twice: for the medians of all sessions, and as the paired mean without the first block with its 95% interval. The first session of a run was often much slower than the others (23.3 instead of 20.4 ms, 32.9 instead of 25.2 ms). Leaving it out was decided after looking at the data, so a small effect needs one more run.

| Change | Target | State | Medians | Paired, first block left out | File |
|---|---|---|---|---|---|
| none, the same build twice | UD-IQ4_XS | noise level | +0.7% | +0.7% (-0.3 to +1.7) | `20261224-003721-aa-pcores-c008-iq4` |
| `c008` code to `w09` code | UD-IQ4_XS | helps | -17% | -17% (-19 to -15) | same |
| server threads only on the performance cores | UD-IQ4_XS | no effect | +1.1% | +0.8% (-1.9 to +3.6) | same |
| recorded graph off (`GGML_SYCL_ENABLE_GRAPH=0`) | UD-IQ4_XS | helps, confirm | -3.9% | -3.8% (-6.1 to -1.4) | `20261224-005840-ablation-iq4` |
| Level Zero V2 adapter (`SYCL_UR_USE_LEVEL_ZERO_V2=1`) | UD-IQ4_XS | helps, confirm | -6.1% | -6.0% (-7.3 to -4.7) | same |
| graph slots of the decoder off | UD-IQ4_XS | no effect | +0.9% | +1.1% (-0.4 to +2.6) | same |
| fast top-k off (`LLAMA_DISABLE_FAST_TOPK=1`) | UD-IQ4_XS | no effect | -0.5% | -0.4% (-2.1 to +1.3) | same |
| expert down projection without the grouped GEMM (`GGML_SYCL_MMID_SCHED=0`) | UD-Q4_K_XL | slower | +3.6% | not usable, two sessions were disturbed by page faults | `20261224-010800-ablation-xl` |

- The rows for the graph and the adapter contradict the older advice "graph on, V2 adapter off". For the adapter, that advice came from the UHD 770, where a submission through V2 cost about 5 us instead of 1.4 us. On Battlemage the SYCL runtime picks V2 by itself ([intel/llvm, `EnvironmentVariables.md`](https://github.com/intel/llvm/blob/sycl/sycl/doc/EnvironmentVariables.md)), so `SYCL_UR_USE_LEVEL_ZERO_V2=0` had turned the default off. Both changes together, and both on UD-Q4_K_XL, are not measured.
- `GGML_SYCL_MMID_SCHED=0` also gave another text in 12 of 12 requests, so the two expert paths do not compute identical logits. Which one is closer to the reference is not known.

## The per-layer embedding table is read from disk

State: cause and effect measured 2026-12-24, repair in the code open. It affects both targets, because they share the same table file.

- The table `per_layer_token_embd.weight` has 10.7 GiB and stays in host memory as a mapped file. Each token reads 16 rows of 72 bytes at random places, so a round of 8 tokens touches up to 128 different pages.
- `llama_model` loads the table into the page cache before it creates the device buffers. During the load the kernel often drops it again, although 12 to 17 GiB of memory are free. Seen in one session: 100% cached, 58% six seconds later, 44% after 19 seconds. In other sessions 1 to 3% were left, and in some all of it.
- While this preload is on, the batched prefetch of the rows is off (`can_prefetch` in `src/llama-model.cpp`). Each missing page is then a separate read of 4 KiB, one after the other.

UD-Q4_K_XL with real prompts, `20261224-011906-lazy-xl`:

| Loading mode | Table during decode | Major faults per round | ms per round | tok/s, mean of prose, code and math |
|---|---|---|---|---|
| preload (default) | 1 to 3% cached | 77 | 28.65 | 144.1 |
| batched prefetch (`LLAMA_LAZY_PRELOAD=0`) | 1 to 3% cached | 0.8 | 23.90 | 168.7 |
| `-lzm off` | cached, but the process itself was partly swapped out | 24 | 25.56 | 168.6 |
| `-lzm off` | 100% cached | 0.1 | 23.01 | 174.1 |
| batched prefetch | 100% cached | 1.6 | 23.15 | 173.2 |
| preload | 100% cached | 0 | 23.01 | 174.1 |

- So the state of the page cache decides, not the mode. The prefetch costs about 0.14 ms with a warm table and saves about 4.8 ms with a cold one.
- With the prefetch, a page that is still being read counts as a minor fault. The 0.75 ms between its two sessions are disk time that the count of major faults does not show.
- `-lzm off` does not protect against the reclaim. In its first session up to 968 MB of the memory of the server were swapped out and read back during decode.
- What evicts the pages: `kswapd`, according to `/proc/vmstat`. The Intel graphics driver has a known problem with reclaim under fragmented memory ([patch series of May 2026](https://lkml.iu.edu/2605.0/06868.html)). It fits, but it is not shown to be the cause here.
- The cached share and the swap come from a sampler on the host next to the benchmark. The fault counts come from the benchmark.
- The problem was found before: [BIB-350](BIB-350.md) measured 179 us per token for a cold table and 3 us for a warm one. The preload was the repair (`CAND-670`, [BIB-352](BIB-352.md)), and [BIB-365](BIB-365.md) then assumed that the pages stay.

Consequence for older numbers: a result without a fault count can be 5 to 7 ms per round too slow. With a warm table the difference between the two targets is about 2.2 ms per round (synthetic mode), not 7 to 9 ms.

Not done yet: turn the prefetch on in every mode, and load the table again after both contexts exist.

## A driver loop keeps the host busy

State: found 2026-12-24, not repaired, its effect on the results is not known.

- A GeForce GTX 970 is still in the machine. The installed driver (`nvidia-driver-620-open`) does not support it. The kernel module loads, fails and is dropped about three times per second, and the udev rule `71-nvidia.rules` loads it again each time. The kernel log shows this since the start of the machine on 2026-12-22.
- `systemd-udevd` and `modprobe` need about 1.5 cores for it. The benchmark files show the same: the median of `other_cores` is 1.53 to 1.66 in all runs with more than two requests, and no request is below 1.46.
- Comparisons between variants stay valid, because both sides had this load. Absolute times may improve without it.
- It did not evict the page cache while the machine was idle: the counters of `kswapd` did not move in ten seconds.
- `/etc/modprobe.d/zz-no-nvidia.conf` contains `install nvidia /bin/false`, but kmod ignores this line, because the module has a `softdep`. A change that should work, not tested: disable the udev rule (a link from `/etc/udev/rules.d/71-nvidia.rules` to `/dev/null`) and add `blacklist nvidia`.

## In the code, measured only together

These changes separate `c008` from `w09`. Only their sum was measured (row `c008` to `w09` above). The graph slots of the decoder and the fast top-k belong to the same step, and they were also measured alone.

| Change | Entries |
|---|---|
| expert gate and up kernel that decodes each distinct expert once | [BIB-040](BIB-040.md), [BIB-266](BIB-266.md) |
| fused hyper-connection kernel for Q8_0 weights and up to 16 columns | [BIB-050](BIB-050.md) |
| fused output step of the gated delta net for several tokens, with replay of the state | [BIB-147](BIB-147.md), [BIB-266](BIB-266.md) |
| fused row gather and scoring of the sparse attention index | [BIB-415](BIB-415.md), [BIB-417](BIB-417.md) |
| room for 64 recorded graphs instead of 16 | [BIB-043](BIB-043.md) |
| draft vocabulary of 32768 tokens for DFlash-2 | [BIB-392](BIB-392.md), [BIB-430](BIB-430.md) |
| IQ4 decoding with bit logic instead of table lookups | [BIB-036](BIB-036.md) |

## Claims that did not hold

| Claim | Where | State | Evidence |
|---|---|---|---|
| Speculative decoding or a kernel change has "KL = 0.000000" | 64 entries, each with a note | not established | No comparison with a full-precision reference was run. The rule of speculative decoding is lossless only if a token gets the same logits in every batch size. Here the output length at temperature 0 changes with `--spec-draft-p-min` on the same build. Upstream issues [#33941](https://github.com/ggml-org/llama.cpp/issues/33941) and [#33751](https://github.com/ggml-org/llama.cpp/issues/33751) report the same kind of difference. |
| Fast top-k and graph slots cost 35 to 55 tok/s | [BIB-466](BIB-466.md), handoff | refuted | No effect in alternating sessions, see above. The old numbers were single runs of 0.6 to 1.8 s on a busy host. |
| 262 tok/s is the clean peak | handoff | not established | The same configuration gave 187.9 and 262.3 tok/s within 13 minutes. |
| UD-Q4_K_XL is 7 to 9 ms per round slower because of its Q5_K and Q6_K kernels | older plans | refuted | 2.2 ms with a warm table. The kernels are busy for 20.0 ms against 17.5 ms per round. |
| DFlash-2 beats MTP on prose by 15% | [BIB-447](BIB-447.md) | not established | Calculated with 3.28 to 3.92 tokens per round. Measured: 2.12 to 2.25. MTP was not measured in the same run. |
| A draft vocabulary of 32768 covers 96 to 98% of the tokens | [BIB-056](BIB-056.md), [BIB-063](BIB-063.md), [BIB-382](BIB-382.md) | refuted | The list is a range of token ids, not a ranking by frequency. Counted on five kinds of text: 83 to 95%. |
| 8 tokens use about 43.6 distinct experts per layer | [BIB-446](BIB-446.md) | refuted | Counted on model answers: 29.9 for prose and 32.5 for code. |
| Greedy sampling copies all logits (7.95 MB) in each round | [BIB-466](BIB-466.md) | refuted | `build_sampling()` in `src/llama-graph.cpp` returns only the best tokens. The full copy comes back with a grammar, a request for probabilities or a logit bias, which includes `ignore_eos`. |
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

Other engines, other cards and other quantizations, so only the comparison inside each row counts. Sources and details are in [BIB-475](BIB-475.md).

The fastest result found for a card of this class is not from SYCL: Radiance on one Radeon AI PRO R9700 (32 GB, 640 GB/s) with its own 4-bit format and the same RadixArk drafter ([model card](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2)). Mean over its own prompts, one request at a time:

| Drafter | none | MTP, 2 tokens | DFlash-2, 3 tokens | DFlash-2, 7 tokens | DFlash-2, adaptive |
|---|---|---|---|---|---|
| tok/s | 138 | 215 | 248 | 255 to 260 | 272 |

In one adaptive run prose reached 191, code 302 and math 341 tok/s. A build with 3.2 bits per expert weight reached 280 tok/s. No result of 400 tok/s for one request on one card of this class was found. Such speeds are published for two R9700 cards (441 tok/s) and for the RTX 5090 with three times the bandwidth (prose 409, code 638, math 757 tok/s, basalt).

| Question | Result |
|---|---|
| Do other DFlash-2 files for this target accept more tokens? | the winners of the Prexon contest do: 3.67 instead of 3.19 tokens per round on 2000 mixed prompts, +13 to 15% on chats and code requests, +7% on math questions. They were trained on the same kind of prompts, so the gain here can be smaller. Five other files are within -1.2 to +1.9% on English and code |
| Does the MTP head as first token of the block help (DMTP)? | no: 2 to 7% fewer tokens per round on English and code, 4.5 to 6.1% slower over all prompts |
| Does a drafter help on open-ended English prose? | hardly: 141 tok/s with RadixArk, 138 without a drafter, 1.90 tokens per round |
| Verify fewer tokens when the drafter is not sure? | SGLang on an RTX PRO 6000: +3.8% speed at first, no gain after the kernels for 8 tokens were tuned. Radiance on an R9700: about +5 to 7% |
| Draft tree with a recurrent state for each node? | 2.82 to 3.03 tokens per round, but only +1.7% speed (-1.1 to +4.4); a tuned chain stayed faster |
| Draft vocabulary of 65536 tokens, chosen from model answers? | +2.5% speed (+0.7 to +4.4), 2.98 to 2.95 tokens per round |

## Open ideas, in order

The expected effects are estimates. The order follows the goal: more than 400 tok/s for UD-Q4_K_XL as the mean over prose, code and math.

| # | Idea | Why | Test that decides | Links |
|---|---|---|---|---|
| 1 | Replace the drafter file by version 9 of the Prexon contest | 5 to 15% more tokens per round at the same time per round; same layout, no change of the code | paired tokens per round on at least 16 prompts per category; keep it above +3% | [BIB-475](BIB-475.md) |
| 2 | Prefetch the rows of the embedding table in every mode, and load the table after both contexts exist | 4.8 ms per round lost with a cold table | real prompts with a fault count, started with a cold page cache | section above |
| 3 | V2 adapter with the recorded graph off, on both targets | each one alone saved 4 to 6% on UD-IQ4_XS | alternating sessions with a warm-up session first; watch for `OUT_OF_RESOURCES` errors, which BIB-437 expects with V2 and which did not show up in four sessions | [BIB-437](BIB-437.md), [BIB-045](BIB-045.md) |
| 4 | Fewer small launches in the round of 8 tokens: write the quantized activations in the kernel that produces them, and fuse the small kernels as in the path for one token | a round has 1640 to 1720 commands, plain decoding 834 per token. Radiance has no separate launch for the quantization, here there are 275 to 315 per round | time of all kernels without weights plus the waiting time, before and after | [BIB-009](BIB-009.md), [BIB-141](BIB-141.md), [Radiance](https://codeberg.org/StillDeadcode/radiance/src/branch/main/docs/MOE-W4.md) |
| 5 | Draft vocabulary ranked by frequency instead of a range of ids, or 65536, or none | tokens outside the list can never be drafted, 5 to 17% of the text. For another model a ranked list of 32768 tokens covered 96% of the answers and a range of ids 88% ([Radiance](https://codeberg.org/StillDeadcode/radiance/src/branch/main/scripts/draft_vocab_rank.py)) | real prompts; the full head costs about 0.7 ms more | [BIB-392](BIB-392.md) |
| 6 | MTP with 2 to 4 tokens, or no speculation, for prose | DFlash-2 accepts 16 to 18% on prose, and an MTP round verifies fewer tokens. On two R9700 cards MTP was 8% faster on prose and 2% slower on code. Both target files contain the MTP weights of 2026-12-07, which accept more | real prompts; leave out `-md` for MTP | [BIB-450](BIB-450.md), [BIB-447](BIB-447.md) |
| 7 | Build without `GGML_SYCL_F16`, with `GGML_SYCL_DYNAMIC_PRECISION=BF16` | the F16 build converts BF16 weights in an extra launch; [PR #35498](https://github.com/ggml-org/llama.cpp/pull/35498) reports 6.5% on a B70 with another model | one extra build, then a KLD check | |
| 8 | Skip the sparse attention selection while all pools fit | below about 2048 tokens the selection keeps every pool, but its kernels still run | time of the selection kernels in a trace; drop the idea below 0.2 ms | [PR #33873](https://github.com/ggml-org/llama.cpp/pull/33873) |
| 9 | A graph slot of its own for each of the two DFlash-2 graphs | both graphs have no outputs and share one slot, so each round builds both again | count of reused graphs of the draft context | [PR #31156](https://github.com/ggml-org/llama.cpp/pull/31156) |
| 10 | Choose the draft length by expected tokens per time | on prose most of the 7 tokens are wrong, and each one costs bytes. Radiance keeps the acceptance of each position as a moving average and picks the length with the most tokens per time; `p_min` looks at one token at a time | first the cheap bound: `-lv 4` prints the acceptance of each position, then `--spec-draft-n-max` 3, 4 and 7 on each category. For this drafter a shorter block gives the same first tokens, because its attention, convolution and selector only look back | [BIB-474](BIB-474.md), [PR #33429](https://github.com/ggml-org/llama.cpp/pull/33429), [PR #35503](https://github.com/ggml-org/llama.cpp/pull/35503), arXiv:2605.00342 |
| 11 | One synchronization for all outputs of a round | several small copies and waits per round | idle time between the last target kernel and the first draft kernel | [PR #30196](https://github.com/ggml-org/llama.cpp/pull/30196) |
| 12 | Fewer launches in the grouped GEMM | 4 dependent launches per layer for the down projection of UD-Q4_K_XL | blocks of 16 rows instead of 32, alternating sessions | [BIB-452](BIB-452.md) |
| 13 | Dense launches with few rows | small matrices use a small part of the card | their sum in a trace | [BIB-042](BIB-042.md) |
| 14 | Fine-tune the drafter on answers of UD-Q4_K_XL, mostly prose | useful only for a kind of text that stays weak with the best public file; days of work for the feature export | paired comparison on unseen prompts; keep it only above +3% | [BIB-475](BIB-475.md) |
| 15 | Suffix continuation after a fully accepted block | more tokens on repeated text | code prompts only | [BIB-420](BIB-420.md) |
| 16 | Draft during the verification | saves at most the draft time, about 1 ms on one card | needs a drafter trained for it | arXiv:2609.27396 |

## Dropped without a test here

The evidence comes from others. The last column says what would bring the idea back.

| Idea | Why it was dropped | Reopen when | Links |
|---|---|---|---|
| Better path through the candidate lattice of DFlash-2 | the most probable path accepted 0.8 to 4.5% fewer tokens than the greedy walk on nine benchmarks; the best possible rule gains about 1% at most in a simulation | a replay of logged lattices shows +3% tokens | [BIB-474](BIB-474.md) |
| DMTP: the MTP head gives the first token of the block | section above | a paired comparison shows a gain on English prose | [BIB-475](BIB-475.md) |
| Draft trees | section above; every branch needs its own recurrent state | a tree beats a tuned chain on another engine | [BIB-475](BIB-475.md), arXiv:2604.12989 |
