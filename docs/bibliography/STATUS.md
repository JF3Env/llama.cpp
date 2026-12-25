# Status of ideas and claims: SYCL backend on the Arc Pro B70

This file says what was tried on the B70, with which result, and what is still open. It is the only place that keeps the state of an idea. The index and the entries say what an idea is, not whether it works. Results of the CUDA work on the RTX 4070 and the defects of both backends are in [DEFECTS.md](../DEFECTS.md). How to measure is in [PLAYBOOK.md](../PLAYBOOK.md).

Last update: 2026-12-25.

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

**The reference since 2026-12-25 is a context of 400,000 tokens**, because the model is used there: **340.3 tok/s** and 11.337 ms per round with commit `fc780dbb6`, as the mean of prose, code and math, against 237.8 tok/s and 15.951 ms with the build of the evening before ([below](#behind-400000-tokens)).

Best result so far with UD-Q4_K_XL and short contexts: 369.3 tok/s and 10.694 ms per round with the first form of the joined launches of the attention ([BIB-497](BIB-497.md)), and 366.0 tok/s and 10.950 ms with commit `a29b47f16`. The settings are a drafter that scores all tokens (`--spec-draft-vocab 0`) and drafts that end by the probability of their path (`--spec-draft-p-path 0.25`, [BIB-489](BIB-489.md)). The whole way is in the [speed trail](../PLAYBOOK.md#speed-trail). The best result of 2026-12-24 was 340.3 tok/s and 11.909 ms with commit `7f65744da`. A part of its last step was luck: its texts have more accepted tokens on code. With the texts of the step before it would be about 334 tok/s (`DERIVED`). The repairs of the recorded graphs ([BIB-494](BIB-494.md)) are in all builds from `0ab2fd02c` on. In [long contexts](#long-contexts) the speed is lower. All rows have 2 blocks and 8 prompts per category, each with and without thinking, 512 tokens. The first four are from `20261224-090808-dense-vocab`, the next two from `20261224-151736-output-search`, the next three from `20261224-173423-draft-cut-mtp`, the next one from `20261224-182848-shexp-graph-slots`, the next three from `20261224-194428-kept-graphs`, the next one from `20261224-205653-fattn-few`, and the last five from `20261225-033437-now-short`, `20261225-065051-hc-two-launches`, `20261225-073641-align256` and, for two rows, `20261225-081453-heads`:

| Build, draft vocabulary | Tokens per round | ms per round | Prose | Code | Math | Mean tok/s |
|---|---|---|---|---|---|---|
| `22b6a92ac`, 32768 | 3.13 | 17.316 | 131.2 | 229.9 | 288.5 | 216.6 |
| `189a2584a`, the dense kernel in FP32, 32768 | 3.17 | 17.477 | 129.3 | 237.9 | 283.0 | 216.7 |
| same, 65536 | 3.33 | 17.632 | 132.9 | 247.9 | 317.5 | 232.8 |
| same, all 248320 | 3.52 | 18.784 | 129.1 | 252.5 | 323.3 | 235.0 |
| same, all 248320, later run | 3.44 | 18.786 | 127.3 | 241.8 | 321.2 | 230.1 |
| output heads in two stages, all 248320 | 3.46 | 16.403 | 144.0 | 291.5 | 363.5 | 266.4 |
| `15d5f9c1a`, all 248320 | 3.58 | 16.194 | 153.3 | 291.7 | 370.5 | 271.8 |
| same, path limit 0.25 | 3.37 | 14.260 | 171.5 | 298.7 | 362.2 | 277.5 |
| same, path limit 0.30 | 3.36 | 14.117 | 175.9 | 292.2 | 363.7 | 277.3 |
| shared expert in the expert tiles, path limit 0.25 | 3.41 | 13.764 | 183.3 | 305.0 | 377.5 | 288.6 |
| and the delta net in one launch ([BIB-493](BIB-493.md)) | 3.39 | 13.375 | 185.0 | 317.5 | 391.6 | 298.0 |
| and one block selection for all sparse attention layers, recordings found by all nodes ([BIB-484](BIB-484.md), [BIB-491](BIB-491.md)) | 3.39 | 12.888 | 192.0 | 330.1 | 405.2 | 309.1 |
| and kept graphs and samplers ([BIB-491](BIB-491.md)) | 3.39 | 12.232 | 201.3 | 350.0 | 429.2 | 326.8 |
| and few graph shapes, attention that stops at the last cell in use ([BIB-491](BIB-491.md)) | 3.43 | 11.909 | 207.1 | 376.0 | 437.9 | 340.3 |
| `0ab2fd02c` to `60cc886fa`, made for long contexts ([BIB-495](BIB-495.md)) | 3.39 | 12.105 | 206.0 | 346.3 | 436.0 | 329.4 |
| and the attention split over all cores, `ee68f90b7` | 3.39 | 11.874 | 210.3 | 351.3 | 440.2 | 333.9 |
| and the hyper-connections in two launches, `595cb02d8` ([BIB-493](BIB-493.md)) | 3.42 | 11.269 | 222.6 | 381.6 | 468.3 | 357.5 |
| and the experts chosen in the expert block, tensors at multiples of 256 bytes, more threads, `a29b47f16` ([BIB-488](BIB-488.md)) | 3.43 | 10.950 | 229.9 | 396.9 | 471.3 | 366.0 |
| and matrices with the same inputs and all heads of an attention in one launch each, first form of `c2ca5621e` to `fc780dbb6` ([BIB-497](BIB-497.md)) | 3.36 | 10.694 | 231.5 | 390.6 | 485.9 | 369.3 |

- Tokens per round are all tokens divided by all rounds here. The mean of the three texts is larger (3.84, 4.17 and 4.51 for the three sizes of the vocabulary, 4.45 for `15d5f9c1a` with full drafts, 4.28 with the path limit 0.25), because prose needs more rounds.
- The first build gave 231.7 tok/s at 17.40 ms and 186 W in the run before, with 4 prompts per category (`20261224-080653-moe-tiles`). The time per round is the same, but the prompts differ. So compare speeds only inside one file.
- The gain from 65536 to all tokens, 0.9%, is too small to be certain after two blocks.
- Commit `15d5f9c1a` passed the whole test series: 26465 of 26465 operator tests, `test-llama-archs` without a failure with the V1 adapter, the V2 adapter and recorded graphs, and the sampler test. The run with recorded graphs says nothing about replays, because these tests compute each graph once and a recording starts at the third run ([BIB-494](BIB-494.md)).
- The same build gave 235.0 and 230.1 tok/s with the same prompts and the same time per round. The texts differ, because they [did not repeat](#the-text-did-not-repeat) on that day. So look at the time per round first.
- In `20261224-182848-shexp-graph-slots` the build before gave only 269.7 tok/s, because its math requests had page faults in both blocks. So the gain of the shared expert is closer to 4% (from 277.5) than to 7%.
- The three rows from `20261224-194428-kept-graphs` have the same 48 texts, so their whole difference is the time per round.
- In `20261224-151736-output-search` the host was short of memory: 57,000 major page faults, and some math requests took 20 to 28 ms per round. The script takes the faster of the two runs of each request, so the result holds. With the undisturbed requests alone it is 264.7 tok/s.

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
- With the texts and full drafts of `15d5f9c1a`, 400 tok/s need rounds of 11.0 ms. Such a round reads 5.3 GB, which alone takes 8.9 ms at 595 GB/s. That is 55% of the 16.2 ms now, and the goal needs 81%. With the path limit 0.25 the goal needs 9.4, 11.1 and 11.6 ms on prose, code and math, against 11.1, 13.0 and 13.7 ms with the best build. That build uses 62 to 63% of the bandwidth, and the goal needs 73 to 76%. The best published engines reach 61 to 66%. See [PLAYBOOK.md](../PLAYBOOK.md#the-floor).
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

### Batches without a drafter

The whole model without a drafter, recorded graphs, UD-Q4_K_XL, contexts of 264 to 4064 tokens, measured on 2026-12-25. Median ms for a batch of 1 to 8 tokens. No text and no drafter plays a part, so these times show small steps better than the server does:

| Build | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| `ee68f90b7` | 7.685 | 8.751 | 9.607 | 10.258 | 11.987 | 12.658 | 13.195 | 13.609 |
| `595cb02d8` | 7.381 | 8.354 | 9.091 | 9.774 | 11.053 | 11.769 | 12.429 | 12.908 |
| `25cea6ce3` | 7.223 | 8.190 | 8.914 | 9.597 | 10.861 | 11.590 | 12.257 | 12.727 |
| `a29b47f16` | 7.165 | 8.123 | 8.845 | 9.512 | 10.484 | 11.183 | 11.821 | 12.314 |
| joined launches, `fc780dbb6` | 7.008 | 7.973 | 8.696 | 9.352 | 10.324 | 10.957 | 11.570 | 12.054 |

- From 5 tokens on, 0.26 ms of the step to `a29b47f16` is the output matrix in Q6_K. A server with a drafter reads the small copy of it instead ([BIB-486](BIB-486.md)), so it does not gain this part.
- One more token costs 0.72 ms on average in the last build and 0.85 ms in the first one (`DERIVED`: the difference between 8 tokens and 1 token, divided by 7).
- Without a drafter the last build would generate 1000 / 7.008 = 143 tokens per second with greedy sampling, if the server added nothing (`DERIVED`).

### Long contexts

All speeds above belong to short contexts. With the repaired build (`bd70d5f36`), UD-Q4_K_XL, the v9 drafter, the path limit 0.25 and `-c 409600`, measured on 2026-12-24 with `profiling/intel/long_context.py` in one conversation that grows to 403,449 tokens, answers of 300 to 400 tokens at temperature 0:

| Context, tokens | 12k | 56k | 109k | 152k | 369k | 391k | 403k |
|---|---|---|---|---|---|---|---|
| tok/s | 210 | 197 | 213 | 233 | 185 | 217 | 234 |
| ms per round | - | - | - | 15.7 | 19.4 | - | 18.55 |

- Prompts: 2100 to 2340 tok/s with 30k to 60k tokens of context, 1420 to 1730 tok/s with 370k to 403k.
- Real use by one user from 23:44 on, 275k to 360k tokens of context, temperature 1.0: 47 requests and 72,588 generated tokens at 193.7 tok/s as the mean (153 to 280), 18.08 ms per round, 3.50 tokens per round. The first prompt of 275,301 tokens ran at 2,145 tok/s, and the median request after it had 36 new tokens.
- Real use on 2026-12-25 with build `fc780dbb6`, tools in each request and temperature 1.0: 167 answers and 438,035 tokens at 236.0 tok/s, 13.08 ms and 3.09 tokens per round, with contexts of 39k to 357k tokens (median 230k). With 300k to 357k tokens: 244.2 tok/s and 13.20 ms. The table by context is in the [playbook](../PLAYBOOK.md#speed-trail).
- With the build of the evening before, a round takes 18 to 19 ms there, against 11.9 ms with short prompts. The selection of blocks for the sparse attention and what follows it cost 5 to 8 ms of it. [BIB-495](BIB-495.md) takes this apart.
- A fit of the rounds (`DERIVED`): 3.0 to 3.6 ms come as soon as the selection runs, above 2048 tokens of context, and 2.3 to 2.6 ms more until 400k. To read all pooled keys once would take 0.23 to 0.32 ms. Which kernels take the rest is not traced yet.
- Name the length of the context next to every speed. The 340 tok/s were first quoted without it.

The part of it that belongs to the target was measured again on 2026-12-25 with whole batches: no drafter, random tokens, table in memory, median ms. The old build is the one that the service used on 2026-12-24:

| Context | Build | 1 token | 2 tokens | 4 tokens | 5 tokens | 8 tokens |
|---|---|---|---|---|---|---|
| 4k | old | 8.503 | 9.429 | - | 13.045 | 14.732 |
| 4k | `ee68f90b7` | 7.893 | 8.966 | 10.457 | 12.174 | 13.654 |
| 100k | old | 9.800 | 10.646 | - | 14.798 | 17.262 |
| 100k | `ee68f90b7` | 7.995 | 9.068 | 10.536 | 12.337 | 13.804 |
| 360k | old | 10.009 | 10.856 | - | 15.576 | 18.372 |
| 360k | `ee68f90b7` | 8.162 | 9.266 | 10.797 | 12.552 | 14.037 |

- From 4k to 360k tokens a batch of 8 became 3.64 ms longer with the old build and 0.38 ms with the new one, a batch of 1 became 1.51 and 0.27 ms longer. So the selection is no longer a large part of a round ([BIB-495](BIB-495.md)).
- Not measured yet: whole batches of the builds since `595cb02d8` there, and a conversation that grows above 400k tokens or takes turns with a new build.

### Behind 400,000 tokens

The reference since 2026-12-25: the questions of the short benchmark behind a conversation of 400,000 tokens of source files (`spec_bench.py real --context 400000`). The state of the conversation is saved once and restored in each session. 8 prompts per category, each with and without thinking, temperature 0, one block, 48 requests per build (`20261225-104453-base400k`):

| Build | tok/s | ms per round | Tokens per round | Prose | Code | Math |
|---|---|---|---|---|---|---|
| service, installed on 2026-12-24 (`bd70d5f36`) | 237.8 | 15.951 | 3.34 | 161.9 | 253.3 | 298.2 |
| `a29b47f16` | 324.0 | 11.678 | 3.21 | 208.6 | 346.2 | 417.4 |
| `fc780dbb6` | 340.3 | 11.337 | 3.29 | 221.6 | 370.2 | 429.1 |

- The newest build needs 29.2% less time per round than the service (95% interval 28.4 to 30.1%) and gives 43.1% more speed. The texts are the same in 2 of 48 requests, because the kernels round in another way.
- By kind of text a round takes 10.64, 12.26 and 13.00 ms on prose, code and math, with 3.8, 6.1 and 7.1 rows. The build of the service takes 14.69, 17.44 and 18.53 ms.
- 400,049 tokens are read at 2,023 to 2,033 tok/s by the newest build and at 1,955 to 1,993 by the service, so the first request takes about 200 s. The chat template writes the thinking mode at the start of the prompt. A client that switches it makes the server read the whole context again.
- 400 tok/s need 1.7 to 1.8 ms less in every round with these texts (`DERIVED`).
- With short contexts the same kernels take 0.6 ms less.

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

Two later timelines are from synthetic runs, 16:19 with the output heads in two stages and 17:15 with the convolution window of the delta net in one launch as well (means of 263 and 284 equal rounds):

| | 16:19 | 17:15 |
|---|---|---|
| launches | 1365 | 1245 |
| busy | 14.9 ms | 13.9 ms |
| experts, with their helpers | 4.83 ms | 3.99 ms |
| output heads | 0.55 ms | 0.55 ms |
| convolution window of the delta net | 0.28 ms | 0.14 ms |

The kernels of the experts are the same in both. The texts are not, and a text decides how many different experts a batch needs. So compare whole rounds of two timelines only if both runs wrote the same text.

The last timeline of 2026-12-24 is from 21:30, with all changes of the evening, the path limit 0.25 and all draft tokens. It is the mean of 197 rounds of mostly math, with 7.7 rows on average. The bytes are those of 8 rows at 595 GB/s (`DERIVED`):

| Part | Launches | Time | Bytes alone | Above the bytes | Since 14:25 |
|---|---|---|---|---|---|
| experts, now with the shared one | 120 | 5.70 ms | 4.60 ms | 1.10 ms | +0.16 ms |
| dense products, target and drafter | 289 | 4.93 ms | 3.08 ms | 1.85 ms | -0.86 ms |
| hyper-connections before and after the blocks | 161 | 1.01 ms | 0.31 ms | 0.70 ms | -0.11 ms |
| output heads | 10 | 0.56 ms | 0.43 ms | 0.13 ms | -1.07 ms |
| gated delta net | 47 | 0.50 ms | 0.21 ms | 0.29 ms | -0.40 ms |
| sparse attention and attention of the drafter | 127 | 0.47 ms | 0.05 ms | 0.42 ms | -0.66 ms |
| router and choice of the experts | 40 | 0.19 ms | 0.14 ms | 0.05 ms | -0.21 ms |
| all other small kernels | 110 | 0.19 ms | 0 | 0.19 ms | -0.38 ms |
| sum | 904 | 13.54 ms | 8.8 ms | 4.7 ms | -3.5 ms |

- A layer with a delta net has 14 launches, against 26 at 14:25.
- The down projections of the hyper-connections are among the dense products, 81 launches with 0.73 ms. With them the hyper-connections take 1.74 ms, and their bytes alone 0.6 ms.
- The two numbers of registers change 544 times in a round. 501 launches with 128 registers take only 1.9 ms together, 401 with 256 registers take 11.7 ms, and the rest are copies.
- In the benchmark a math round of this build takes 13.7 ms with 7.4 rows, so the card still waits for about 0.4 ms (`DERIVED`).

The newest one is from 2026-12-25, 11:00 (`trace400k`): a pass of the target behind 400,000 tokens with the joined launches. Medians of 6, 29 and 91 passes with 1, 5 and 8 tokens, without the output search and the drafter. The bytes are divided by 595 GB/s (`DERIVED`), for the experts with the counted 23.5 and 31.2 different experts for 5 and 8 tokens:

| Part | Launches | 1 token | 5 tokens | 8 tokens | Bytes alone | Above the bytes, 5 and 8 tokens |
|---|---|---|---|---|---|---|
| experts with the shared one | 80 | 1.89 ms | 4.13 ms | 5.75 ms | 1.35, 3.53 and 4.61 ms | 0.61 and 1.15 ms |
| dense matrices alone | 70 | 2.16 ms | 2.27 ms | 2.44 ms | 1.95 ms | 0.32 and 0.50 ms |
| hyper-connections | 162 | 0.92 ms | 1.06 ms | 1.17 ms | 0.61 ms | 0.45 and 0.56 ms |
| dense matrices with the same inputs | 11 | 0.54 ms | 0.58 ms | 0.62 ms | 0.45 ms | 0.13 and 0.17 ms |
| choice of the blocks | 20 | 0.36 ms | 0.39 ms | 0.41 ms | 0.3 ms | 0.1 ms |
| delta net | 30 | 0.29 ms | 0.39 ms | 0.48 ms | 0.21 ms | 0.18 and 0.27 ms |
| attention with its heads | 30 | 0.17 ms | 0.26 ms | 0.32 ms | about 0.05 ms | 0.2 and 0.3 ms |
| router | 40 | 0.17 ms | 0.19 ms | 0.21 ms | 0.14 ms | 0.05 and 0.07 ms |
| first launch of the expert blocks | 40 | 0.13 ms | 0.15 ms | 0.14 ms | 0 | 0.15 ms |
| all other kernels | 28 | 0.04 ms | 0.04 ms | 0.04 ms | 0 | 0.04 ms |
| sum | 511 | 6.66 ms | 9.47 ms | 11.59 ms | 5.0, 7.2 and 8.3 ms | 2.2 and 3.3 ms |

- The gaps between these launches are not in the table: 511 times 0.44 us are 0.22 ms.
- The timeline ran at about 2.5 GHz and not at 2.8, so the parts that calculate are longer than in the short benchmark.
- The choice of the blocks, which was the reason for the slow long contexts on 2026-12-24, is 4% of a pass now.

A timeline of the kernels does not show the work of the host. A profile of the server thread at 19:31 found 1.55 ms of it per round, in which the card waits: 1.33 ms for the graphs of the target and 0.22 ms for the drafter. With graphs, recordings and samplers that stay it is 0.27 ms ([BIB-491](BIB-491.md)).

What the comparison of 04:00 and 14:25 shows:
- The dense kernel in FP32 did not make the dense products shorter. In the target the products and their quantization became 0.16 ms shorter, in the drafter 0.20 ms longer. Some small matrices became slower ([BIB-478](BIB-478.md)).
- The dense kernels are slower in the model than alone, by 0.28 ms per round if timelines are compared with timelines. The place of the weights in memory explains 0.25 ms of it ([BIB-488](BIB-488.md)). Earlier versions of this page said 1.2 and 0.59 ms. The first number also counted the expert blocks, whose time depends on the text. The second compared the timeline of 14:25 with chains that were not traced.
- One round changes 626 times between 128 and 256 registers per thread, and 712 times in the timeline of 16:19. A change costs 0.75 us in a chain ([BIB-476](BIB-476.md)). One number for all kernels should save about 0.26 ms, but the first test in the model was too noisy to show it ([BIB-488](BIB-488.md)).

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
| dense kernel in FP32 for up to 8 tokens | `189a2584a` | no effect on the time. The error is a third lower, see [below](#numerical-error) | 17.316 (216.6 tok/s) | 17.477 (216.7 tok/s) | `20261224-090808-dense-vocab`, [BIB-478](BIB-478.md) |
| draft vocabulary of 65536 instead of 32768 tokens | setting | helps | 216.7 tok/s, 17.477 | 232.8 tok/s, 17.632, tokens per round +5% | same |
| draft vocabulary of all tokens instead of 32768 | setting | helps | 216.7 tok/s, 17.477 | 235.0 tok/s, 18.784, tokens per round +11% | same |
| output heads in two stages, all draft tokens | `15d5f9c1a` | helps | 18.786 (230.1 tok/s, 204 W) | 16.403, 12.7% less with an interval of 12.4 to 12.9 (266.4 tok/s, 199 W). The new build also sets its registers with `maximum_registers` | `20261224-151736-output-search`, [BIB-486](BIB-486.md) |
| the same without a drafter | `15d5f9c1a` | helps | 8.236 per token | 7.781 per token, 5.5% less | `20261224-153249-search-exact` |
| 256 registers per thread in all kernels, synthetic mode | taken back | undecided: 0.26 ms expected, but the blocks differ by -0.68, -0.07 and +0.22 ms | 15.80 | 15.62, means of three blocks | `20261224-161451-one-grf-synth`, [BIB-488](BIB-488.md) |
| driver prefetches 16 or 256 KB of the code of a kernel instead of 1 KB, synthetic mode | setting | no effect shown | 16.03 | 15.57 and 16.30 | `20261224-162510-isa-prefetch`, [BIB-488](BIB-488.md) |
| convolution window of the delta net stores its history in place, one launch instead of five | `7cea44c8a` | helps, from the timelines only | 283 us of GPU time | 140 us, and 121 commands less | timelines of 16:19 and 17:15 |
| rows of the expert schedule sorted, and the state of the convolution written by the thread that reads it | `9d1ccba0e`, `7f8a44658` | repairs texts that did not repeat | 8 texts in 8 runs | 1 text in 6 runs, twice | [below](#the-text-did-not-repeat) |
| draft ends where the probability of its path falls below 0.25 (`--spec-draft-p-path`) | `15d5f9c1a` and the option | helps | 271.8 tok/s, 16.194 | 277.5 tok/s, 14.260: prose +11.9%, code +2.4%, math -2.2% | `20261224-173423-draft-cut-mtp`, [BIB-489](BIB-489.md) |
| the same with 0.30 | same | helps | same | 277.3 tok/s, 14.117: prose +14.7%, code +0.2%, math -1.8% | same |
| `--spec-draft-p-min 0.4` | same | not decided, the math requests were disturbed by page faults in both blocks | same | prose 170.2, code 297.4 tok/s, like the path limit 0.25 | same |
| shared expert as one more expert in the launches of the other ones, path limit 0.25 | `849ab9299` | helps | 14.402 (269.7 tok/s, 185 W) | 13.764, 3.7% less with an interval of 3.1 to 4.9 (288.6 tok/s, 193 W). Only requests without page faults: 0.50, 0.58 and 0.51 ms less on prose, code and math | `20261224-182848-shexp-graph-slots`, [BIB-493](BIB-493.md) |
| up to 32 kept graphs instead of 8, path limit 0.25 | part of `ae1072d21` | slower alone, helps together with the changes in the rows below | 13.764 (288.6 tok/s) | 14.063 (279.3 tok/s), with the same 48 texts. No graph was saved, and more recordings had to be updated | same, [BIB-491](BIB-491.md) |
| delta net in one launch instead of six, path limit 0.25 (`CAND-947`) | `8de14c456` | helps | 13.786 (286.7 tok/s, 192 W) | 13.379, 2.9% less with an interval of 2.5 to 3.6 (297.9 tok/s, 197 W) | `20261224-191046-delta-net-selection`, [BIB-493](BIB-493.md) |
| the same with one block selection for all sparse attention layers (`CAND-923`), recordings found by about 28 nodes of the graph | not kept | slower, because different graphs shared a recording | 13.379 (297.9 tok/s) | 13.754 (290.3 tok/s), with the same 48 texts | same, [BIB-484](BIB-484.md) |
| the same with one block selection, recordings found by all nodes of the graph | `faaf21b98`, `040eb8359` | helps | 13.375 (298.0 tok/s, 198 W) | 12.888, 3.5% less with an interval of 3.4 to 3.7 (309.1 tok/s, 201 W), with the same 48 texts | `20261224-194428-kept-graphs`, [BIB-491](BIB-491.md) |
| the same with kept graphs and samplers too (`CAND-939`, `CAND-943`) | `ae1072d21`, `66b0ee4f6` | helps | 13.375 (298.0 tok/s, 198 W) | 12.232, 8.7% less with an interval of 8.2 to 9.2 (326.8 tok/s, 208 W), with the same 48 texts | same |
| larger steps for the shapes of the graphs, and a new memory plan for each graph (`CAND-942`) | `cc9859578`, `ae1072d21` | helps requests with new shapes, costs a little in this benchmark | 12.228 (326.8 tok/s) | 12.273, 0.8% more with an interval of 0.6 to 1.1 (324.8 tok/s), same text in 47 of 48 | `20261224-202337-stable-shapes`, [BIB-491](BIB-491.md) |
| the same with an attention kernel for up to 8 tokens that stops at the last cell in use (`CAND-949`) | `7f65744da` | helps | 12.216 (327.3 tok/s, 207 W) | 11.909, 1.9% less with an interval of 1.6 to 2.6 (340.3 tok/s, 210 W), same text in 9 of 48 | `20261224-205653-fattn-few`, [BIB-491](BIB-491.md) |
| other public drafters with blocks of 8 instead of Prexon v9 | files | none is better | 342.4 tok/s, 12.015 | BE-DFlash2 328.0 tok/s, 4.2% less with an interval of 2.7 to 5.7. omkardamame v3 325.3, 5.0% less (3.7 to 6.3). Prexon winner 10 335.7, but one of its 96 requests took 6.9 s instead of about 2.3 s; without this request 0.7% less (1.9 less to 0.5 more), with equal tokens per round. One session each, 16 prompts per category. The run was stopped before the drafters with blocks of 16 | `20261224-213511-drafters`, [BIB-475](BIB-475.md) |
| KV cache of the drafter in Q8_0 instead of F16 | setting | no effect shown | 12.273 (324.8 tok/s) and 11.909 (340.3 tok/s) | 12.240 (330.6 tok/s) and 12.012 (337.6 tok/s) | `20261224-202337-stable-shapes`, `20261224-205653-fattn-few` |
| lists of cells for each token, a packed table of the pooled keys, block selection in two launches (`CAND-951`, `CAND-953`, `CAND-952`) | `0ab2fd02c`, `203a60727`, `60cc886fa` | helps with long contexts, see [above](#long-contexts). Short ones became slower | 11.934 (339.6 tok/s) | 12.105, 1.6% more (329.4 tok/s) | `20261225-033437-now-short`, [BIB-495](BIB-495.md) |
| the same with the attention of a few tokens split over all cores | `1e3b6fe10`, `ee68f90b7` | repairs the step back | 11.923 (339.9 tok/s, build of the evening) | 11.877, 0.5% less with an interval of 0.0 to 0.8 (333.8 tok/s, other texts) | `20261225-050616-attn-split` |
| kernels for each number of tokens, hyper-connections in two launches (`CAND-948`) | `ee8ee409a`, `595cb02d8` | helps. Prompts of 8192 tokens 1.1% slower ([DEF-034](../DEFECTS.md)) | 11.874 (333.9 tok/s) | 11.278, 5.1% less with an interval of 4.7 to 5.9 (357.1 tok/s) | `20261225-065051-hc-two-launches`, [BIB-493](BIB-493.md) |
| experts chosen in the first launch of the expert block, tensors at multiples of 256 bytes (`CAND-934`), at least 1024 threads for a dense matrix | `25cea6ce3`, `1c1fdf2f1`, `a29b47f16` | helps | 11.269 (357.5 tok/s) | 10.957, 2.5% less with an interval of 2.0 to 3.1 (365.8 tok/s) | `20261225-073641-align256`, [BIB-488](BIB-488.md) |
| matrices with the same inputs in one launch, all heads of an attention in one launch | first form of `c2ca5621e`, `88924b79e`, `fc780dbb6` | helps | 10.950 (366.0 tok/s) | 10.694, 1.8% less with an interval of 1.5 to 2.6 (369.3 tok/s) | `20261225-081453-heads`, [BIB-497](BIB-497.md) |
| the same two builds with 60 other requests | same | helps | 11.143 (369.6 tok/s) | 10.919, 1.7% less with an interval of 1.4 to 2.3 (378.9 tok/s), equal tokens per round | `20261225-082902-accept-heads` |
| behind 400,000 tokens: all changes since the evening of 2026-12-24 | `0ab2fd02c` to `fc780dbb6` | helps | 15.951 (237.8 tok/s) | 11.337, 29.2% less with an interval of 28.4 to 30.1 (340.3 tok/s) | `20261225-104453-base400k`, [above](#behind-400000-tokens) |
| the same place: the joined launches in their final form, with constant indices into the arguments | `c2ca5621e`, `88924b79e`, `fc780dbb6` | helps | 11.678 (324.0 tok/s) | 11.337, 2.9% less (340.3 tok/s, other texts) | same, [BIB-497](BIB-497.md) |
| behind 400,000 tokens: drafter in Q6_K, Q5_K and Q4_K instead of Q8_0, one session each | files | as many accepted tokens as Q8_0 | 339.4 tok/s, 3.34 tokens per round | 341.0, 346.2 and 344.9 tok/s, 3.33, 3.36 and 3.38 tokens per round, still with slow kernels for these formats | `20261225-111603-drafters400k`, [BIB-475](BIB-475.md) |
| the same place: cache of the drafter in Q8_0 instead of F16 | setting | as many accepted tokens | same | 347.7 tok/s, 3.39 tokens per round | same |
| the same place: drafter in Q4_K, its feed-forward matrices in Q3_K and Q2_K | files | rounds 1.0 and 1.9% shorter, 1.7 and 1.9% fewer tokens per round. No gain | 349.6 tok/s, 11.171 ms, 3.36 tokens per round | 351.0 and 349.8 tok/s, 11.000 and 10.917 ms, 3.30 and 3.29 tokens per round | `20261225-113543-drafter-bits`, [BIB-475](BIB-475.md) |
| the same place: requests with the tools of a coding agent, the same 48 prompts | setting | **slower**: 1.54 ms more per round (14%), or 0.30 ms for each verified row (0.27 to 0.34), because the server goes back to the full output head ([DEF-038](../DEFECTS.md)) | 346.2 tok/s, 11.30 ms at 5 rows | 291.1 tok/s, 12.87 ms at 5 rows. Tasks that end in tool calls: 299.2 tok/s, 13.81 ms, 4.12 tokens per round | `20261225-114915-tools-greedy`, [BIB-486](BIB-486.md) |
| MTP with 2 or 3 tokens in place of DFlash-2 | setting | slower on the mean, faster on prose | 271.8 tok/s with full DFlash-2 drafts | 203.2 and 220.5 tok/s: prose 167.5 and 167.2, code 214.7 and 236.8, math 227.4 and 257.5 | `20261224-173423-draft-cut-mtp`, [BIB-489](BIB-489.md) |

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
| graph slots of the decoder off | UD-IQ4_XS | no effect with full drafts. With drafts of changing length the slots matter ([BIB-491](BIB-491.md)) | +0.9% | +1.1% (-0.4 to +2.6) | same |
| fast top-k off (`LLAMA_DISABLE_FAST_TOPK=1`) | UD-IQ4_XS | no effect | -0.5% | -0.4% (-2.1 to +1.3) | same |
| expert down projection without the grouped GEMM (`GGML_SYCL_MMID_SCHED=0`) | UD-Q4_K_XL | slower | +3.6% | not usable, two sessions were disturbed by page faults | `20261224-010800-ablation-xl` |

- The rows for the graph and the adapter contradict the older advice "graph on, V2 adapter off". For the adapter, that advice came from the UHD 770, where a submission through V2 cost about 5 us instead of 1.4 us. On Battlemage the SYCL runtime picks V2 by itself ([intel/llvm, `EnvironmentVariables.md`](https://github.com/intel/llvm/blob/sycl/sycl/doc/EnvironmentVariables.md)), so `SYCL_UR_USE_LEVEL_ZERO_V2=0` had turned the default off. V2 is now in use. A launch in a chain costs 0.59 us in a recorded graph and 1.5 to 1.8 us without one ([BIB-476](BIB-476.md)), so with V2 the graph should win. This is not measured in the model.
- `GGML_SYCL_MMID_SCHED=0` also gave another text in 12 of 12 requests, so the two expert paths do not compute identical logits. Both are replaced by the tiles for Q4_K, Q5_K and Q6_K.

## The per-layer embedding table left the memory

State: repaired on 2026-12-24 (commit `ec52573b2`), but page faults came back in the afternoon, see the end of this section. It affected both targets, because they share the same table file. The mechanism is in [BIB-479](BIB-479.md).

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

**As normal memory of the process, when the host is short of memory.** From 15:17 on some sessions had 5,000 to 30,000 major page faults again, which is 1 to 19 per round, and single requests took 20 to 28 ms per round. The host runs with `vm.swappiness=100` and a swap of 8 GB in compressed memory, so the kernel compresses rows of the table when the page cache fills up, and each start of the server reads 24.7 GB through that cache (`ASSUMED`). A test: start the server with `-lm dio`, which reads the model file past the page cache. `-lm mlock` would keep the table in memory, but it needs a higher limit for locked memory than the 7.8 GiB of this machine. **Update (2026-12-25):** a mapped file does not stay in memory even when it is locked: half of its pages were gone after 3 hours. Memory of the process itself stays, so the service needs `--load-mode mlock` together with `-lzm off` and a limit above the 10.99 GB of the table. On that day a table that had left the memory cost 18.5 instead of 15.0 ms per round.

Consequence for older numbers: a result without a fault count can be 5 to 7 ms per round too slow. With a warm table the difference between the two targets was about 2.2 ms per round (synthetic mode), not 7 to 9 ms.

**In the host buffer of the driver, with `mlock`.** On 2026-12-25 the service ran for six minutes with `--load-mode mlock -lzm off`. Without `--no-host` this puts the table into memory of the xe driver, which nothing locks. Prompts were read with 370 to 1,316 instead of about 2,400 tok/s. Short tests did not show it, because all answers were right ([DEF-039](../DEFECTS.md), [BIB-479](BIB-479.md)). The settings since 12:06 are `--load-mode mlock --no-host -lzm off`.

## A driver loop keeps the host busy

State: found 2026-12-24, not repaired (it was still running at 21:52), its effect on the results is not known.

- A GeForce GTX 970 is still in the machine. The installed driver (`nvidia-driver-620-open`) does not support it. The kernel module loads, fails and is dropped three to four times per second, and the udev rule `71-nvidia.rules` loads it again each time. The kernel log shows this since the start of the machine on 2026-12-22.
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
| with the dense kernel in FP32, commit `189a2584a` | 0.0105 | 0.0094 | 96.7% |
| commit `15d5f9c1a`, with the repaired window of the convolution | 0.0105 | 0.0093 | 96.7% |
| kernels of the evening, `7f65744da` (`fattn-few`) | 0.0088 | 0.0101 | 96.7% |
| `fc780dbb6` and `59d81259c`, equal in every digit, 2026-12-25 | 0.007044 | 0.010828 | 97.45% |
| CPU backend with the quantized file | 0.0261, batch not noted | | 94.0% |

Context 4096, 2 chunks:

| Build | Batch of 8 | Batch of 8 with pending tokens | Batch of 512 |
|---|---|---|---|
| the build of 2026-12-24, late | | | 0.008723, same best token 95.92% |
| `fc780dbb6` and `59d81259c`, equal in every digit | 0.006714, 96.48% | 0.007849, 96.48% | 0.008072, 96.24% |

- The tiles did not change the error. The dense kernel lowers it most for batches of 8, the batches of speculative decoding.
- Between 0.006 and 0.011 remains in every variant since the dense kernel in FP32, and its source is not known.
- The first three values for a batch of 512 come from builds in which the state of the convolution could be overwritten too early, see the next section. With the repair the value is about the same.
- The kernels of the evening of 2026-12-24 round in another way. In batches of 8 the error did not grow: the difference is -0.0017 +- 0.0010. In batches of 512 it is +0.0009 +- 0.0004, which is the value from before this work again.
- The joined kernel of the delta net runs only with a drafter, when drafted tokens stay pending. With pending tokens and batches of 8 the error is 0.0184 for `w09`, the code before this work, 0.0102 for commit `15d5f9c1a`, 0.0085 for the kernels of the evening and 0.006056 for `fc780dbb6` and `59d81259c`. The best token is the same as in the reference in 95.2, 96.4, 97.0 and 97.43% of the positions. So the speed did not cost quality.
- A context of 512 does not test the choice of blocks of the sparse attention. Each token keeps 512 blocks of 4 cells, so up to 2048 tokens every block is taken. The value for 4096 is the first one with a real choice, and there at most half of the blocks are left out. Not proven yet: longer contexts, and real texts of the server judged by the FP32 file.
- The tokens that the server generates in sessions with tools, thinking and drafter were judged again by a second pass from the start of the text (`fc780dbb6`, contexts up to 57,402 tokens, 16,335 tokens). They follow its distribution, z = +0.8. The method is in section 4 of [BIB-504](BIB-504.md). It shows wrong states and wrong rows, but no fault that both passes share.

## The text did not repeat

State: found and repaired on 2026-12-24 (commits `9d1ccba0e` and `7f8a44658`), and tested with and without a drafter.

Two sessions of the same build with the same greedy requests gave the same text in 36 of 516 requests since the expert tiles, and in all of 1034 requests with the builds before them (counted over the result files up to 16:20, `DERIVED`). All of these 1034 had a drafter, so they say nothing about the second cause below. The first difference stood at about 10% of the text. There were two causes, both only in batches of more than 8 tokens:

| Cause | What went wrong | Since | Entry |
|---|---|---|---|
| the schedule on the card listed the rows of an expert in the order in which the threads arrived | the last bits of a row, because the rounding depends on the place of the row | expert tiles, `28e44a5e0` | [BIB-477](BIB-477.md) |
| the convolution window of the delta net stored the new state over the old one while another thread could still read it | wrong values for the first 3 tokens of a batch, only without a drafter | `0ec375ecc` of 2026-12-23 | [BIB-481](BIB-481.md) |

| Test, without a drafter | Before | After both repairs |
|---|---|---|
| code prompt, the most sensitive one | 8 texts in 8 runs | 1 text in 6 runs, twice, and again with recorded graphs off |
| prose, code and math, 300 tokens | - | 1 text in 4 runs each |

- With a drafter both sessions of each of the six settings in `20261224-173423-draft-cut-mtp` gave the same text in 48 of 48 real requests. Before, it was 5 of 48. In `20261224-182848-shexp-graph-slots` all four sessions of two builds that differ only in the kept graphs wrote the same 48 texts. In the four files from `20261224-191046` to `20261224-205653` each of the 12 builds and settings wrote the same 48 texts in both sessions.
- Two different settings still write the same text in only 5 to 11 of 48 requests. They verify other numbers of tokens at a time, and the last bits of a result depend on that.
- An operator test covers the order of the rows: it computes a block twice in one graph and compares the bits. No operator test catches the second cause, only the model does.
- A line "same text in N of M requests" in a result file from `20261224-075704` to `20261224-162510` says nothing. The times per round stay valid, but the tokens per round have more noise than before.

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
| DFlash-2 beats MTP on prose by 15% | [BIB-447](BIB-447.md) | refuted | Calculated with 3.28 to 3.92 tokens per round. Measured in one run on 2026-12-24: 2.46 tokens and 153.3 tok/s with full drafts, against 167.5 tok/s for MTP. With the path limit DFlash-2 is 2 to 5% faster than MTP on prose (171.5 and 175.9). On code and math it is 23 to 63% faster. |
| A draft vocabulary of 32768 covers 96 to 98% of the tokens | [BIB-056](BIB-056.md), [BIB-063](BIB-063.md), [BIB-382](BIB-382.md) | refuted | The list is a range of token ids, not a ranking by frequency. Counted on five kinds of text: 83 to 95%. Counted on 212 answers of the target: 91.6% as the mean of prose, code and math ([BIB-482](BIB-482.md)). |
| 8 tokens use about 43.6 distinct experts per layer | [BIB-446](BIB-446.md) | refuted | Counted on model answers: 29.9 for prose and 32.5 for code. |
| Greedy sampling copies all logits (7.95 MB) in each round | [BIB-466](BIB-466.md) | refuted | `build_sampling()` in `src/llama-graph.cpp` returns only the best tokens. The full copy comes back with a grammar, a request for probabilities or a logit bias, which includes `ignore_eos`. **Update 2026-12-25:** every request with tools has a grammar, and the full head costs 0.30 ms more for each row ([DEF-038](../DEFECTS.md)). |
| The V2 adapter must be off (`SYCL_UR_USE_LEVEL_ZERO_V2=0`) | [BIB-039](BIB-039.md), [BIB-098](BIB-098.md), [BIB-286](BIB-286.md), [BIB-428](BIB-428.md), [BIB-433](BIB-433.md), [BIB-437](BIB-437.md), [BIB-446](BIB-446.md), [BIB-467](BIB-467.md) | refuted | V2 is 2 to 6% faster in alternating sessions with both targets. |
| The dense kernel in FP32 saves 0.6 to 0.9 ms per round | [BIB-478](BIB-478.md) until 2026-12-24 | refuted | No change in alternating sessions, see above. The estimate compared old kernels in the model with new ones in a chain. |
| The same build gives the same text at temperature 0 | every comparison of texts | refuted for the builds with the expert tiles until the repairs of 2026-12-24 | 36 of 516 pairs of equal sessions, see [above](#the-text-did-not-repeat). |
| In the expert tiles a token gets the same result in every batch | [BIB-477](BIB-477.md) until 2026-12-24 | refuted | The sums of the integers are exact, but the rounding of a row depends on its place. |
| The translation of addresses makes kernels slower in the model | [BIB-478](BIB-478.md) until 2026-12-24 | refuted as the main reason | No difference between 512 MB and 16 GB of weights. At 24 GB, the real case, 0.3 to 2 us for each launch, or about 0.2 ms per round ([BIB-488](BIB-488.md)). |
| Matrices with 512 threads cannot keep the memory busy | [BIB-478](BIB-478.md) until 2026-12-24 | refuted | 4.5 MB take 10.05 us with 512 threads in a chain, and 20.7 us right behind a launch with 128 registers per thread ([BIB-488](BIB-488.md)). But in the three later timelines the two matrices of the drafter take 19.8 us, also with one number of registers. **Update (2026-12-25):** the claim holds. In a new chain a matrix of 2048 x 2048 takes 13.8 to 20.8 us with 512 threads and 9.8 to 11.8 us with 1024. Why the older chain had given 10.05 us is not known. In use since `a29b47f16`. |
| One number of registers for all kernels saves 0.47 ms | [BIB-476](BIB-476.md), [BIB-487](BIB-487.md) until 2026-12-24 | not established | 15.62 against 15.80 ms per round with more noise than gain. A count that includes what the small kernels lose gives 0.26 to 0.30 ms ([BIB-488](BIB-488.md)). |
| One persistent kernel is cheaper than many launches | [BIB-055](BIB-055.md) | refuted on this card | A barrier over all work-groups costs 2.5 to 5 us, a launch in a recorded graph 1.0 to 1.3 us with its work ([BIB-476](BIB-476.md)). |
| A launch in a recorded graph costs 0.205 us | [BIB-375](BIB-375.md), [BIB-405](BIB-405.md), [BIB-411](BIB-411.md) | refuted | 0.59 us (V2) or 0.95 us (V1) between dependent kernels, 1.1 to 1.3 us for the fixed cost of a launch that reads memory ([BIB-476](BIB-476.md)). The smallest launch in a chain takes 0.68 us, 0.44 us of it between the last thread of one launch and the first thread of the next (2026-12-25). |
| The drafter waits 163 us per round for the target in `sched_reserve()` | evaluation of the host profile of 2026-12-24 | refuted | 488 of the 490 samples belong to the last batches of 8 prompts. In a round this wait is 0.6 us. The avoidable wait is in the sampler, 125 us ([BIB-500](BIB-500.md)). |
| The barrier of ESIMD also orders the global memory | comment in `xe2.hpp` until `fb08ad82b` | refuted | It orders only the local memory ([PLAYBOOK.md](../PLAYBOOK.md#7-rules-for-small-launches)). |
| Kernels read at 616 to 897 GB/s | [BIB-111](BIB-111.md), [BIB-257](BIB-257.md), [BIB-334](BIB-334.md) | refuted | The card reads 595 to 601 GB/s. The launch cost was subtracted from times that do not contain it. |
| Memory from `sycl::malloc_host` is pinned | many entries, for example [BIB-045](BIB-045.md), [BIB-187](BIB-187.md), [BIB-428](BIB-428.md) | refuted | The kernel can swap it out ([BIB-479](BIB-479.md)). |
| The CPU backend, or the GPU with `GGML_SYCL_DYNAMIC_PRECISION=F32`, is an exact reference | [BIB-457](BIB-457.md), [BIB-467](BIB-467.md) | refuted | Both have a larger error than the normal GPU build: 0.026 and 0.015 against 0.010 ([BIB-480](BIB-480.md)). |
| Fewer registers or spills make a kernel faster | [BIB-445](BIB-445.md), [BIB-449](BIB-449.md), [BIB-452](BIB-452.md), [BIB-453](BIB-453.md), [BIB-458](BIB-458.md), [BIB-464](BIB-464.md), [BIB-469](BIB-469.md), [BIB-470](BIB-470.md) | not established | Compiler output only. In the vector attention kernel, variants with more spills were faster. |

## Older results on this card

These come from single runs or single traces of the earlier effort. Use them as hints and repeat them before you build on them.

| Change | Result | Entry |
|---|---|---|
| Uncached L2 hint (`L1UC_L2UC`) on weight loads | much slower: 130.0 to 91.4 tok/s, expert kernel 26.5 to 63.7 us. Confirmed on 2026-12-24: such reads reach only 138 GB/s | [BIB-348](BIB-348.md), [BIB-476](BIB-476.md) |
| Attention kernel with one staging step (`ST = 1`) | slower: 18.5 to 23.6 us for each call | [BIB-340](BIB-340.md) |
| A candidate that was faster on a slice of 4 layers | 7.9% slower on all 40 layers | [BIB-058](BIB-058.md) |
| 128 registers forced on the expert kernels of IQ4_XS and Q4_K | spills, slower | [BIB-358](BIB-358.md) |
| Tracing with the Intel PTI library | adds about 9.7 us to each launch, so idle time in a trace is too long. The times of the kernels are right, checked on 2026-12-24: alone 52.0, 19.0 and 8.5 us with tracing, 53.0, 19.7 and 9.3 us in a recorded graph without it | [BIB-363](BIB-363.md), [BIB-478](BIB-478.md) |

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
| Do other DFlash-2 files for this target accept more tokens? | the winners of the Prexon contest do: 3.67 instead of 3.19 tokens per round on 2000 mixed prompts, +13 to 15% on chats and code requests, +7% on math questions. They were trained on the same kind of prompts. Measured here with 16 prompts per category the gain is only +2.44% (+0.89 to +4.02). Five other files are within -1.2 to +1.9% on English and code. Three more files measured here are not better than version 9: 7.2% and 4.2% fewer tokens per round, and equal for winner 10 of the same contest |
| Does the MTP head as first token of the block help (DMTP)? | no: 2 to 7% fewer tokens per round on English and code, 4.5 to 6.1% slower over all prompts |
| Does a drafter help on open-ended English prose? | hardly: 141 tok/s with RadixArk, 138 without a drafter, 1.90 tokens per round |
| Verify fewer tokens when the drafter is not sure? | SGLang on an RTX PRO 6000: +3.8% speed at first, no gain after the kernels for 8 tokens were tuned. Radiance on an R9700: about +5 to 7%. Arcane verifies 4.1 rows on prose and 7.1 on math; its gain alone is not stated. llama.cpp PR #33429 with Qwen3.6-35B-A3B: 18.6% slower alone, 5.3% faster when the graphs are kept. Here +2.1% ([BIB-489](BIB-489.md)) |
| Draft tree with a recurrent state for each node? | CJK report: 2.82 to 3.03 tokens per round, but only +1.7% speed (-1.1 to +4.4); a tuned chain stayed faster. Arcane on a B70: about +4% speed with a tree that needs no more rows than the chain. DASH on Qwen3.8-27B: 6.36 tokens per round with a tree of 15 nodes, 5.64 with a chain of 15 tokens from the same drafter ([BIB-492](BIB-492.md)) |
| Draft vocabulary of 65536 tokens, chosen from model answers, against the full head? | +2.5% speed (+0.7 to +4.4), 2.98 to 2.95 tokens per round |

## Open ideas, in order

The expected effects are estimates (`DERIVED` or `ASSUMED`) for the reference behind 400,000 tokens: path limit 0.25, rounds of 10.6, 12.3 and 13.0 ms on prose, code and math, 340.3 tok/s with commit `fc780dbb6`. 0.1 ms less is about 0.8% more speed. The order follows the goal, more than 400 tok/s for UD-Q4_K_XL as the mean over prose, code and math, and then the work that an idea needs. The numbers in the first column change with every update of this page, so name an idea by its `CAND` id.

| # | Idea | Expected | Why | Test that decides | Links |
|---|---|---|---|---|---|
| 1 | No needless waits of the host between the passes: a context waits only for its own work (`CAND-963`), no copy of an empty input (`DEF-036`), no wait for a thread without a task (`CAND-965`), the features for the drafter submitted behind the target pass (`CAND-964`) | 0.17 ms: 0.078, 0.017, 0.025 and 0.048 | the card waits 245 us per round for the host, and only two of nine waits are needed. No kernel and no result changes | each step alone in alternating sessions with equal texts, and a new host profile | [BIB-500](BIB-500.md) |
| 2 | Drafter in Q4_K with the kernels for tiles | 0.21 ms, with Q5_K 0.13 | the drafter reads 262 MB in its layers. In 72 requests behind 400,000 tokens Q4_K accepted 3.38 tokens per round and Q8_0 3.34. Fewer bits than Q4_K win nothing: with Q3_K or Q2_K in the feed-forward matrices the shorter rounds are paid with 1.7 and 1.9% fewer tokens | the kernels are measured alone. Then the server in alternating sessions, with a cache of the drafter in Q8_0 as well | [BIB-475](BIB-475.md), [BIB-498](BIB-498.md), [BIB-141](BIB-141.md) |
| 3 | The idle memory bus in front of the experts: the router in BF16, half of it loaded by the hyper-connection (`CAND-925`), the shared expert loaded by the launch that chooses the experts (`CAND-961`), and the first tiles of the chosen experts (`CAND-962`) | 0.12 to 0.2 ms: 0.084 (measured alone), 0.04 to 0.08, 0.04 at most. **Update (2026-12-25):** the first two were built as one launch and bring nothing in the model (10.764 against 10.760 ms per round). Not merged | the bus is idle for 8.6 of the 13.3 us of the three launches in front of each of the 40 expert blocks. In the hyper-connection only a quarter of its idle time could be used | a chain in which the first launch of the expert block asks for 0 to 2.23 MB | [BIB-499](BIB-499.md), [BIB-484](BIB-484.md) |
| 4 | Output search of the drafter with a smaller safety distance (`CAND-957`), and without the first position (`CAND-956`) | 0.08 ms | the search scores about 2500 rows for each position exactly, and the target checks every token anyway. **Update (2026-12-25):** a learned sketch of 192 bytes for each row (`CAND-975`, [BIB-505](BIB-505.md)) would replace both and save about 0.17 ms, minus 0.1 to 0.3% of the tokens. Its file is ready | time and tokens per round with a distance of 4, 3, 2 and 1 widths | [BIB-498](BIB-498.md) |
| 5 | Fewer launches in the drafter: the selector in one (`CAND-958`), the rotation by a team of threads (`CAND-959`), the layers in 7 instead of 15 (`CAND-960`) | 0.13 ms: 0.05, 0.025 and 0.056 | the passes of the drafter take about 1.3 ms, their bytes 0.70 ms | chains first, then all together in the server | [BIB-498](BIB-498.md) |
| 6 | Next matrix loaded into the L2 cache by launches that leave the bus idle (`CAND-926`) | 0.04 to 0.08 ms for both open pairs, 0.01 to 0.03 of it behind the hyper-connections | in use for the second launch of the hyper-connections. Measured alone: 1.0 to 1.5 us for `ssm_out` during the delta net, 0.3 to 0.85 us for a large matrix behind a hyper-connection. Both are below the 4 us that were set as the limit for this idea, so only the second one, which needs two fields and no new code, is worth a try. Against the idea: such hints were slower on the RTX 4070 | the two fields in the model, together with idea 3 | [BIB-490](BIB-490.md), [BIB-499](BIB-499.md), [BIB-029](BIB-029.md) |
| 7 | Hyper-connections closer to their bytes | 0.45 ms at most with 5 tokens, no design yet | next to the experts this is the largest block of time above the bytes now: 81 places take 13.1 us each in their two kernels, and their 4.5 MB are read in 7.6 us | first the share of the start, of the barriers and of the last sum, with time stamps in the threads | [BIB-493](BIB-493.md) |
| 8 | Next kernel started before the one before it ends (`CAND-935`) | 0.1 to 0.28 ms | 0.44 us of each launch lie between the last thread of one and the first thread of the next, and a round has about 640 launches. On NVIDIA cards this brought 1 to 3% with 8 tokens per batch. Intel has not released it for Xe2 yet. The limit is measured: a chain without any wait is 0.6 to 1.6 us shorter for a small launch and 2.3 to 3.3 us for a large one, about 0.7 ms per round at the very most | a chain with `SkipImplicitInOrderDependencies=1`; stop below 0.2 us for each launch | [BIB-490](BIB-490.md) |
| 9 | One number of registers for all kernels, second test (`CAND-931`) | about 0.2 ms before the joined launches, less now | a change costs 0.75 us in a chain, and the small kernels lose with 256 registers. New kernels with the number of their neighbours do the same without a loss | count the changes in a new timeline first. Then the build with 256 registers again, now that equal builds write equal texts | [BIB-488](BIB-488.md) |
| 10 | Pages of 1 GiB for the weights (`CAND-938`) | 0.14 ms at most | the translation of addresses costs 0.3 to 2 us for a large launch with 24 GB of weights | weights allocated with `zeMemAllocDevice` and an alignment of 1 GiB, first in the chain with 24 GB | [BIB-488](BIB-488.md) |
| 11 | Larger prefetch of the code of a kernel by the driver | 0.1 ms (`ASSUMED`) | the driver loads 1 KB, the kernels have 8 to 220 KB, and small launches take 1.0 to 1.9 us longer in the model than alone. Only a setting | `NEOReadDebugKeys=1 LimitIsaPrefetchSize=` 1024, 4096, 16384, 65536 in alternating sessions. The first test had too much noise | [BIB-488](BIB-488.md) |
| 12 | Small steps: delta net states written while the drafter starts (0.1), no counter write for each launch (`CAND-936`) | 0.1 ms and more | each one is a small share of the round | each one alone in the model is below the noise. Test them together | [BIB-485](BIB-485.md), [BIB-487](BIB-487.md), [BIB-490](BIB-490.md) |
| 13 | Draft tree with the same 8 rows (`CAND-930`) | +3% speed at most, 0 to 1% on top of the path limit | unsure positions get a second candidate, and rows at the end of the chain, which are rarely reached, are dropped. It changes the graph of the target, so it is much work | the replay is done. Take it up again when the time for a row has fallen | [BIB-489](BIB-489.md), [BIB-487](BIB-487.md) |
| 14 | Recordings that survive a pause, and that are made when the server starts (`CAND-950`) | nothing in the benchmark. The first request and the first one after a pause of two minutes become as fast as the others | recordings are dropped after 120 s without use, and the benchmark has no pauses | one request, a pause of 130 s and the same request again, with `GGML_SYCL_GRAPH_EVICTION_TIMEOUT` at 120 and at 86400 | [BIB-491](BIB-491.md) |
| 15 | Build without `GGML_SYCL_F16`, with `GGML_SYCL_DYNAMIC_PRECISION=BF16` | not known | [PR #35498](https://github.com/ggml-org/llama.cpp/pull/35498) reports 6.5% on a B70 with another model. The dense kernel reads BF16 weights directly now, so less is left to gain | one extra build, then a KLD check | |
| 16 | Copies of the context: after 15 equal tokens a copy in place of the draft (`CAND-971`), or behind a full block (`CAND-922`) | nothing on the benchmark. Steps of agents +6.5 to +9.3% and edits +22 to +32% in a replay with the kernels of today, but nothing if the drafter already knows the far text | in 240 public steps of agents with this target 39% of the tokens stand in copied runs of 8 or more, 17% come from farther back than 2,048 tokens. A copy without the drafter saves 1.2 ms | 12 own edits of code in the stored conversation, once with the old code far away and once with the same code quoted again at the end. No new code and one start of the server, about 3 minutes. Only if the second form accepts more tokens, a run with `ngram-simple` | [BIB-503](BIB-503.md), [BIB-483](BIB-483.md), [BIB-492](BIB-492.md), [BIB-420](BIB-420.md) |
| 17 | Drafts of more than 7 tokens: a second block (`CAND-944`), a drafter with a block of 16 (`CAND-945`), kernels for 9 to 16 rows (`CAND-946`) | second block +3 to +5% if a row costs 0.71 ms, nothing at 1 ms. Block of 16 0 to +2%. +8 to +12% with a drafter trained for a second block. With copies of 15 tokens the kernels bring 3 points on steps of agents and 15 on edits | all 7 tokens are right in 40% of the rounds on code, 66% on math and 3% on prose. But all fast kernels end at 8 rows, and a further row costs about 1.1 ms now | two converted drafters with blocks of 16 (dymoo, karwin) with drafts of 7, 11 and 15 tokens. Only the accepted tokens count, not the speed. Below 4 more tokens for each full block stop | [BIB-492](BIB-492.md), [BIB-475](BIB-475.md) |
| 18 | A drafter for agent sessions: first two public ones, then their change added to version 9 (`CAND-968`), then a run of our own (`CAND-969`) | agent sessions 0 to +5% (`ASSUMED`), prose, code and math 0 to +3% | two public drafters gained 18 to 60% on agent sessions against the RadixArk file. Version 9 has seen such sessions too, so how much is left is not known. Code, 2.4 billion tokens of answers of this target and small features (4 KB per token) are public | two sessions for each file in the tool mode, no training, about 40 minutes. Both files are converted. Train only if one of them is 5% better on a kind of text | [BIB-502](BIB-502.md), [BIB-475](BIB-475.md) |
| 19 | The far text that the drafter needs, moved into its window (`CAND-967`) | nothing on the benchmark. Steps of agents +9.4 to +13.5% and edits +20 to +32% at best in a replay, but only 3 to 5% on top of a lookup. In a paper +29 to +99% tokens per round where the answer repeats a long prompt | the drafter reads only the last 2,048 of 400,000 tokens. The paper moves its keys and values, 1.1 GB for the whole context in host memory | the same test as for number 16. The tokens per round with the old code quoted at the end are the best case | [BIB-503](BIB-503.md), [BIB-502](BIB-502.md), arXiv:2612.03576 |
| 20 | Draft during the verification | at most the draft time, about 1 ms | one card does both | needs a drafter trained for it: an unchanged one kept only 56 to 58% of its accepted tokens in the paper | [BIB-492](BIB-492.md), arXiv:2609.27396 |
| 21 | A higher path limit for the draft, `--spec-draft-p-path` 0.35 to 0.4 (`CAND-978`) | +0.8 to +0.9% at temperature 0, +1.6 to +1.9% on a mix like the real use at temperature 1.0, in a replay | a round has become shorter and a row more expensive since 0.25 was chosen | alternating sessions with 0.25, 0.35 and 0.4. No new build | [BIB-507](BIB-507.md) |
| 22 | The signs of the sketch as first plane for the output search of the target (`CAND-973`) | 0.11 ms for greedy requests, 0.07 ms with top-k 20, calculated | the scan reads half of the bytes, and the guarantee stays | same tokens as the full head on 10,000 positions of each kind of text, then the time of the search | [BIB-505](BIB-505.md) |
| 23 | Drafted rows that stop behind a middle layer (`CAND-977`) | +0.9 to +1.5% at best, before the cost of the check | 1.27 rows per round are rejected | not now. First the quality of a check on saved states | [BIB-506](BIB-506.md) |

Ideas for the use as a service. They do not change the time of a round in the benchmark, because its requests are greedy, carry no tools, and only the decode is measured. The first one is the largest open step for a coding agent, about ten times as large as the first idea above:

| Idea | Expected | Why | Test that decides | Links |
|---|---|---|---|---|
| The list of the best tokens also for requests with tools (`CAND-970`, repairs [DEF-038](../DEFECTS.md)) | 1.2 ms per round on prose, 1.9 on code and on tasks with tool calls, 2.1 on math: 291 to about 335 tok/s behind 400,000 tokens | with tools the server has a grammar, and with a grammar the target calculates and sends all 248,320 scores for each row, although the grammar lets ordinary text pass and the code checks only the chosen token. A rejected token costs a check of the whole vocabulary on the host in addition, 24 ms | **being written** since 2026-12-25. The tool mode of the benchmark: equal texts, the time of a round, and the number of rows that still need all scores | [BIB-486](BIB-486.md), section 8 |
| The schedule of the experts by counting, without a sort (`CAND-966`, repairs [DEF-037](../DEFECTS.md)) | 22.6 ms less for each batch of 512 tokens: prompts 13% faster, and 400,000 tokens are read in 179 instead of 197 s | the sort of 2026-12-24 takes 590 us for each layer. A thread for each expert can find its rows and their places without a sort, a barrier or an atomic operation, and the list stays the same bit by bit | the old and the new list compared for random experts, then the speed of a prompt | [BIB-501](BIB-501.md) |
| One list of cells for each token, for batches of 2 to 8 tokens (`CAND-951`) | **implemented** in `0ab2fd02c` and `ee68f90b7`. With the next two: 4.34 ms less for a batch of 8 behind 360k tokens, 1.08 ms less behind 4k | tokens that shared a list brought up to 16,384 cells, more than the 4096 that the attention kernel for few tokens takes, so the older kernels ran | done, for whole batches and for the server with the drafter behind 400,000 tokens | [BIB-495](BIB-495.md) |
| Selection by the maxima of groups of scores (`CAND-952`) | **implemented** in `60cc886fa`. The selecting launch takes 9.9 us for 75,776 blocks and 8 tokens | the radix selection read all scores several times. With the maxima of chunks of 16 only the scores of the best 512 chunks are compared, and the result is the same as with a full sort | done on recorded scores, open: quality at long contexts | [BIB-495](BIB-495.md) |
| Visible blocks as a range for each token, and tables of cells that stay on the card (`CAND-953`) | **implemented** in `203a60727`, in a simpler form: with one sequence and no gap no table of cells is needed | the mask and the tables were written and sent for each round, and they grew with the context | done for whole batches | [BIB-495](BIB-495.md) |
| Drawn drafts for requests with a temperature (`CAND-954`) | -0.2 to +1.2% in a replay, +13% on code in another project with a related method | a drawn token is kept with the chance that both distributions share. The option `--spec-draft-sampling probabilistic` exists | tokens per round at temperature 1.0 with at least 20 seeds, no new build needed | [BIB-496](BIB-496.md) |
| The same random noise for drafter and target (`CAND-955`) | about 0 in the replay | the text of a seed stays as without a drafter | only if texts must repeat | [BIB-496](BIB-496.md) |
| Verification of the whole block (`CAND-979`) | +0.2 to +1.0% on top of drawn drafts, in a replay | a token that the target likes more than the drafter can make up for one before it | only after drawn drafts have shown a gain | [BIB-507](BIB-507.md) |

What was reached with short contexts, all measured:

| Step | ms per round on prose, code, math | tok/s |
|---|---|---|
| full drafts | 16.1, 16.4, 16.5 | 271.8 |
| path limit 0.25 | 13.3, 15.5, 16.4 | 277.5 |
| shared expert | 12.8, 14.9, 15.9 | 288.6 |
| delta net in one launch | 12.4, 14.6, 15.3 | 298.0 |
| one block selection, and recordings found by all nodes | 12.0, 14.0, 14.8 | 309.1 |
| graphs and samplers that stay | 11.4, 13.2, 14.0 | 326.8 |
| few graph shapes and a new attention kernel | 11.1, 13.0, 13.7 | 340.3 |
| hyper-connections in two launches, and the work for long contexts | 10.5, 12.2, 13.0 | 357.5 |
| experts chosen in the expert block, aligned weights, more threads | 10.2, 11.9, 12.6 | 366.0 |
| joined launches of the attention | 9.9, 11.6, 12.4 | 369.3 |

What the open ideas add up to behind 400,000 tokens (`DERIVED`). The speeds use the texts of the run with `fc780dbb6`:

| Step | ms per round on prose, code, math | tok/s |
|---|---|---|
| `fc780dbb6`, measured | 10.6, 12.3, 13.0 | 340.3 |
| no needless waits, 0.17 ms | 10.5, 12.1, 12.8 | 345 |
| drafter in Q4_K, 0.21 ms | 10.3, 11.9, 12.6 | 351 |
| the idle bus in front of the experts, 0.12 to 0.2 ms | 10.1, 11.7 to 11.8, 12.4 to 12.5 | 355 to 357 |
| the drafter: search and launches, 0.21 ms | 9.8 to 9.9, 11.5 to 11.6, 12.2 to 12.3 | 362 to 364 |
| next matrix loaded ahead, both pairs, 0.04 to 0.08 ms | 9.8 to 9.9, 11.4 to 11.5, 12.1 to 12.2 | 363 to 367 |
| the goal | 9.1, 10.4, 11.1 | 400 |

The ideas with a design end about 0.9 to 1.1 ms above the goal. With short contexts the same steps would lead to 395 to 400 tok/s. The rest behind 400,000 tokens has to come from the experts (0.6 to 1.1 ms above their bytes) and the hyper-connections (0.45 ms), from the gaps between about 640 launches (0.28 ms), from the smaller settings 9 to 11, or from a drafter that accepts more: 9 to 10% more tokens per round are worth as much as this rest.

## Ideas that were tried

Moved from the list above, with their result.

| Idea | State | Result | Links |
|---|---|---|---|
| Output heads in two stages, for the target (`CAND-927`) and the drafter (`CAND-928`) | helps, in use | 18.79 to 16.40 ms per round, 230 to 266 tok/s. The estimate was 16.6 ms and 266 | [BIB-486](BIB-486.md) |
| Recordings found by all nodes of a graph, graphs that stay with a memory plan of their own (`CAND-942`), and samplers that stay over the requests (`CAND-943`) | helps | together with one block selection 13.38 to 12.23 ms per round, 298.0 to 326.8 tok/s, with the same texts. The estimate for graphs that cost nothing was 0.4 to 0.6 ms | [BIB-491](BIB-491.md) |
| Few graph shapes, and an attention kernel that stops at the last cell in use (`CAND-949`) | helps | 12.22 to 11.91 ms, 327.3 to 340.3 tok/s, with other texts. The larger steps alone were 0.8% slower in the benchmark | [BIB-491](BIB-491.md) |
| No selection in the sparse attention while all blocks fit (`CAND-923`) | helps | 0.49 ms together with the new key for recordings. The estimate was 0.43 ms. With the old key it was 0.38 ms slower | [BIB-484](BIB-484.md), [PR #33873](https://github.com/ggml-org/llama.cpp/pull/33873) |
| Delta net in one launch (`CAND-947`) | helps | 0.41 ms. The estimate was 0.64 ms, because it had 8 rows in every round | [BIB-493](BIB-493.md), [BIB-487](BIB-487.md) |
| Other public drafters with blocks of 8 | none is better than version 9 | BE-DFlash2 -4.2%, omkardamame v3 -5.0%, winner 10 of the Prexon contest -0.7% speed (-1.9 to +0.5) | [BIB-475](BIB-475.md) |
| One synchronization for all outputs of a round | little left to gain | the host profile of 19:44 shows one long wait for the target, one for the drafter, and two short ones of 0.16 and 0.12 ms per round. So 0.3 ms at most | [PR #30196](https://github.com/ggml-org/llama.cpp/pull/30196), [BIB-491](BIB-491.md) |
| Hyper-connections in two launches (`CAND-948`) | helps | 0.60 ms less per round with short contexts, together with kernels for each number of tokens: 333.9 to 357.1 tok/s. The estimate for the launches alone was 0.3 to 0.4 ms | [BIB-493](BIB-493.md) |
| Tensors at multiples of 256 bytes (`CAND-934`), at least 1024 threads for a dense matrix, the experts chosen in the first launch of their block | helps | 0.31 ms less, 357.5 to 365.8 tok/s. The estimates were 0.11 ms for the alignment and 0.09 ms for the threads | [BIB-488](BIB-488.md), [BIB-495](BIB-495.md) |
| Matrices with the same inputs in one launch, all heads of an attention in one launch | helps | 0.26 ms less with short contexts and 0.34 ms behind 400,000 tokens. It contains "K and V in one launch", for which 0.07 ms had been estimated | [BIB-497](BIB-497.md) |
| Router in one launch with the choice of the experts, or in parts inside the hyper-connection | not worth it, on paper | the first form saves 0.7 us and adds 0.7 us for each layer. The second one saves at most 3.0 us and adds 2 to 4 us | [BIB-499](BIB-499.md) |
| Shared expert as one more expert in the launches of the other ones | helps | 0.5 to 0.6 ms less per round, 277.5 to 288.6 tok/s. The estimate was 0.56 ms | [BIB-493](BIB-493.md), [BIB-055](BIB-055.md) (`CAND-78`) |
| More kept graphs, 32 instead of 8 (`CAND-939`), alone | slower. In use together with the exact key of the recordings and the kept samplers | 13.76 to 14.06 ms per round, 288.6 to 279.3 tok/s, with equal texts. The estimate was +3.5%. No graph came back within a request, and 54 instead of 24 recordings had to be updated in 8 requests | [BIB-491](BIB-491.md) |
| Input of the delta net in one launch | done, helps | first the convolution window with its history: 0.14 ms less GPU time and 121 commands less. Then the whole delta net, see above | [BIB-481](BIB-481.md), [BIB-009](BIB-009.md) |
| Neighboring kernels with the same number of registers (`CAND-931`) | undecided, taken back | 256 registers in all kernels: 15.62 against 15.80 ms per round, with more noise than gain. It is in the list above for a second test | [BIB-488](BIB-488.md) |
| End of the draft where the probability of its path becomes too small (`CAND-932`) | helps, an option | +2.1% on the mean, +12% on prose, +2% on code, -2% on math. The estimate was +3 to +9%, without the cost of new graphs. With the round time of the newest build a replay gives +6 to +7%, and no other limit is more than 0.5% better than 0.25 | [BIB-489](BIB-489.md) |
| A limit for the draft that calibrates itself during the answer | no gain in a replay | 0 to +1.5% in the lower and +3.1 to +3.4% in the upper estimate, the fixed limit +2.0 and +3.3%. Requests of one kind hardly differ, and learning needs 20 to 40 rounds | [BIB-489](BIB-489.md) |
| A lower path limit in long contexts, where the fixed part of a round is longer | no gain in a replay | with the times at 400k no limit is more than 0.2% better than 0.25, for greedy and for sampled requests. Between 0.15 and 0.3 the speed changes by less than 1% | [BIB-496](BIB-496.md) |
| A second candidate as an additional row where its path is above the limit | +0.3% in a replay, not worth its work | most second candidates are kept less often than a row costs. Behind a fork the drafter is right in only 40, 52 and 60% of the cases | [BIB-496](BIB-496.md) |
| MTP with 2 or 3 tokens | slower on the mean | 203 and 221 against 272 tok/s. 9% faster on prose than full DFlash-2 drafts, 2 to 5% slower than drafts with the path limit | [BIB-489](BIB-489.md), [BIB-447](BIB-447.md), [BIB-450](BIB-450.md) |
| Threads beside the hyper-connections that only read the next weights ahead | no gain | 128 to 512 threads and 0.5 to 6 MB were never better than 0.5 to 1 MB of requests that nobody waits for | [BIB-499](BIB-499.md) |
| L2 prefetch of the next matrix as a launch of its own | refuted | `hc_down`: 4.6 us for the prefetch, 2.2 us saved. `ssm_out`: 15.7 us for the prefetch, 6.1 us saved | [BIB-490](BIB-490.md) |
| Transposed 2D block loads for dense weights | no gain | not faster than plain block loads | [BIB-478](BIB-478.md) |
| Matrices with about 512 threads get 1024 or the integer path back | helps, in use since `a29b47f16` | 11.8 instead of 20.8 us for 2048 x 2048 and 8 tokens. An older chain had shown no difference | [BIB-478](BIB-478.md), [BIB-488](BIB-488.md) |
| Larger prefetch of the code of a kernel | no effect shown. In the list above again for a test with less noise | 1, 16 and 256 KB: 16.03, 15.57 and 16.30 ms per round | [BIB-488](BIB-488.md) |
| Better path through the candidate lattice of DFlash-2 | no gain in a replay | the best rule gives 2.44, 5.14 and 6.68 tokens per round on prose, code and math, the greedy walk 2.45, 5.12 and 6.68. The most probable path loses 0.8 to 4.5% in a paper | [BIB-489](BIB-489.md), [BIB-474](BIB-474.md) |
| Draft length from a running mean of the accepted drafts, the first form of `CAND-921` | no gain in a replay | -9 to +3% speed. The path limit (`CAND-932`) took its place | [BIB-489](BIB-489.md), [BIB-483](BIB-483.md) |
| Draft vocabulary from a ranked list with 65536 tokens (`CAND-919`) | not needed | the two-stage head of the drafter scores all tokens | [BIB-482](BIB-482.md), [BIB-486](BIB-486.md) |
| Drafter file of the Prexon contest, version 9 | helps, in use | +2.44% tokens per round instead of the expected 5 to 15% | [BIB-475](BIB-475.md) |
| Prefetch the rows of the embedding table in every mode, load the table after both contexts exist | replaced | the CPU gathers the rows (commit `ec52573b2`) | [BIB-479](BIB-479.md) |
| Embedding table in host memory of SYCL, read by the GPU | dropped | stalls of up to 20 s, because the memory is not pinned | [BIB-479](BIB-479.md) |
| V2 adapter with the recorded graph off | V2 in use, graph off not measured with it | a launch in a chain costs 0.59 us with a graph and 1.5 to 1.8 us without one | [BIB-476](BIB-476.md) |
| Block keys of the sparse attention loaded 2 to 4 steps ahead | no gain | 0.3 to 1.5 us slower at 102,400 blocks | [BIB-495](BIB-495.md) |
| One persistent kernel for many operations | refuted | a barrier over all work-groups costs more than a launch: 2.49 us for each step against 1.01 us, measured again on 2026-12-25 | [BIB-476](BIB-476.md), [BIB-055](BIB-055.md) |
| Fewer launches in the grouped GEMM for the expert down projection | obsolete for Q4_K, Q5_K and Q6_K | the tiles replaced this path | [BIB-477](BIB-477.md), [BIB-452](BIB-452.md) |
| Dense launches with few rows, which use a small part of the card | obsolete | the same question as the row on 512 threads | [BIB-042](BIB-042.md), [BIB-478](BIB-478.md) |
| Dense products in FP32 without a launch for the quantization | no effect on the time, smaller error | alone the kernels for the large matrices reach 82 to 87% of the bandwidth, in the model 70 to 75% | [BIB-478](BIB-478.md) |
| Larger draft vocabulary from ranges of ids, or all tokens | helps | +7.4% and +8.4% speed | [BIB-482](BIB-482.md) |
| Bound of the output head from the upper 4 bits and the norms (`CAND-924`) | replaced by the two-stage head | it saves a quarter of the bytes for greedy requests and nothing for top-k | [BIB-484](BIB-484.md), [BIB-486](BIB-486.md) |

## Dropped without a test here

The evidence comes from others. The last column says what would bring the idea back.

| Idea | Why it was dropped | Reopen when | Links |
|---|---|---|---|
| DMTP: the MTP head gives the first token of the block | section above | a paired comparison shows a gain on English prose | [BIB-475](BIB-475.md) |
| Draft trees | in the list of open ideas since 2026-12-24 (`CAND-930`): Arcane gained about 4% with a tree in the same 8 rows. Trees with more rows stay dropped, because each row costs 0.746 ms. The recurrent state of each branch is no obstacle any more: several groups have exact kernels for trees with delta net layers | a row costs less than 0.4 ms, or a drafter trained for trees exists for this model | [BIB-475](BIB-475.md), [BIB-485](BIB-485.md), [BIB-487](BIB-487.md), [BIB-496](BIB-496.md), arXiv:2604.12989 |
| Restart of the drafter from rejected tokens (ReAnchor) | +15% tokens in the paper, but two thirds of it need a tree | a drafter with a tree is in use | [BIB-483](BIB-483.md) |
| Blocks longer than 8 with this drafter | in the list of open ideas since the evening of 2026-12-24 (`CAND-944` to `CAND-946`), first as a test without new code. A drafter that runs longer than its training loses 4 to 7% tokens in the paper | - | [BIB-492](BIB-492.md), [BIB-483](BIB-483.md) |
| Entropy coding of the weights | the codes are nearly random, 0.35 ms at most with a decoder that costs nothing | - | [BIB-484](BIB-484.md) |
| Fewer experts by skipping or replacing them (MoE-Spec, AcceptMoE, XShare) | not exact, against the rules of the project | the rules change | [BIB-484](BIB-484.md) |
