# Playbook: making a MoE model fast on a GPU backend

This is the path taken to speed up Qwen4-35B-A3B on an Intel Arc Pro B70 with the SYCL backend. It is written so that someone else can repeat it with another model or another GPU. Each step says what to do, how to check it, and what went wrong here.

Measured results with their files are in [bibliography/STATUS.md](bibliography/STATUS.md). This file repeats only the numbers that teach something. Literature and derivations are in the [bibliography](BIBLIOGRAPHY.md).

Last update: 2026-12-25.

## The recipe in short

1. Fix the goal: model file, context, prompts, quality limits, and the one number that counts.
2. Build a binary that you can identify, and store its fingerprint with every result.
3. Measure the noise: the same build against itself.
4. Set up the quality check before you change code. Its first part is a repeat test: the same build must give the same text for the same request.
5. Calculate the floor: the bytes that one round must read, divided by the bandwidth for reads. Measure that bandwidth and the cost of a launch on your card first.
6. Trace one round and split it into time when the GPU works and time when it waits.
7. If it waits, repair the host side first. If it works, take the kernels in the order of their total time.
8. Change one thing. Measure it in alternating sessions. Write the result into STATUS.md, also when it failed.
9. When the largest item is gone, start again at step 5.
10. Before anybody uses the build, run the [fixed steps before a release](#before-a-release): replayed graphs, and a conversation up to the full context.

## Speed trail

UD-Q4_K_XL on one Arc Pro B70, a server with `-c 409600`, the DFlash-2 drafter in Q8_0, one request at a time. The speed is the mean of prose, code and math. "Short" in the column of the context means a prompt of up to 8,135 characters, about 2,000 tokens, and an answer of up to 512 tokens, at temperature 0. The typical prompt is much shorter: the middle ones have 1,000 to 1,400 characters for prose, 370 to 720 for code and 73 for math. The run with 10 x 1 and a part of the run with 16 x 1 use prompts of up to 14,164 characters. **Since 2026-12-25, 11:00 the reference is a context of 400,000 tokens**, because that is where the model is used. These rows have the same questions behind a conversation of 400,000 tokens of source files. The column "before" has the older build of the same run. Compare only inside a row: the prompts changed between the runs, and the build with the expert tiles gave 231.7 tok/s with 4 prompts per category and 216.6 tok/s with 8.

| Date, time | Commit | What changed | tok/s | ms per round | Tokens per round | Context | Before: tok/s, ms per round | Prompts per category x blocks |
|---|---|---|---|---|---|---|---|---|
| 12-24 00:48 | `3703f5830` (`w09`) | the start. A part of the embedding table came from the disk. Prose and code only | 114.5 | 28.884 | 2.88 | short | - | 4 x 2 |
| 12-24 01:19 | same | the table is in memory (`-lzm off`) | 174.1 | 23.010 | 3.29 | short | 144.1, 28.65 with the table on the disk | 2 x 2, 384 tokens |
| 12-24 02:18 | not committed in this form | one top-k node for all rows, the table in host memory of SYCL, V2 adapter | 187.2 | 20.867 | 3.20 | short | 156.0, 27.033, with stalls | 4 x 3 |
| 12-24 05:27 | `7f07e4d7e` | fusions check that their inputs are still in memory. It repairs wrong results | 190.6 | 20.781 | 3.19 | short | 191.0, 20.726 | 4 x 2 |
| 12-24 06:04 | `ec52573b2` | the CPU gathers the rows of the embedding table | 196.3 | 20.206 | 3.19 | short | 190.8, 20.753 | 4 x 2 |
| 12-24 06:28 | drafter file | Prexon v9 | 187.6 | 20.177 | 3.20 | short | 184.3, 20.182 | 16 x 1 |
| 12-24 08:06 | `28e44a5e0` | experts in tiles | 231.7 | 17.401 | 3.28 | short | 195.4, 20.231 | 4 x 3 |
| 12-24 09:08 | `189a2584a` | dense kernel in FP32. A smaller error, not a shorter time | 216.7 | 17.477 | 3.17 | short | 216.6, 17.316 | 8 x 2 |
| 12-24 09:08 | same, `--spec-draft-vocab 0` | the drafter scores all tokens | 235.0 | 18.784 | 3.52 | short | 216.7, 17.477 | 8 x 2 |
| 12-24 15:17 | `15d5f9c1a` | output heads in two stages | 266.4 | 16.403 | 3.46 | short | 230.1, 18.786 | 8 x 2 |
| 12-24 17:34 | `8f065afb7`, `--spec-draft-p-path 0.25` | drafts end by the probability of their path | 277.5 | 14.260 | 3.36 | short | 271.8, 16.194 | 8 x 2 |
| 12-24 18:28 | `849ab9299` | shared expert in the launches of the other ones | 288.6 | 13.764 | 3.41 | short | 269.7, 14.402, with page faults | 8 x 2 |
| 12-24 19:10 | `8de14c456` | delta net in one launch | 297.9 | 13.379 | 3.39 | short | 286.7, 13.786 | 8 x 2 |
| 12-24 19:44 | `faaf21b98`, `040eb8359` | one block selection for all layers, recordings found by all nodes | 309.1 | 12.888 | 3.39 | short | 298.0, 13.375 | 8 x 2 |
| 12-24 19:44 | `ae1072d21`, `66b0ee4f6` | graphs and samplers that stay | 326.8 | 12.232 | 3.39 | short | 309.1, 12.888 | 8 x 2 |
| 12-24 20:23 | `cc9859578` | few graph shapes | 324.8 | 12.273 | 3.39 | short | 326.8, 12.228 | 8 x 2 |
| 12-24 20:56 | `7f65744da` | attention for up to 8 tokens | 340.3 | 11.909 | 3.43 | short | 327.3, 12.216 | 8 x 2 |
| 12-24 23:44 | `8e09d4470`, `bd70d5f36`, `c0278f8c2` | repairs of recorded graphs. Not measured alone with short contexts. The numbers are from the use by one person, temperature 1.0, 47 requests | 193.7 | 18.08 | 3.50 | 275k to 360k | - | - |
| 12-25 03:34 | `0ab2fd02c` to `60cc886fa` | lists of cells for each token, table of pooled keys, block selection in two launches. Made for long contexts, a step back for short ones | 329.4 | 12.105 | 3.39 | short | 339.6, 11.934 (`7f65744da`) | 8 x 2 |
| 12-25 05:06 | `1e3b6fe10`, `ee68f90b7` | attention of a few tokens split over all cores | 333.8 | 11.877 | 3.39 | short | 339.9, 11.923 (`7f65744da`) | 8 x 2 |
| 12-25 06:50 | `ee8ee409a`, `595cb02d8` | kernels for each number of tokens, hyper-connections in two launches | 357.1 | 11.278 | 3.42 | short | 333.9, 11.874 | 8 x 2 |
| 12-25 07:36 | `25cea6ce3`, `1c1fdf2f1`, `a29b47f16` | experts chosen in the first launch of the expert block, tensors aligned to 256 bytes, more threads for the dense matrices | 365.8 | 10.957 | 3.43 | short | 357.5, 11.269 | 8 x 2 |
| 12-25 08:14 | `c2ca5621e`, `88924b79e`, `fc780dbb6` in a first form | matrices with the same inputs in one launch, all heads of an attention in one launch | 369.3 | 10.694 | 3.36 | short | 366.0, 10.950 | 8 x 2 |
| 12-25 08:29 | the same build | 60 other requests | 378.9 | 10.919 | 3.63 | short | 369.6, 11.143 | 10 x 1 |
| 12-25 10:44 | `bd70d5f36`, the build of the service since 12-24 | reference behind a long context | 237.8 | 15.951 | 3.34 | 400,000 | - | 8 x 1 |
| 12-25 10:44 | `a29b47f16` | everything up to 07:36 | 324.0 | 11.678 | 3.21 | 400,000 | 237.8, 15.951 | 8 x 1 |
| 12-25 10:44 | `fc780dbb6` | the joined launches, and arguments with constant indices | 340.3 | 11.337 | 3.29 | 400,000 | 237.8, 15.951 and 324.0, 11.678 | 8 x 1 |

- Look at the ms per round first. The tokens per round move by 2% with the text alone: the last two builds have the same drafter and gave 3.43 and 3.36 in one run and 3.63 and 3.63 in the next one.
- The step back of 03:34 was seen only because an old build ran next to the new one. The gain for long contexts was large, and nobody expected a loss for short ones.
- A context of 400,000 tokens now costs 0.6 ms per round and 8% of the speed (11.337 against 10.694 ms). With the build of the evening of 2026-12-24 it was 4.0 ms (15.951 against 11.909). The build of the service needs 40.7% more time per round than the newest one, and reads the context at 1,955 to 1,993 tok/s instead of 2,023 to 2,033.
- By kind of text behind 400,000 tokens: prose 221.6, code 370.2 and math 429.1 tok/s with `fc780dbb6`, and 161.9, 253.3 and 298.2 with the build of the service.
- Not measured yet: a conversation that grows above 400,500 tokens or takes turns behind a long context, and `fc780dbb6` with short prompts. The rows of 08:14 and 08:29 used its launches without the last change of their arguments.

**With tools and temperature 1.0: the real use.** The table above has no tools and temperature 0. These numbers are the reference for a coding agent: 167 answers on 2026-12-25, tools in each request, temperature 1.0, build `fc780dbb6`, the drafter in Q4_K with its cache in Q8_0 (`MEASURED_LOCAL`, timing lines of the server):

| Context: median, range | Answers | Generated tokens | tok/s | ms per round | Tokens per round |
|---|---|---|---|---|---|
| 54k, 39k to 99k | 10 | 68,010 | 216.8 | 12.67 | 2.75 |
| 156k, 101k to 196k | 65 | 122,023 | 237.4 | 13.09 | 3.11 |
| 262k, 200k to 299k | 74 | 159,605 | 239.4 | 13.20 | 3.16 |
| 334k, 300k to 357k | 18 | 88,397 | 244.2 | 13.20 | 3.22 |
| 230k, 39k to 357k | 167 | 438,035 | **236.0** | 13.08 | 3.09 |

- The evening before, the same kind of use ran at 193.7 tok/s and 18.08 ms per round with 275k to 360k tokens (`bd70d5f36`). The benchmark with tools at temperature 0 gives 291.1 tok/s, 12.71 ms and 3.28 tokens per round behind 400,000 tokens. So most of the difference between the benchmark and the real use are fewer accepted tokens: at temperature 1.0 the target does not always take its best token.
- The length of the context does not show any more: 0.04 +- 0.04 ms per round for each 100,000 tokens in a fit (`DERIVED`).
- 13% of the waiting time is the reading of new text. 527,673 new tokens took 277 s, the median request has 456. Less than 100 new tokens run at 332 tok/s, 100 to 700 at 1,106, 700 to 7,000 at 1,626, and more at 2,157. In a stretch of short tool calls the reading takes longer than the answers: 26,343 tokens in 14.6 s against 1,414 tokens in 7.7 s. So the speed of short prompts counts as well.
- The requests of this table still paid for the full output head ([DEF-038](DEFECTS.md)). That is repaired now, the next table shows it. Take the numbers of the real use again.
- State at the pause (2026-12-25), build `7a236c3ae`: 342.3 tok/s and 10.764 ms per round with tools behind 400,000 tokens at temperature 0. In real use at temperature 1.0 a round takes 11.22 ms and brings 3.24 tokens, from 251 answers (`MEASURED_LOCAL`).

**With tools at temperature 0, behind 400,000 tokens.** 64 requests with 8 prompts per category, one run of each build right after the other, the drafter in Q4_K with its cache in Q8_0 (`MEASURED_LOCAL`, `20261225-174452-merged-tools-greedy.json`):

| Build | tok/s | ms per round | Prose | Code | Math | Tasks with tool calls |
|---|---|---|---|---|---|---|
| `fc780dbb6` | 290.2 | 12.551 | 194.3 | 329.7 | 346.7 | 298.7 |
| `59d81259c` | **340.6** | 10.809 | 220.0 | 385.1 | 416.7 | 339.2 |

- A round takes 14.7% less time (95% interval 14.4 to 15.3%). Between the two builds are the best tokens from the card also with a grammar (`5e3ef90fe`), the layers of the drafter in few launches (`0535995b2`), its pair scores in one op (`8e41d8d18`) and shorter waits of the host (`e1319816b`, `0aeaa6936`). Their single shares were not measured.

What a long context costs is measured with whole batches without a drafter (random tokens, median ms, table in memory). The old build is the one that was in use on 2026-12-24:

| Context | Build | 1 token | 2 tokens | 5 tokens | 8 tokens |
|---|---|---|---|---|---|
| 4k | old | 8.503 | 9.429 | 13.045 | 14.732 |
| 4k | `ee68f90b7` | 7.893 | 8.966 | 12.174 | 13.654 |
| 100k | old | 9.800 | 10.646 | 14.798 | 17.262 |
| 100k | `ee68f90b7` | 7.995 | 9.068 | 12.337 | 13.804 |
| 360k | old | 10.009 | 10.856 | 15.576 | 18.372 |
| 360k | `ee68f90b7` | 8.162 | 9.266 | 12.552 | 14.037 |

From 4k to 360k a batch of 8 became 3.64 ms longer with the old build and 0.38 ms with the new one. The table of all batch sizes is in [STATUS.md](bibliography/STATUS.md#batches-without-a-drafter).

## The path so far

| When | What was done | What came out of it |
|---|---|---|
| until 2026-12-22 | work on an integrated GPU (UHD 770) before the card was there: tests, spills, first traces on a slice of 4 layers | the number of kernel launches is a critical cost |
| 2026-12-22 | first runs on the B70 | a small dependent launch costs about 1.7 us, not the 5 to 7 us that were assumed |
| 2026-12-23 | fused and rewritten kernels (`c008`, then `w09`), DFlash-2 drafter, many research notes | plain decoding from 88 to 137 tok/s with UD-IQ4_XS. The speeds with the drafter were single runs, and several conclusions from them were wrong |
| 2026-12-24, 00:00 to 02:00 | benchmark with alternating sessions, trace of whole rounds, count of the distinct experts, count of the page faults | first reliable numbers: a mean of 174 tok/s for UD-Q4_K_XL with real prompts. A part of the time had been lost to the disk and to an old setting of the runtime |
| 2026-12-24, 02:00 to 06:30 | wrong results of fused kernels repaired, embedding rows gathered on the CPU, V2 adapter, another drafter file | 23.0 to 20.2 ms per round, no more stalls, 188 tok/s |
| 2026-12-24, 06:30 to 08:30 | benchmarks of the memory, of a launch and of one expert block alone; expert weights in tiles for the systolic array | 20.2 to 17.4 ms per round, 231.7 tok/s |
| 2026-12-24, 08:30 to 09:30 | dense matrices in FP32 without a launch for the quantization; larger draft vocabularies | the error of the verify batches fell by a third, the time did not change. A drafter that scores all tokens gives 11% more tokens per round for 1.3 ms: 235.0 tok/s with 8 prompts per category, where the build before gave 216.6 |
| 2026-12-24, afternoon | recall and certificate of a small copy of the output head; two timelines compared kernel by kernel | the head can be searched with a third of its bytes. The new dense kernel had made the drafter slower, and the dense kernels take longer in the model than alone |
| 2026-12-24, 14:30 to 17:30 | output heads in two stages; search for the reason why texts did not repeat; the suspected reasons for slow kernels tested one by one; replay of recorded drafts on the CPU | 18.8 to 16.4 ms per round, 266.4 tok/s. The texts did not repeat because of two faults, one of them with wrong values. Four suspected reasons explain little of the lost time. On prose most drafted tokens are wasted |
| 2026-12-24, 17:30 to 18:30 | both faults repaired, whole test series passed; drafts that end by the probability of their path, and MTP, in one run; replay with a time model fitted to that run | texts repeat with and without a drafter. 271.8 tok/s with full drafts, 277.5 with drafts that end early. More than half of that gain is lost, because graphs are built again whenever the length of the draft changes |
| 2026-12-24, 18:00 to 19:10 | shared expert moved into the launches of the other experts; 32 kept graphs instead of 8; new kernels for the delta net and the hyper-connections, measured alone; survey of longer drafts and of training a drafter | 0.5 to 0.6 ms less per round, as calculated, and 288.6 tok/s. The kept graphs made the rounds longer, because none of them could be used again and more recordings had to be updated |
| 2026-12-24, 19:10 to 21:10 | delta net in one launch; profile of the host thread; recordings of a graph found by all its nodes, one block selection for all sparse attention layers, graphs and samplers that stay over the requests; then few graph shapes, and an attention kernel that ignores empty cells | 13.8 to 11.9 ms per round and 340.3 tok/s. About half of it was work of the host, during which the card had nothing to do. No trace of the kernels had shown it |
| 2026-12-24, 22:30 to 23:50 | the build crashed in real use, and once the drafter was dead. Three defects of recorded graphs found and repaired, two new tests | one conversation up to 403,449 tokens without a fault. No operator test had seen any of the three ([BIB-494](bibliography/BIB-494.md)) |
| 2026-12-25, 00:00 to 05:10 | long contexts: a list of cells for each token, the pooled keys in a packed table, the block selection in two launches, the attention split over all cores | with 360k tokens a batch of 8 without a drafter takes 14.0 instead of 18.4 ms. Short contexts became 1.6% slower on the way, and the last step brought them back to 11.88 ms per round ([BIB-495](bibliography/BIB-495.md)) |
| 2026-12-25, 05:10 to 08:00 | small launches: hyper-connections in two launches in place of three, the choice of the experts moved into the expert block, tensors at multiples of 256 bytes, enough threads for each matrix | 11.87 to 10.95 ms per round, 333.9 to 366.0 tok/s with short contexts |
| 2026-12-25, 08:00 to 10:20 | time stamps inside of small launches; all matrices with the same inputs, and all heads of an attention, in one launch each | 10.95 to 10.69 ms per round, 369.3 tok/s with short contexts. A kernel that indexes its arguments at run time loses up to 2.5 us per launch ([rules](#7-rules-for-small-launches)) |
| 2026-12-25, 10:20 to 11:20 | benchmark behind a conversation of 400,000 tokens, whose state is saved once and restored in each session; whole test series for the joined launches, then their commits | 340.3 tok/s and 11.34 ms per round there, against 237.8 and 15.95 for the build of the evening before |

## 1. Goal and rules

The goal here is more than 400 tok/s in decode for UD-Q4_K_XL (24.7 GB) with a server that runs with `-c 409600`: one request at a time, the mean over prose, code and math prompts. UD-IQ4_XS (20.5 GB) is the control. Until 2026-12-25 it was measured with short prompts. Since then the reference is a context of 400,000 tokens, and a speed with short prompts is only a second number.

Rules that must not be traded for speed: native SYCL only, no weights with fewer bits, KV cache in Q8_0 or better, recurrent state in F32, no pruning of experts.

What does not count as progress:
- A projection. The entries hold many projections of 300 to 860 tok/s, and no run came close to one.
- Fewer registers, spills or launches, as long as no time goes with them.
- A gain on a small test only. One candidate was faster on a slice of 4 layers and 7.9% slower on all 40 layers ([BIB-058](bibliography/BIB-058.md)).
- A single run. The first run after a start can be far too slow: the same old build gave 184.5 tok/s in its first run and 258.8, 263.5 and 262.5 in the next three.
- A speed without the length of its context. The 340 tok/s of this work were first quoted without it, and that was a mistake: they belong to short prompts. A user with 275k to 360k tokens of context got 193.7 tok/s with the repaired build. Write both numbers next to each other ([STATUS.md](bibliography/STATUS.md#long-contexts)).

The opposite mistake is as easy. An old peak of 262 tok/s was called noise here, because a second run of the same configuration had given only 187.9. Four new runs of the old build showed that the peak is real and that the low value was the first, cold run. So repeat an old number before you reject it.

## 2. Setup and build

The tools are in `profiling/intel`, with their own [README](../profiling/intel/README.md). The build runs in a container that holds the compiler and the GPU runtime.

```sh
podman build -t localhost/llama-sycl-dev:latest -f profiling/intel/Containerfile profiling/intel
profiling/intel/run.sh env JOBS=8 profiling/intel/build.sh bmg   # ahead of time for the B70, into build-sycl-bmg
profiling/intel/run.sh env JOBS=8 profiling/intel/build.sh jit   # compiled by the driver at the first start, into build-sycl
```

- Use the ahead-of-time build for measurements. With the JIT build the first run also measures the compiler.
- All work goes into the branch `master` of the fork, since 2026-12-25. There are no long-lived side branches any more. A branch name in an older text tells where something happened then.
- `run.sh` mounts one fixed checkout (`REPO` in the script). Change it when you work in another worktree, or you build the wrong sources.
- Before a result that matters, rebuild and compare the time of the libraries with the time of the sources. Here six source files had been edited after the last link of the handed-over build, so none of its numbers belonged to that code. `spec_bench.py` stores the sha256 of the libraries with each result.
- Leave `SYCL_UR_USE_LEVEL_ZERO_V2` unset. The V2 adapter is the default for this card and 2 to 6% faster than V1.
- With `SYCL_CACHE_PERSISTENT=1`, oneAPI 2026.2 can crash while it reads its kernel cache ([intel/llvm #23200](https://github.com/intel/llvm/pull/23200)). `build-sycl-rt.sh` builds a runtime with the fix, and `SYCL_RT=local` uses it.

## 3. Measure

Speed is `tokens per round / time per round`. A better kernel changes only the time, a better drafter mainly the tokens. Report both, or you cannot tell what helped.

`profiling/intel/spec_bench.py` starts a server for each session and lets the variants take turns (A B B A).

```sh
source /opt/intel/oneapi/setvars.sh
profiling/intel/spec_bench.py fetch                     # prompts of SPEED-Bench, keep them out of the repository
profiling/intel/spec_bench.py real  -m TARGET.gguf -d DRAFTER.gguf --variant 'old bin=/a/bin' --variant 'new bin=/b/bin'
profiling/intel/spec_bench.py synth -m TARGET.gguf -d DRAFTER.gguf --variant 'on bin=/a/bin' --variant 'off bin=/a/bin GGML_SYCL_ENABLE_GRAPH=0'
```

- `real` uses prose, code and math prompts. It gives the number that counts.
- `real --context 400000` puts a conversation of 400,000 tokens of source files in front of each question. The first session reads it, which takes 200 s, and saves the state of the server (`--slot-save-path` and `/slots/0?action=save`, 5.4 GB for each thinking mode, in `profiling/intel/results/history`). Every later session restores the state in seconds. The state of a newer build could not be restored by the build of 2026-12-24. Such a build reads the whole context again in each session, and the script prints "cannot use".
- `synth` accepts a fixed number of drafted tokens, so every variant does the same rounds. Its text soon repeats itself and hits the same experts and the same rows of the embedding table. Use it to compare the runtime, not to state a speed.

Rules that came out of mistakes:
1. Run one session that you throw away. The first session was up to 30% slower than the following ones.
2. Compare the same build with itself first. Here the difference was 0.7%, so a claimed gain of 1% needs more sessions.
3. Compare variants block by block and give an interval, not only a mean.
4. Look for time that does not belong to the code: disk reads, clock, memory temperature, other programs. The next section shows a case that made each round 25% longer. The column `other cores` of the benchmark must be near 0. Here it was never below 1.46, because of a [driver loop](bibliography/STATUS.md#a-driver-loop-keeps-the-host-busy).
5. Say which prompts you used. Published lengths for the same kind of drafter are 5.4 to 5.8 tokens per round on GSM8K and 3.5 on the math prompts of SPEED-Bench.
6. Make sure that the test takes the path of a user. A logit bias, and `ignore_eos` is one, turns the short sampling path off and copies 7.9 MB of logits in each round. The tools of a coding agent do the same, because the server creates a grammar for them. All speeds of the benchmark up to 2026-12-25 were measured without tools. With them (`--tools`) the same 48 prompts behind 400,000 tokens ran at 291 instead of 346 tok/s, and with 5 verified rows a round took 14% longer ([DEF-038](DEFECTS.md)). The real use at temperature 1.0 gives 236 tok/s ([speed trail](#speed-trail)). So send what the real client sends: tools, temperature, thinking mode, and the length of its context.
7. When a run stalls, record the whole system and not only the program: clock and power of the card, major page faults, swap, kernel workers, other processes. Full clock with low power means that the GPU waits.

### Benchmarks of the card and of one kernel

`mem-bench.cpp` reads memory, `submit-bench.cpp` launches small kernels, `moe-bench.cpp` runs one expert block alone. They answer in seconds what a server run answers in minutes, but only if the test itself is right:

- Compare each result with physics. A rate above the bandwidth of the card is an error of the test.
- Use random data. The B70 compresses constant data and then "reads" more than 1 TB/s.
- Check the result, for example with a sum over all values. A load whose value does not matter costs nothing.
- Warm the clock first. An idle card needs about 100 ms of work to reach its full clock.
- Time a short kernel as a chain of launches in a recorded graph, as the model runs it. One launch alone also measures the start and the end of the queue.
- Before you rewrite a kernel, take it apart: without the loads of the inputs, with half of the arithmetic, with one multiplication. The difference shows the most that a rewrite can gain. For the largest dense matrix it was 10% ([BIB-478](bibliography/BIB-478.md)).
- Compare a chain with a chain, and the model with the model. The dense kernel alone was faster than the old kernel in the model, so 0.6 to 0.9 ms per round were expected. The model did not become faster at all. The same holds for timelines: a kernel in the timeline of the model has to be compared with the same kernel alone in a timeline. Done like this, the dense kernels lose 0.28 ms per round in the model, and not the 0.59 ms of the first comparison ([BIB-488](bibliography/BIB-488.md)).
- Give the chain the conditions of the model, one at a time: the number of registers per thread of the kernel before, the alignment of the weights, inputs that have left the L2 cache, and as much memory as the model has. Each of them changed a launch by 1 to 16 us. Then confirm the effect in the model. For the largest one in the chain, the number of registers, the first test in the model had more noise than gain ([BIB-488](bibliography/BIB-488.md)). Calculate the expected gain before such a test, and repeat it until the noise is smaller than that.
- After a change compare two timelines kernel by kernel, with the drafter. The sum hid that the target had gained 0.16 ms and the drafter had lost 0.20 ms.
- Compare whole rounds only if both runs wrote the same text. Otherwise compare only the kernels that you changed. One comparison showed 1.0 ms less for each round, but 0.84 ms of it came from expert kernels that nobody had touched: another text needs another number of experts ([STATUS.md](bibliography/STATUS.md#where-the-time-of-a-round-goes)).
- Before you compare two timelines, compare the clock and the page faults of the two runs. One of them had run at 2620 instead of 2800 MHz.
- Measure a barrier before you design around it. The plan of one large kernel that synchronizes itself ended with this test: a barrier costs more than a launch ([BIB-476](bibliography/BIB-476.md)).

### Check that the model is in memory

Qwen4 has an embedding table of 10.7 GiB that does not fit on the card. Each token reads 16 rows at random places. When the table is not in memory, the GPU waits for the disk.

```sh
P=$(pgrep -f bin/llama-server | head -1)
awk '{print $12}' /proc/$P/stat    # major page faults so far: read it before and after a request
```

The count must not grow during decode. This table failed in five ways before it was right, and each way teaches something:

1. A mapped file. The kernel dropped its pages while the model was loaded, although memory was free. The first repair loaded the table early and turned off the batched prefetch. Nobody counted the faults afterwards, so nobody saw that most pages were gone again: 64 to 86 disk reads per round, 28.7 instead of 23.0 ms. The lost time was then explained with slow kernels. Check a fix by the condition that it should establish, here zero faults, and not only by one speed.
2. `-lzm off` with the old code. The kernel swapped out parts of the server itself.
3. Host memory of SYCL that the GPU reads. It is called pinned in many texts, but the xe driver does not pin it. The kernel moved the whole table to the swap space, and the GPU waited up to 20 s for it ([BIB-479](bibliography/BIB-479.md)).
4. The mapped file locked with `mlock`. On this machine half of its pages had left the memory after 3 hours. Memory of the process itself (anonymous memory) stays when it is locked. So a service for this model needs `--load-mode mlock` together with `-lzm off`, and a limit for locked memory above the size of the table.
5. `--load-mode mlock` without `--no-host`. The loader then puts the table into the host buffer of the card, which is memory of the driver again (see 3), and `mlock` reports success without locking anything. Prompts were read with 370 to 1,316 instead of about 2,400 tok/s, and all answers were right ([DEF-039](DEFECTS.md)).

**Rule for the service:** start it with `--load-mode mlock --no-host -lzm off`. It counts as ready only after two checks, at each start:

```sh
grep VmLck /proc/$P/status         # 10.73 GiB (11250256 kB), not 0
```

Then read a prompt of at least 70,000 tokens and look at its speed. It must be above 2,000 tok/s, with a good start it was 2,376. A short prompt proves nothing: the wrong setting passed a test with 25 right answers and prompts up to 60,776 tokens, and the 1,093 to 1,316 tok/s in its log were seen but not questioned.

What works: the CPU copies the few rows of a batch (9 KB for 8 tokens) into an input tensor, and the table stays in the memory of the process. Test it with pressure: run the benchmark while another program takes most of the free memory. The time per round went from 38.8 to 21.0 ms in this test and from 20.75 to 20.21 ms without pressure. A table that had left the memory cost 3.5 ms per round again on 2026-12-25: 18.5 instead of 15.0 ms.

A count of zero is not a proof when the program prefetches the rows, because a page that is still being read counts as a minor fault. The ledger of the CUDA work already had the rule "always pass `-lzm off` for this model" ([DEF-013](defects/DEF-013.md)), and it was not carried over to the B70.

The faults can come back without a change of the code. In the afternoon of the same day one run had 57,000 of them, because the host was short of memory, and single requests took 20 to 28 ms per round instead of 16. The result held only because the benchmark takes the faster of two runs of a request. So look at the column `faults` of `spec_bench.py` in every run.

## 4. Quality

"Lossless" is a result of a measurement. Speculative decoding keeps the output of the target model only if a token gets the same logits in every batch size, and that does not hold here: the text at temperature 0 changes with the draft length.

Keep two questions apart:
- Does the code add an error? Compare with the same quantized weights in FP32. That is the test for every new kernel.
- Does a weight format lose quality? Compare with the original model in full precision. That file is not on the machine.

For the first question, convert the quantized file to FP32 without changing a value, calculate the logits with the CPU backend, and compare each build with them ([BIB-480](bibliography/BIB-480.md)). This reference is stable: another batch size or an F16 KV cache on the CPU gives a divergence of 0.000000. It needs a file of 153 GB, but only once.

Do not take the quantized file on the CPU backend as the reference. That path rounds the activations to 8 bits and has a larger error (0.026) than the GPU (0.010). A GPU run with `GGML_SYCL_DYNAMIC_PRECISION=F32` is no reference either (0.015): the switch turns the FP16 paths of the systolic array off, and what is left is less exact.

Two things that others learned about this model:
- It amplifies every small change. With BF16 weights, a KV cache in int8 alone gives a mean divergence of 0.137, but a median of 0.003 ([651762 positions](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2)). So compare the median, the 99th percentile and the agreement of the best token, and measure a control with a harmless change next to it.
- Speculation without any loss needs kernels in which the result of a row does not depend on the number of rows. Two engines reach this by dividing the sum only along the input dimension, in the same order for 1 and for 8 rows ([Radiance, `gemm_mxfp4a8_gemv`](https://codeberg.org/StillDeadcode/radiance/src/branch/main/libr4d/README.md), [basalt](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md)). basalt states that its greedy text is then bitwise the same with and without a drafter. The kernels of this branch do not have the property. The expert tiles add integers without an error, but the last sum over the blocks of a row is rounded, and that depends on the place of the row in the batch ([BIB-477](bibliography/BIB-477.md)). An earlier version of this file said the opposite, because nobody had tested it.

Order of the checks:
1. Repeat the same greedy request several times, in one server and in a new one, with prompts of several lengths, and with `-ub 8` and `-ub 512`. All texts must be equal. The server cuts a chat prompt at its checkpoints (51 tokens ran as 13, 34 and 4), so each length takes other kernels. oneMKL needs `MKL_CBWR=AUTO` to repeat a matrix product exactly, which is [documented](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/conditional-numerical-reproducibility-control.html), and the BF16 product of oneDNN is not exact from run to run either ([#33941](https://github.com/ggml-org/llama.cpp/issues/33941)).
2. Operators and architectures against the CPU backend: `profiling/intel/run.sh profiling/intel/validate.sh ops` and `archs`.
3. Kullback-Leibler divergence over the full vocabulary against the logits of the FP32 file, once with batches of 512 and once with batches of 8. Speculative decoding verifies in batches of 8, and these take other kernels:

```sh
llama-perplexity -m TARGET-as-F32.gguf -f TEXT -c 512 --chunks 16 --save-all-logits ref.kld      # CPU backend, once
llama-perplexity -m TARGET.gguf -c 512 --chunks 16 -b 512 -ub 512 --kl-divergence --kl-divergence-base ref.kld
llama-perplexity -m TARGET.gguf -c 512 --chunks 16 -b 8 -ub 8 --kl-divergence --kl-divergence-base ref.kld
```

4. The random errors: `test-llama-archs` with a fixed seed, many times, with both Level Zero adapters. The V1 adapter shows races more often.
5. A long context: hide facts in about 400000 tokens and ask for them through `llama-server`. `profiling/intel/long_context.py` does this, see [before a release](#before-a-release).
6. The tokens that the server generates, judged again. Let it work as in real use: a coding agent with tools, thinking, the drafter, a temperature, sessions in turns, cancelled requests. Then read each conversation again from the start in batches of 512, without drafts, and compare each generated token with the distribution that this pass gives: the mean of -ln q(token) must equal the mean entropy. The formula is in section 4 of [BIB-504](bibliography/BIB-504.md). The programs are `agent_sessions.py`, `rescore.cpp` and `rescore_report.py` in `profiling/intel/`. This needs no reference file and no second build. It shows a wrong state behind an added, taken back or restored context, a row of another position, and a drafter that changes the text. It does not show a fault that both passes share, so it does not replace step 3.

The file with the saved logits takes 3.8 GiB for 4 chunks of 4096 tokens. `llama-perplexity -c 409600` would need about 379 GiB of host memory, so test the long context through the server.

State on 2026-12-24, mean divergence with 16 chunks of 512 tokens (error of the mean 0.0004 to 0.0006):

| Build | Batch of 8 | Batch of 512 |
|---|---|---|
| before the expert tiles | 0.0160 | 0.0102 |
| with the expert tiles, commit `22b6a92ac` | 0.0164 | 0.0104 |
| with the dense kernel in FP32, commit `189a2584a` | 0.0105 | 0.0094 |
| commit `15d5f9c1a`, with the repaired window of the convolution | 0.0105 | 0.0093 |
| with the kernels of the evening, commit `7f65744da` | 0.0088 | 0.0101 |
| `fc780dbb6` and `59d81259c`, equal in every digit, 2026-12-25 | 0.0070 | 0.0108 |

These values do not test the sparse attention. It keeps 512 blocks of 4 cells for each token, so up to 2048 tokens of context it takes every block. The first value with a longer context is 0.008723 (same best token 95.92%) for a context of 4096, 2 chunks and batches of 512. With `59d81259c` it is 0.008072 (96.24%), and 0.006714 (96.48%) in batches of 8. `llama-perplexity` scores only the second half of a context, so there up to half of the blocks were left out. Not proven yet: contexts far above that, and real texts of the server judged by the FP32 file.

So the tiles gave speed without a larger error, and the dense kernel lowers the error of the verify batches at the same speed. Such a change is worth keeping too, but call it a gain in quality. Step 1 failed from the expert tiles on and passes again since `7f8a44658`, with and without the drafter. The kernels that were joined in the evening did not make the verify batches worse.

The test must take the path that the server takes. With a drafter, tokens stay pending and are replayed into the recurrent state by the next batch, and then other kernels run, such as the joined one of the delta net. `llama-perplexity` does this only if `n_rs_seq` is set, for example by a small library that is loaded in front of it. On this path, in batches of 8, the error fell from 0.0184 for the code before this work to 0.0102 for commit `15d5f9c1a`, 0.0085 with the kernels of the evening and 0.0061 for `59d81259c`. Step 4: `test-llama-archs` passed 12 times with each adapter (commit `7f07e4d7e`, before the tiles). Step 5 is done: one conversation up to 403,449 tokens, 91 of 91 answers right. Step 6: 16,335 tokens of `fc780dbb6` behind contexts of up to 57,402 tokens, z = +0.8, and no token far outside of the allowed set. Longer contexts are still open. About 3% of the positions still have another best token than the reference, so do not write "KL = 0" or "lossless" about the output.

What step 1 taught here:
- The benchmark had printed lines like "same text in 5 of 48 requests" for hours before anybody asked why. A comparison of two builds says nothing about the text as long as one build does not agree with itself.
- One of the two faults gave wrong values: a state was overwritten while another thread could still read it. All operator tests passed with it, also when they were made to provoke it. Only the model showed it.
- Equal texts count only for the path that they took. The builds before the tiles already contained this fault, and all of their 1034 pairs of texts were equal. But each of these runs had a drafter, and then the faulty kernel does not run. So repeat the test with and without a drafter.
- Compare batches of 8 with batches of 512 first. It took one test to see that only long batches were affected ([BIB-481](bibliography/BIB-481.md)).

### Before a release

Test the state that builds up, not only operators: sizes that grow, layouts that change, freed memory, cancelled requests, conversations in turns. Three defects of recorded graphs passed every operator test on 2026-12-24, and two of them hit a user: one crashed the server, the other one stopped the drafter without a message. `test-backend-ops` computes each graph once, and a recording starts at the third run, so a series with `GGML_SYCL_ENABLE_GRAPH=1` never replays anything. The server tests had used at most 11k tokens, no cancelled request and no second conversation ([BIB-494](bibliography/BIB-494.md)).

Two steps are fixed now, in addition to the five above:

1. `tests/test-graph-replay` computes graphs until they are recorded, then changes what a graph does not show. 91 cases, 10 s. On the build before the repair 20 of 92 failed. A new kernel that takes memory outside of tensors, or a new layout of weights, needs a new case.
2. `profiling/intel/long_context.py` grows a real conversation with source files up to the full context:

```sh
python3 -B profiling/intel/long_context.py --bin build/bin -m TARGET.gguf -d DRAFTER.gguf \
    --text 'src/*.cpp' 'common/*.cpp' --steps 20000:300 900 40@2.5 b/12000 a/700+b/700 --until 400000
```

- A step is `[SESSION/]NEW[:GENERATED][@SECONDS]`: a request with `NEW` more tokens and an answer of `GENERATED` tokens. With `@SECONDS` the client closes the connection after that time, in the middle of the prompt or of the answer. Steps joined with `+` run at the same time. `--until N` repeats the steps until a conversation has `N` tokens.
- Each part of the text hides a build number, and each question asks for one of them. The test fails on a crash, a hang, a fault of the GPU in the kernel log, a wrong answer or a dead drafter.
- Run it once with one conversation up to the full context, once with two or three conversations in turns and at the same time, and once with the sampling settings of the service.
- Results of the repaired build: 109 requests up to 403,449 tokens, 18 of them cancelled, 91 of 91 answers right. In turns at temperature 1.0: 163 of 163 right. In two other runs 4 of 41 answers were wrong at first, two of them because the question asked for a "release code" and the model refused to give one. So read each wrong answer before you blame a kernel.

State of the steps for the builds of 2026-12-25:

| Step | `595cb02d8` | `a29b47f16` | `fc780dbb6` |
|---|---|---|---|
| operator tests | 26767 of 26767 | 26795 of 26795 | 26886 of 26886 |
| `test-llama-archs`, two runs with each adapter, one with recorded graphs | no failure | no failure | no failure |
| sampler test | passed | passed | passed |
| `test-graph-replay`, `test-kpool`, `test-llama-context` with two models | - | - | passed |
| 48 requests behind 400,000 tokens of context | - | done | done |
| divergence from the FP32 file | open | open | done, 0.0061 on the path of the server |
| generated tokens judged again | open | open | passed up to 57,402 tokens of context |
| `long_context.py`: a growing conversation above 400,000 tokens, turns, cancelled requests | open | open | open |
| test of the server after cancelled and parallel requests, `test-backend-ops` with repeated graphs | open | open | open |

A dash means that no log shows the step. So none of these builds has passed all steps. The operator tests grow with the code, so their numbers differ.

## 5. Find the bottleneck

### The floor

One round must read all dense weights once and each expert that at least one token uses:

`bytes = dense + layers x distinct experts per layer x bytes per expert`

The sizes are in the header of the GGUF file. The number of distinct experts has to be counted, because neighboring tokens share experts. A callback on the tensors `ffn_moe_topk-<layer>` gives the ids. Mean over the 40 layers, on answers of the model:

| Tokens in the batch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| prose | 8.0 | 12.5 | 16.2 | 19.4 | 22.4 | 25.0 | 27.5 | 29.9 |
| code | 8.0 | 13.1 | 17.4 | 21.2 | 24.7 | 28.1 | 30.9 | 32.5 |

Independent routing would give 57.4 for 8 tokens, and a formula in the older entries gave 43.6. Both are too high, so count.

| Target | Dense | Per expert and layer | 8 tokens | Floor at 595 GB/s |
|---|---|---|---|---|
| UD-IQ4_XS | 2.11 GB | 1.62 MiB | 4.2 GB | 7.1 ms |
| UD-Q4_K_XL | 2.44 GB | 1.99 MiB | 5.0 GB | 8.4 ms |

595 GB/s is the measured rate for reads of random data on the B70, 98% of the nominal bandwidth. The older floors used 510 GB/s, which is the rate of a copy (half reads, half writes), and were 17% too high.

The drafter adds 0.34 GB with a vocabulary of 32768 tokens and 0.70 GB with all tokens, and the recurrent states 0.13 GB. So a round of UD-Q4_K_XL can not be shorter than 9.3 to 9.9 ms. Two output heads that read a small copy first bring this to 8.9 ms ([BIB-486](bibliography/BIB-486.md)). The floor tells you when to stop working on kernels, and whether the goal is possible at all. With all draft tokens a round yields 2.4 tokens on prose, 4.9 on code and 6.0 on math. With these lengths 400 tok/s need rounds of 10.9 ms, and perfect kernels would end near 490 tok/s. So the goal is not beyond physics, but it needs 82% of the bandwidth for reads.

Launches have a floor too. A launch that reads memory costs 1.1 to 1.3 us more than its reads, and a round had more than 1000 of them on 2026-12-24. Since 2026-12-25 a pass of the target has 660 commands, and 519 with the joined launches of the attention. So estimate a kernel as `bytes / 595 GB/s + 1.2 us`. What a real kernel takes above this estimate is arithmetic or a stall. The table shows the largest share of the bandwidth that one launch can reach (`DERIVED`):

| Bytes of a launch | 0.5 MiB | 2 MiB | 8 MiB | 17 MiB |
|---|---|---|---|---|
| share | 42% | 75% | 92% | 96% |

Then ask how close to the floor others get. A round has a part that reads weights and a fixed part for small kernels, launches and waits:

$$T = \frac{B}{\eta W} + T_0$$

| Symbol | Meaning | Unit |
|---|---|---|
| $T$ | time of a round | s |
| $B$ | bytes read in a round by target and drafter | GB |
| $W$ | nominal bandwidth of the card | GB/s |
| $\eta$ | share of the bandwidth that the large kernels reach | - |
| $T_0$ | time that does not depend on the bytes | s |

Two published runs of the engine basalt with this model, a DFlash-2 drafter of the same layout and blocks of 8 give both unknowns: 6.5 ms per round on an RTX 5090 with 1792 GB/s ([changelog](https://github.com/jesdga95/basalt/blob/main/docs/changelog/0.7.1.md)) and 29.8 ms on a DGX Spark with 273 GB/s ([report](https://github.com/momokokong/Qwen4-35B-A3B-Dflash2-TC-v1)). With 24 to 32 distinct experts per layer the result is $\eta$ = 0.71 to 0.77 and $T_0$ = 2.0 to 2.8 ms. The rows below the measured ones use the texts and the drafts of the run with 266.4 tok/s, and 5.3 GB per round (`DERIVED`):

| State | ms per round | tok/s |
|---|---|---|
| `w09`, 01:20, other prompts | 23.0 | 174, measured |
| expert tiles, 32768 draft tokens | 17.3 | 217, measured |
| dense kernel, all draft tokens | 18.8 | 230 and 235, measured in two runs |
| the same with output heads in two stages | 16.4 | 266, measured |
| the same in the evening, with the convolution window in one launch | 16.2 | 272, measured |
| the same with drafts that end early | 13.3, 15.5 and 16.4 on prose, code and math | 277, measured |
| the same with the shared expert in the tiles | 12.8, 14.9 and 15.9 | 289, measured |
| the same with the delta net in one launch | 12.4, 14.6 and 15.3 | 298, measured |
| the same with one block selection, and graphs that stay | 11.4, 13.2 and 14.0 | 327, measured |
| the same with few graph shapes and a new attention kernel | 11.1, 13.0 and 13.7 | 340, measured |
| the same with the hyper-connections in two launches | 10.5, 12.2 and 13.0 | 357, measured |
| the same with the experts chosen in the expert block, aligned weights and more threads | 10.2, 11.9 and 12.6 | 366, measured |
| the same with the joined launches of the attention | 9.9, 11.6 and 12.4 | 369, measured |
| the same behind 400,000 tokens of context | 10.6, 12.3 and 13.0 | 340, measured |
| kernels as good as in basalt, Strata or Arcane, full drafts | 13.9 to 14.5 | 301 to 314 |
| the same, drafts that end early | 10.6 to 11.5, 12.3 to 13.3 and 13.0 to 14.1 | 325 to 352 |
| floor, full drafts | 8.9 | 491 |
| floor, drafts that end early | 7.0, 8.1 and 8.6 | 533 |

A second engine gives nearly the same answer. Strata, which is also written in SYCL, spends 10.45 ms on a round with 5 verified tokens of UD-IQ4_XS on the same Arc Pro B70 ([BIB-485](bibliography/BIB-485.md)). That is 64% of the bandwidth for reads. The third one, Arcane, runs the same UD-Q4_K_XL file on the same card and publishes its rounds and rows: 15.0 ms with 7.1 verified tokens, which is 61% ([BIB-487](bibliography/BIB-487.md)). Three teams end at 61 to 66%.

On the evening of 2026-12-24 the build here used 62 to 63% and had reached this range. Commit `a29b47f16` uses 68 to 69%, and with the joined launches it is 70% (`DERIVED`, short contexts). 400 tok/s need 75 to 76%, or 8 to 9% more tokens per round at the present times. Behind 400,000 tokens of context they need rounds of 9.1, 10.4 and 11.1 ms on prose, code and math, 1.7 ms less than now, or 18% more tokens per round (`DERIVED` with the texts of the run of 10:44). The fairest published comparison is Arcane with 277.9 tok/s for UD-Q4_K_XL, the mean of three short prompts for code, math and prose. The highest published results with a stated prompt on cards of this class are 299.9 tok/s (Strata, UD-IQ4_XS, long prompts about a program) and 272 tok/s on a Radeon AI PRO R9700 with 640 GB/s ([STATUS.md](bibliography/STATUS.md#measured-by-others-on-this-model)). A release note of Strata also names a peak of 324.3 tok/s, without the text. A goal of 400 tok/s for one request is beyond everything published for such a card. That should be said at the start.

The expert tiles show that a kernel can do better than those engines: one expert block alone reaches 85 to 91% of the bandwidth. When a round took 16.4 ms, the experts took 4.0 to 5.5 ms of it, depending on the text. The other 11 to 12 ms belonged to 2.7 GB that could be read in 4.5 ms. So the experts, which had been the largest item for two days, were the best part by then, and the time was in the dense matrices, the many small launches and the waits. The gains after that came from there. [STATUS.md](bibliography/STATUS.md#where-the-time-of-a-round-goes) lists each part with the time that its bytes alone would need. That table shows what a better kernel can still gain.

Before the tiles the plain path showed where to look. Without a drafter, UD-IQ4_XS reads its weights at 59% of the nominal bandwidth, all waits included (7.4 ms per token in older single runs), and basalt reaches 55% on the RTX 5090. In a round of 8 tokens the same backend fell to 34%, and basalt to 37 to 42%. The loss was in the path for several tokens, not in the card.

### Work or wait

`profiling/intel/kernel-trace.cpp` writes the start and the end of every kernel and copy to a file, and `kernel-trace.py` sums them up per round.

```sh
KERNEL_TRACE=out.tsv LD_PRELOAD=$PWD/kernel-trace.so llama-server ...
profiling/intel/kernel-trace.py out.tsv --marker delta_net --per-round 30
```

- The times of the kernels are right. Three dense kernels alone took 52.0, 19.0 and 8.5 us with tracing and 53.0, 19.7 and 9.3 us in a recorded graph without it. The gaps are not right, because tracing adds about 9.7 us to each launch: a round of 21 ms became 68 ms. So take the round time from a run without tracing: `waiting = round without tracing - busy time of the trace`.
- A timeline cannot show what a launch does to the next one, for example by a change of the number of registers, because every traced launch starts after a pause of 3 us or more. Use a chain for such effects.
- The marker is a regular expression for a kernel that runs a fixed number of times per round. This model has 30 gated delta net layers. The name of a kernel can change with a fusion: this one was `launch_gated_delta_net_esimd` and is `launch_delta_net` with a drafter now, so old commands with `gated_delta_net` find nothing in new timelines.
- The busy counter of the driver (`drm-cycles-ccs`) stays near 97% whatever happens, because the driver keeps the engine active. It cannot show waiting time.

`profiling/intel/host-profile.cpp` shows the other half: what the host does while the card waits. It takes the call stack of the thread that calls the model every 0.25 ms, and `host-profile.py` turns the samples into a tree of calls with the time per round. It needs no rights, unlike `perf`.

```sh
g++ -std=c++17 -shared -fPIC -O2 host-profile.cpp -I../../src -I../../include -I../../ggml/include -o host-profile.so   # in profiling/intel
HOST_PROFILE=out.txt LD_PRELOAD=$PWD/host-profile.so llama-server ...
profiling/intel/host-profile.py out.txt --find 'synchronize|graph_compute|alloc_graph'
profiling/intel/host-profile.py new.txt --other out.txt      # the functions with the largest difference
```

- Profile the host with the same care as the kernels. Here it found 1.55 ms per round for building, splitting, planning and recording graphs, after two days of work on kernels. With graphs and recordings that stay it is 0.27 ms ([BIB-491](bibliography/BIB-491.md)).
- The time in `synchronize` is the wait for the card. Everything beside it is time in which the card has no work, unless the calls overlap with it.
- The start of a request is in the tree too: the copy of the recurrent state to the host, the first token, short batches of the prompt. Divide such a line by the number of requests, not by the rounds. A line of 163 us per round looked like the largest useless wait at first. It came from 8 batches of 8.5 to 17 ms, the last ones of the 8 prompts, and no other batch had it ([BIB-500](bibliography/BIB-500.md)). So look at how a wait is spread over the batches before you repair it.
- Then list every place where the host waits for the card, with file and line, and ask for each what it waits for. Here two of nine are needed in each round. The sampler, for example, waited for a pass of the drafter that it does not use, because all contexts share one queue ([BIB-500](bibliography/BIB-500.md)).

A third table shows what a launch could do for the next one. Write down for each launch of a layer its time with the gap, and the time in which the memory bus delivers its bytes. The difference is the time in which the bus is idle. Then ask which bytes of the following launches are already known at that moment. For the three small launches in front of the experts the table shows 8.6 idle microseconds in 13.3, enough for 5 MB ([BIB-499](bibliography/BIB-499.md)). Take this as a limit and not as a forecast. In the one launch where it was tried only 0.3 to 0.85 of 2.7 idle microseconds could be used, and neither more bytes nor extra threads changed that. Use this table next to the list of the launches that can be joined. A join saves the gap and the start, about 0.7 us for each launch that goes away, but only if the new launch needs no wait between its groups.

One round of UD-IQ4_XS, 20.9 ms, of which 17.5 ms are busy, in 1657 commands:

| Part | ms | Launches |
|---|---|---|
| expert gate and up projections | 3.36 | 40 |
| dense matrices in Q8_0, 8 columns | 2.36 | 195 |
| expert down projection | 2.11 | 40 |
| output heads of target and drafter | 1.47 | 2 |
| attention projection in Q5_K | 1.11 | 30 |
| hyper-connections before each block | 1.06 | 79 |
| gated delta net | 0.70 | 30 |
| copies to the host | 0.64 | 5 |
| quantization of activations | 0.47 | 316 |
| table of distinct experts | 0.37 | 40 |

### Compare two quantizations of one model

The same graph with two weight formats shows which format lacks a fast path. It needs one precaution, learned here: UD-Q4_K_XL was 8 ms per round slower than UD-IQ4_XS, and the first explanation was slow kernels for Q5_K and Q6_K. The trace showed 20.0 against 17.5 ms of busy time, so only 2.5 ms came from the kernels. The rest was waiting, mostly for the embedding table on the disk. Look at the waiting time before you blame a kernel.

### Order of repair

1. Waiting time on the host: disk reads, synchronizations, graphs that are built again. Read the line "graphs reused" in the server log and compare it with the number of rounds before you blame a kernel. A draft of changing length made 10 to 20% of the rounds build a graph again, at about 3 ms each, and that took more than half of its gain. But find out what exactly is slow before you keep more graphs. Four things had to be right together: a recording is found by all nodes of the graph, a new graph of the same shape gets the same addresses, graphs and samplers survive a request, and the graphs have few different shapes. The first attempt had only a part of the third one and made the rounds longer. All four together save more than 1 ms per round ([BIB-491](bibliography/BIB-491.md)).
2. Launches: a kernel that depends on the one before costs 1.1 to 1.3 us on the B70 in a recorded graph beside its reads, and 1.5 to 2.1 us without a graph. The smallest launch takes 0.68 us, and the [rules for small launches](#7-rules-for-small-launches) say what makes it longer. If the number of registers per thread changes from one kernel to the next, add 0.75 us in a chain ([BIB-476](bibliography/BIB-476.md)). Whether the same number for all kernels helps the model is not decided: small kernels lose with 256 registers, and the first test had too much noise ([BIB-488](bibliography/BIB-488.md)).
3. Bytes that are read twice, for example an expert once per token instead of once per batch.
4. The efficiency of the large kernels.

## 6. Speculative decoding

A round drafts up to 7 tokens, verifies 8 positions in one batch, and keeps the accepted prefix and one more token.

- Give the drafter the features that it was trained on. This drafter needs the input of the attention block of five target layers. A GGUF without the key `dflash.target_feature_tap = attn_input` still runs, but it gave 1.65 instead of 5.28 tokens per round on a GSM8K prompt. Convert it with `convert_hf_to_gguf.py --target-model-dir <target>` and check the key. `--override-kv` does not repair an old file. Public GGUF files can lack the key too, for example the one of dymoo with blocks of 16. Then convert the `safetensors` file.
- Measure each kind of text. The same drafter keeps 4.47 tokens per round on code and 2.12 on prose.
- Every verified token costs time. It brings 2 to 5 new experts per layer, which is 0.3 to 0.6 ms at the full bandwidth. Here a token costs 0.71 +- 0.02 ms, in another engine on this card 0.83 to 0.87 ms ([BIB-487](bibliography/BIB-487.md)). It decides how long a draft should be. It comes from a fit over the requests of a benchmark with several draft rules, with a constant of its own for each request, and with the number of new graphs as a second value. Without that second value a part of the graphs hides in the price of a token. An older estimate from two runs, one of them without a drafter, said 1.0 ms and was wrong.
- A row pays only if its token is kept with a chance above the time of the row multiplied by the speed. Here that is 0.746 ms x 0.340 tokens per ms = 0.25. With the builds of 2026-12-25 a row costs 0.72 ms, but the speed is higher, so it is 0.27. This one number rules out most ideas with more candidates or trees before a replay ([BIB-496](bibliography/BIB-496.md)). It also shows the better lever: 0.1 ms less per row is worth about 5% speed.
- End the draft where the probability of its whole path falls below a limit. On prose 63% of the drafts get the first token right and only 11% the fourth, so most rows are wasted. Measured with one limit of 0.25 for all texts: +12% on prose, +2% on code, -2% on math, +2.1% on the mean ([BIB-489](bibliography/BIB-489.md)). The first replay had promised +3 to +9%, because it did not know the cost of new graphs. With that cost it gives +2.0 to +3.3%. This cost is nearly gone since then. With the present times the replay gives +6 to +7%, and no other limit is more than 0.5% better than 0.25. A limit for each single token was as good on prose and code.
- Do not teach the limit during the answer. A calibration that learns the real chance of the drafted tokens was not better than the fixed limit in the replay: it needs 20 to 40 rounds, requests of one kind hardly differ, and even the best limit for each request would add only 1 point ([BIB-489](bibliography/BIB-489.md)).
- Compare the probabilities of the drafter with what really happens before you set a limit. This drafter is too sure: paths to which it gives 0.25 are right in 11% of the cases.
- Record the hidden states of real drafts once, and try a new rule in a replay on the CPU before you write it. First let the replay repeat the recorded run: it must give the same tokens and the same number of accepted tokens. Here it showed in one day that four ideas are not worth a build: another path through the candidates, a draft length from the running mean of the accepted tokens, a tree on top of the limit, and a limit that calibrates itself. Then measure the time model of the replay as well. With assumed times its answer was two to three times too high.
- A longer draft helps only where the whole draft is often right. All 7 tokens are right in 40% of the rounds on code, in 66% on math and in 3% on prose. In a replay a second block with the present drafter gives +3 to +5% speed if a further row costs 0.71 ms, and nothing if it costs 1 ms. The fast kernels end at 8 rows, so a further row costs about 1.1 ms now ([BIB-492](bibliography/BIB-492.md)). Look up the largest batch of the fast kernels before you plan a longer draft.
- More accepted tokens are not more speed. A drafter for blocks of 16 accepts 26% more tokens on math questions with 15 instead of 7 drafted ones, and its author measured 23% less speed. A trained drafter that raised the accepted tokens from 4.37 to 7.07 on another model was 3.6% faster in one engine and 9.3% in another ([BIB-492](bibliography/BIB-492.md)). Compare milliseconds and tokens together.
- A shorter draft is a cheap test for text with low acceptance (`--spec-draft-n-max`). It also shortens the block that the drafter sees. That is harmless only if the drafter looks back: check `dflash.attention.causal = true` in the GGUF file. The drafter used here has it, so its first tokens stay the same, apart from rounding. For another model and drafter, [PR #35503](https://github.com/ggml-org/llama.cpp/pull/35503) reports a loss. One shorter length for all texts is no solution: 5 instead of 7 drafted tokens cost 4 to 9% in the replay, because code and math lose more than prose gains.
- Do not search for the most probable draft. A draft counts only up to its first error, so the greedy walk through the candidates is better ([BIB-474](bibliography/BIB-474.md)). In the replay no other rule for the path was better either.
- Look for a better drafter file before you train one or tune around a weak one. A file with the same layout needs no change of the code and cannot change the answers. Prefer comparisons by a second group: one author measured gains of 4 to 10% for an own drafter, and another group found 1 to 2% on other prompts. The winner of a public contest promised 15.9% more tokens per round and gave 2.4% on the prompts used here ([BIB-475](bibliography/BIB-475.md)). A drafter shines on the kind of text it was trained on. Six groups that fine-tuned a drafter for this model, with 3500 to 30000 answers, gained 0.4 to 3% on English, code and math, and one of them lost 5% on code and math when it was served ([BIB-475](bibliography/BIB-475.md)). So compare their files first. They show what a run of your own could bring, before you write any answers and features to the disk. The gain is large only for a kind of text that the drafter has not seen: 18 to 60% on agent sessions for a file that was not trained on them ([BIB-502](bibliography/BIB-502.md)).
- If you do train: store the features behind the first matrix of the drafter and keep this matrix fixed. That is 4 KB instead of 20 KB per token. Use answers that the target itself wrote, and first show that the unchanged drafter accepts as many tokens in the training code as in the server. This check finds a wrong layer or position before any hours are spent ([BIB-502](bibliography/BIB-502.md)).
- A drafter with a window cannot copy what lies in front of it. Behind a long context, first ask whether the text that the answer repeats lies in the window. Moving it there brought others more than training ([BIB-502](bibliography/BIB-502.md), section 4).
- Copies of the context have two ways: a lookup of equal tokens on the host, or the far text in the window of the drafter. Before you build one of them, ask for the same edits twice, once as they are and once with the old code quoted again at the end. If the second form does not accept more tokens per round, the drafter already knows the far text and neither way brings much. Text that the drafter can see it copies nearly without errors, better than a lookup, which does not know where a copy ends ([BIB-503](bibliography/BIB-503.md)).
- The longest draft that a server may make sets the size of its buffers. With more than 7 tokens the joined kernel of the delta net does not run any more, in short rounds either, and saved states do not fit ([BIB-503](bibliography/BIB-503.md), section 5). After each change of `--spec-type` or `--spec-draft-n-max` compare the time of a round that has the same number of rows.
- Choose the benchmark for the question. The prompts for prose, code and math repeat almost no far text, so they cannot show a gain from copying. 39% of the tokens in steps of coding agents are copies ([BIB-503](bibliography/BIB-503.md)).
- A smaller draft vocabulary (`--spec-draft-vocab`) never changes the output, but a token outside of it is a certain rejection. So the share of the text that the list covers multiplies the chance of every drafted token. The list here was a range of token ids that covers 91.6% of the answers, and nobody had counted it. Twice as many ids gave 5% more tokens per round and 7.4% more speed, all tokens gave 11% and 8.4%, which is more than any drafter file that was compared has gained ([BIB-482](bibliography/BIB-482.md)). Count the coverage on answers of the target before you accept a short list.
- An approximation in the drafter is harmless, because the target checks every token. In the target it needs a proof. For the output head there is one: a copy of the matrix with 2 bits per weight, after a random rotation, has an error with a known width, so one can tell which tokens may still win and score only those exactly ([BIB-486](bibliography/BIB-486.md)). Test the copy for the drafter by all candidates that the selector gets, not only by the best one: 99.2% for the best token went together with 92.5% for all 16.
- A copy with fewer directions is allowed for the drafter only. The best rows are the best because they fit in all directions, so such a copy estimates them too low, by up to 17 of its own widths. In the target every direction needs a code, if only its sign ([BIB-505](bibliography/BIB-505.md)).
- The best limit for the length of a draft depends on the time of a round and of a row. Replay it again after each larger change of the kernels ([BIB-507](bibliography/BIB-507.md)).
- A drafted token that was drawn at random must not be dropped because of what was drawn. Decide the length of the draft before the draw, or the output is no exact sample any more (`DEF-046`).
- A tree of drafts does not need more rows than a chain. A second candidate for an unsure position can take the place of a row at the end, which is rarely reached. Another engine gained about 4% this way ([BIB-487](bibliography/BIB-487.md)). In the replay a tree brings 3% here, but only 0 to 1 point when the draft already ends by the probability of its path.
- Compare the whole path of the drafter with its bytes too. A larger draft vocabulary is worth its reads only if the kernel of the output head runs near the bandwidth.
- Compare with no speculation at all. With the `w09` code plain decoding was probably faster on prose than the drafter. Now the drafter gives 153.3 tok/s on prose, 171.5 with the path limit, and plain decoding 128.7.
- Compare the drafters that you have in one run. MTP with 2 or 3 tokens gives 167 tok/s on prose, more than full DFlash-2 drafts and less than drafts with the path limit, and 203 to 221 on the mean against 272 and 277. An old calculation had said that DFlash-2 is 15% faster on prose.

## 7. Rules for small launches

At the start of 2026-12-25 a pass of the target had 797 commands. The new hyper-connections and expert blocks left 660 of them, and the joined launches of the attention leave 519. Most of them compute for less than a microsecond, and what such a launch costs is not in its arithmetic. The numbers here come from launches with 32 to 1024 threads in recorded graphs on the B70, with time stamps taken inside of the threads (`rdtsc`).

1. Know the smallest launch. In a chain of dependent launches it takes 0.68 us, and 0.44 us of that is the gap between the last thread of one launch and the first thread of the next. The driver keeps about 0.5 us for the barrier. So the real remedy is fewer launches, and everything above 0.7 us belongs to your code. The 1.1 to 1.3 us in other places of this file hold for launches that also wait for their first reads from the memory. Two more measurements set the limits. If no launch waits for the one before, a small launch is 0.6 to 1.6 us shorter and a large one 2.3 to 3.3 us. That is the most that any overlap can bring, about 0.7 ms per round ([BIB-490](bibliography/BIB-490.md)). And several dependent steps inside of one launch are no way around it: with a barrier over the whole card a step takes 2.49 us, a launch in a recorded graph 1.01 us ([BIB-476](bibliography/BIB-476.md)).
2. Never index the arguments of a kernel with a value that is known only at run time. Arguments that are passed by value are nearly free as long as every index is a constant. One access with a run-time index makes the compiler copy the whole block of arguments into the private memory of each thread first, about 900 instructions with scalar stores:

| Size of the arguments | Constant indices | One run-time index | Run-time index into registers |
|---|---|---|---|
| 128 bytes | - | 0.91 us | - |
| 512 bytes | - | 1.30 us | - |
| 1 KB | 0.85 us | 1.91 us | 0.96 us |
| 1.5 KB | - | 3.27 us | - |
| 2 KB | 0.90 us | - | - |

   With 1024 threads the two larger blocks with a run-time index take 4.9 and 6.7 us. The remedy is the last column: read each field of all entries with constant indices into one register vector, and let the run-time index select from the vector. In the launch that computes all heads of an attention this saved 2.0 us with warm tables (5.1 to 3.1) and 2.9 us with cold ones (7.5 to 4.6), and 2.0 us in the drafter (3.9 to 1.9). In a launch whose time is the memory it changed nothing.
3. Look for this copy in the machine code. Neither the source nor a timeline shows it.

```sh
SYCL_DUMP_IMAGES=1 ./test-program                                     # writes the device images to the current directory
ocloc disasm -file IMAGE.bin -device bmg-g31 -dump OUT                # one .asm file for each kernel
grep -c 'store.ugm.d32.a64\|store.ugm.d64.a64' OUT/.text.*.asm        # scalar stores in a kernel that has none in its source
```

4. Ask for everything before you wait for the first answer. Tables, positions and rows are separate reads. Start all of them, then use the first one. One gather with a mask replaces a loop of single loads.
5. Join launches that read the same inputs. Several matrices with the same inputs need the inputs once and one start. In a sparse attention layer five matrices together take 49.9 us for 8 tokens, one after the other 57.9 us. In the drafter ten small matrices take 20.0 instead of 33.4 us.
6. Give each launch enough threads. A matrix of 2048 x 2048 in Q8_0 with 8 tokens takes 20.8 us with 512 threads, each with 4 rows of 2048 inputs, and 11.8 us with 1024 threads that have 1024 inputs each. The rule in use: a thread gets as many inputs as possible, as long as at least 1024 threads remain. These are all threads of the card with 256 registers. Larger matrices have that many anyway.
7. Put weights at multiples of 256 bytes. The memory of the card works in blocks of 256 bytes. With tensors at multiples of 128 bytes a block load touches two of them. The change saves 106 us per batch of 8 tokens in 80 dense launches, and it is one constant in the source.
8. Compile a kernel for each number of tokens. Batches of 5 and 6 tokens had used the code for 8. With their own code a batch of 5 takes 11.57 instead of 11.98 ms and one of 6 takes 12.36 instead of 12.66 ms. A drafter with drafts of changing length makes many such batches.
9. Let a launch fetch ahead only when its memory bus is idle, and only a little. A launch that computes at its end can bring the weights of the next one into the L2 cache: 1.5 MB for the second launch of the hyper-connections, which is in use (more than that makes the first launch slower). Measured alone and not in use yet: 2 MB of the next matrix during the delta net save 1.0 to 1.5 us, and 0.5 to 1 MB for the launch behind the hyper-connections save 0.1 to 0.4 us for the router in BF16 and 0.3 to 0.85 us for a large matrix. The second pair was measured twice with weights that are in no cache. An earlier test had given 0.8 to 1.25 us with 2 MB, but the launch behind it was a plain read and not a matrix, so test with the real kernel. With 4 MB and 5 or more tokens the pair became slower than without any request. Send requests that nobody waits for: extra threads that read the weights and wait for them were never better ([BIB-499](bibliography/BIB-499.md)).
10. Keep an angle as an integer if positions are large. The rotation of a position is a fraction of a turn. With 64 bits for the angle of one position, whole turns drop out of the product by themselves, and no position loses digits. An FP32 angle at position 400,000 has a resolution of only 0.02 to 0.03 rad. The kernel for all heads of an attention does it this way, its rows differ from double precision by 6.5e-8 to 1.5e-7, and the rows stored in Q8_0 are equal to the reference ([BIB-497](bibliography/BIB-497.md)).

What the machine and the headers do not say loudly:
- `barrier()` of ESIMD orders only the local memory. It passes the bit `local_barrier`, and the header explains that bit as "Issue SLM memory barrier only" ([`memory.hpp`](https://github.com/intel/llvm/blob/52a346640bdd2ab238def9c098c743bf053e1f53/sycl/include/sycl/ext/intel/esimd/memory.hpp#L11988-L12041)). The sentence "Memory ordering is also guaranteed" above the function does not cover the global memory, and the machine code has only `fence.slm`. If another group stores over data that this thread loads from the global memory, make the thread use the loaded value before the barrier, or call `fence<memory_kind::global, ...>()`.
- `reduce(v, op)` of ESIMD knows only `std::plus` and `std::multiplies`. With any other operation it compiles and returns no defined value ([`math.hpp`](https://github.com/intel/llvm/blob/52a346640bdd2ab238def9c098c743bf053e1f53/sycl/include/sycl/ext/intel/esimd/math.hpp#L1604-L1616)). For a maximum use `hmax`.
- `imul(low, a, b)` writes the low half of the product into its first argument and returns the high half.
- The card has no division of integers. A division by a value that is known only at run time calls a function, and about 7 of them cost 1 us per launch. For values below 2^20 a division in FP32 is exact enough: `(int) ((a + 0.5f) / b)`.
- Atomic operations on one cache line run one after the other, about 36 clocks each. Put counters 64 bytes apart.

## 8. What worked

| Change | Effect | Why | Evidence |
|---|---|---|---|
| Small kernels of the layers fused, faster expert kernels | plain decoding from 88 to 137 tok/s | launches per token went from about 2380 to 834, and the large kernels take less time | single runs, UD-IQ4_XS |
| Drafter converted with the right features | 1.65 to 5.28 tokens per round | the drafter saw the inputs of its training | one GSM8K prompt |
| `c008` to `w09`: each distinct expert decoded once per batch, hyper-connection and gated delta net kernels for several tokens | 25.3 to 20.9 ms per round | fewer bytes and fewer launches for batches of 8 | alternating sessions, UD-IQ4_XS |
| Expert weights in tiles of 16 rows, 16-bit activations, systolic array | 20.2 to 17.4 ms per round, prompts 13 to 55% faster, 215 to 186 W | the weights lie in memory in the order in which the hardware reads them, each expert is read once, and integers need no rounding to 8 bits | alternating sessions, UD-Q4_K_XL, real prompts, [BIB-477](bibliography/BIB-477.md) |
| Draft vocabulary: 65536 ids, then all tokens, instead of 32768 ids | 216.7 to 232.8 to 235.0 tok/s | a token outside the list is a certain rejection | alternating sessions, UD-Q4_K_XL, real prompts, [BIB-482](bibliography/BIB-482.md) |
| Output heads in two stages: a copy with 2 bits per weight finds the candidates, the full weights decide | 18.8 to 16.4 ms per round, 230 to 266 tok/s; 8.2 to 7.8 ms per token without a drafter | each head reads 128 MB in place of 417 MB, and the width of the error is known, so the best token is not lost | alternating sessions, UD-Q4_K_XL, real prompts, [BIB-486](bibliography/BIB-486.md) |
| Shared expert as one more expert in the launches of the other ones | 14.4 to 13.8 ms per round, or 0.5 to 0.6 ms less without the requests that had page faults. 288.6 tok/s, against 269.7 in the same run and 277.5 in the run before | three small matrices had launches of their own, and the arithmetic of a small launch costs more than its reads | alternating sessions, UD-Q4_K_XL, real prompts, [BIB-493](bibliography/BIB-493.md) |
| Delta net in one launch in place of six | 13.79 to 13.38 ms per round, 286.7 to 297.9 tok/s. Two thirds of the gain calculated from the chain | one launch reads the pending tokens, calculates the window, the projection and the state. The chain had 8 rows, most real rounds have fewer | alternating sessions, UD-Q4_K_XL, real prompts, [BIB-493](bibliography/BIB-493.md) |
| Recordings found by a hash over all nodes, and one block selection for all sparse attention layers | 13.38 to 12.89 ms, 309.1 tok/s, with the same texts | short contexts have nothing to select. The old key looked at 28 of 4700 nodes, so different graphs shared one recording, and with the selection alone the rounds became longer | same, [BIB-491](bibliography/BIB-491.md), [BIB-484](bibliography/BIB-484.md) |
| Graphs and samplers that stay over the requests | 12.89 to 12.23 ms, 326.8 tok/s, with the same texts | the host builds, splits, plans and records nothing in most rounds | same, [BIB-491](bibliography/BIB-491.md) |
| Few graph shapes, and an attention kernel for up to 8 tokens that stops at the last cell in use | 12.22 to 11.91 ms, 340.3 tok/s, other texts | a cache that looks full from the start keeps the shape, and the kernel does not pay for the empty cells | same, [BIB-491](bibliography/BIB-491.md) |
| Drafts that end where the probability of their path falls below 0.25 | 271.8 to 277.5 tok/s: prose +12%, code +2%, math -2% | on prose most of the 7 drafted tokens are wrong, and each verified token costs 0.71 ms | alternating sessions, UD-Q4_K_XL, real prompts, [BIB-489](bibliography/BIB-489.md) |
| Convolution window of the delta net and its history in one launch | 0.14 ms less GPU time per round, 121 commands less | one thread reads the old history before it stores the new one, so nothing has to be copied | two timelines, only the changed kernels compared |
| Dense matrices in FP32 without rounding the activations to 8 bits | divergence of the verify batches 0.0164 to 0.0105, the same speed | the rounding was the largest error of the batches of 8 | [BIB-478](bibliography/BIB-478.md) |
| Rows of the embedding table gathered on the CPU | 20.75 to 20.21 ms per round, and no more stalls (38.8 to 21.0 ms under memory pressure) | the GPU never waits for memory that the kernel may swap out | alternating sessions, UD-Q4_K_XL, real prompts, [BIB-479](bibliography/BIB-479.md) |
| Batched prefetch of the rows of the embedding table | 28.7 to 23.9 ms per round when the table is not in memory; replaced by the row above | 128 reads at once instead of one after the other | one session each, UD-Q4_K_XL, real prompts |
| Level Zero V2 adapter | 2 to 6% less time per round | it is the default for this card, and an old setting had turned it off | alternating sessions with both targets |
| Another drafter file (Prexon v9) | tokens per round +2.4% (+0.9 to +4.0), 184.3 to 187.6 tok/s | trained with much more data | 96 requests, paired |
| No recorded graph | -4% time per round with the V1 adapter; with V2 a launch in a graph is cheaper | not known | alternating sessions, not repeated with V2 |
| A list of cells for each token, the pooled keys of the blocks in a packed table, and the block selection in two launches | a batch of 8 without a drafter behind 360k tokens 18.37 to 14.25 ms. Short contexts 1.6% slower | each token takes the fast attention kernel, the keys are read in place instead of 4 times the memory, and the second launch reads only the chunks that can win | whole batches, commits `0ab2fd02c`, `203a60727`, `60cc886fa`, [BIB-495](bibliography/BIB-495.md) |
| Attention of a few tokens split over all cores, without rounds that have no live cell | short contexts back to 11.88 ms per round, 11.92 for the build before the work on long contexts | a batch of 1 uses the whole card, and each row is read once | alternating sessions, UD-Q4_K_XL, real prompts, commits `1e3b6fe10`, `ee68f90b7` |
| Hyper-connections in two launches with their weights in tiles, and kernels for each number of tokens | 11.87 to 11.28 ms per round, 333.9 to 357.1 tok/s. In a chain 21.7 to 13.4 us for 8 tokens, 81 times in a pass | one launch less at each place, weights in the order in which the systolic array reads them, and the first launch brings a part of the weights of the second one | same, commits `ee8ee409a`, `595cb02d8`, [BIB-493](bibliography/BIB-493.md) |
| Experts chosen in the first launch of the expert block, tensors at multiples of 256 bytes, at least 1024 threads for a dense matrix | 11.27 to 10.96 ms per round, 357.5 to 365.8 tok/s | softmax, sort and normalization have no launches of their own, a block load touches one block of the memory, and the bus stays busy | same, commits `25cea6ce3`, `1c1fdf2f1`, `a29b47f16`, [BIB-488](bibliography/BIB-488.md) |
| Matrices with the same inputs in one launch, and all heads of an attention in one launch | 10.95 to 10.69 ms per round, 366.0 to 369.3 tok/s. Behind 400,000 tokens 11.68 to 11.34 ms, 324.0 to 340.3 tok/s | a sparse attention layer has 7 instead of 21 launches | same, 48 and 60 different requests in two runs, 48 in the third, commits `58ee2216b` to `fc780dbb6`, [BIB-497](bibliography/BIB-497.md) |
| Radix kernel for top-k with more than 4 results | 1587 to 25 us for 40 of 248320 values | the scan-and-merge kernel is only good for a few results | test of the single operator, one run |

### Recipes: how each gain was found, and how to repeat it

The same steps led to every gain: a number that did not fit to the bytes, a small test that explains it, a kernel or a change, the small test again, and at last the server with the old and the new build in turns.

| Gain | How it was found | How to repeat the measurement | What failed on the way |
|---|---|---|---|
| Embedding table in memory | major page faults counted during decode | column `faults` of `spec_bench.py`, also while another program takes the free memory | loading it early, host memory of SYCL, locking the mapped file |
| Experts in tiles | trace: 7.9 ms for weights that are read in 4.4 ms | `moe-bench.cpp` for one block, then the server | 25 orders of the reads, uncached L2 hints, 128 registers |
| Output heads in two stages | 417 MB read to find one token. The recall was tested on saved hidden states of other texts than the fit | one build with `GGML_SYCL_OUTPUT_SEARCH=0` and `1` | a bound from the norms, a low-rank copy fitted to saved inputs |
| Drafts that end early | replay of recorded drafts on the CPU, after it had reproduced the recorded run | one build with and without `--spec-draft-p-path 0.25` | trees, other paths, a limit that learns, the running mean |
| Shared expert, delta net | timeline: the time of each launch against its bytes plus 1.2 us | the new kernel in a chain, then the server | one stream for each core in the down projection |
| Graphs, recordings and samplers that stay | profile of the host thread: 1.55 ms per round in which the card had no work | `host-profile.py new.txt --other old.txt`, and "graphs reused" in the server log | 32 graphs alone, one block selection with the old key |
| Long contexts | the time per round grew by 5 to 8 ms with the context, but its extra bytes are read in 0.3 ms | whole batches at 4k, 100k and 360k tokens, `block-select-bench.cpp` for the selection alone | a fusion of the padded key store, which the packed table made useless |
| Short contexts after that | an old build in turns with the new one: 1.6% slower | the server with short prompts after every change for long contexts | - |
| Hyper-connections | 81 times 21.7 us in a pass, their bytes alone need a third of it | `hyper-connection-bench.cpp`, with weights that are not in the L2 cache | fetching more than 1.5 MB ahead |
| Alignment to 256 bytes | a chain with the weights at multiples of 128 and of 256 bytes ([BIB-488](bibliography/BIB-488.md)) | the same chain, then whole batches | registers per thread and address translation as the reason |
| Enough threads for each matrix | two matrices of the drafter took 19.8 us in the timeline, their bytes need 7.5 us | a chain with 256 to 2048 inputs for each thread and 1 to 8 tokens | - |
| Joined launches | the list of all commands of a pass: matrices with the same inputs stand behind each other | commands per pass, then whole batches, then the server | - |
| Arguments with constant indices | time stamps in the threads: the first own instruction came up to 2.5 us late | a chain of small launches, and the machine code ([rules](#7-rules-for-small-launches)) | the same change in the joined matrices, whose time is the memory |

Commands for the last test, which decides:

```sh
source /opt/intel/oneapi/setvars.sh
python3 -B profiling/intel/spec_bench.py real -m TARGET.gguf -d DRAFTER.gguf --blocks 2 --prompts 8 --label NAME \
    --variant 'old bin=/builds/old -- --spec-draft-vocab 0 --spec-draft-p-path 0.25' \
    --variant 'new bin=/builds/new -- --spec-draft-vocab 0 --spec-draft-p-path 0.25'
python3 -B profiling/intel/spec_bench.py show profiling/intel/results/spec/FILE.json    # the report again
```

- Keep a copy of the libraries of each build that was measured, under a name that you can find again. Every row of the [speed trail](#speed-trail) compares with such a copy.
- Whole batches are timed with a small program that is not in the repository. It fills the context with random tokens, calls `llama_decode()` with 1 to 8 tokens and `llama_synchronize()`, keeps half of the tokens, as after a rejected draft, and takes the median. No text and no drafter is involved, so it shows small steps that the server hides behind its texts.
- One user of the card at a time. When several people or programs work on the machine, every command that uses the card goes through the same lock (`flock`), and compilers stop while a time is measured.
- Measure a gain below 1% with whole batches first, and then together with other steps in the server.

## 9. What did not work, and why

| Attempt | Result | Lesson |
|---|---|---|
| Preload of the embedding table before the model is copied | most pages are often gone again when decoding starts | check the condition that a fix should establish |
| `mlock` of the mapped model file | half of the pages had left the memory after 3 hours | lock memory of the process, not a mapping of a file, and count the pages that are in memory after some hours |
| Work for long contexts without a test of short ones | short contexts 1.6% slower, 339.6 to 329.4 tok/s | both lengths belong to every comparison |
| A repair of the results without a look at its time | the sort that made texts repeat (`9d1ccba0e`) needs 590 us in place of 19 us for each layer of a prompt, 11% of its time. It was noticed only the next day, because all benchmarks measured the decode speed ([DEF-037](DEFECTS.md)) | time the changed kernel after a repair too, and measure the speed of prompts together with every decode speed |
| Router and first launch of the experts in one launch, or parts of the router inside the hyper-connection (on paper) | the first way saves 0.7 us and adds 0.7 us, the second one saves at most 3.0 us and adds 2 to 4 us | what replaces the border between two launches costs about as much as the border. Calculate it before you write such a kernel ([BIB-499](bibliography/BIB-499.md)) |
| More than 1.5 MB fetched ahead by the first launch of the hyper-connections | the launch itself becomes slower | the bus is idle only for a part of a launch. Raise the number of bytes step by step |
| Embedding table in host memory of SYCL, read by the GPU | stalls of up to 20 s | host memory of SYCL is not pinned on the xe driver |
| One persistent kernel with barriers instead of many launches | a barrier over all work-groups costs 2.5 to 5 us, a launch in a recorded graph 1.0 to 1.3 us with its work | measure the barrier first; published gains came from another vendor |
| The same dense kernel as a gain in speed | 17.3 to 17.5 ms per round, although about 200 launches were gone | the estimate compared a kernel alone with a kernel in the model, and it forgot the drafter |
| 32 kept graphs instead of 8, against graphs that are built again | 13.8 to 14.1 ms per round, with the same texts | before you keep more of something, count how often it could be used again. The cache only grows within a request, so the same graph never comes back there, and at the next request the context dropped all of them. The log of one run was enough to see it. With the samplers kept and the right key for the recordings the same 32 graphs help |
| One block selection for all sparse attention layers, with the old key of the recordings | 13.38 to 13.75 ms, although the card had less to do | a second fault can hide the gain of a good change. When a change that must help makes things slower, look for the reason with a profile before you drop it |
| Larger steps for the cache size in the graphs, alone | 12.23 to 12.27 ms | the attention read the empty cells too. The step helps requests with new shapes, and the new kernel took away its price |
| Each core reads only one of the four streams in the down projection of the hyper-connections | 11.7 to 17.3 us instead of 9.3 | the traffic from the L2 cache to the cores was not the limit. A sum over several groups costs more than reading the inputs in every group |
| The same number of registers per thread in all kernels | 15.62 instead of 15.80 ms per round, inside the noise; taken back until a better test | the expected gain, 0.26 ms, was calculated only after the test. The two builds wrote different texts, and that alone changes a round by more |
| Prefetch of the next matrix into the L2 cache as a launch of its own | the kernel behind it saves 2.2 and 6.1 us, the prefetch costs 4.6 and 15.7 us | a prefetch takes as long as a read. It pays only inside a kernel that leaves the memory bus idle |
| Extra threads beside a launch that only read the weights of the next one, 128 to 512 threads, 0.5 to 6 MB | in none of nine cases better than 0.5 to 1 MB of prefetch messages that nobody waits for | a launch ends when its last thread ends, so such threads delay their own launch by as much as they help the next one. A prefetch message does not hold its launch back |
| Block keys of the sparse attention loaded 2 to 4 steps ahead | 0.3 to 1.5 us slower at 102,400 blocks | the threads already have enough loads on their way |
| Transposed 2D block loads for dense weights | not faster than plain block loads | - |
| A limit for the draft that learns during the answer | not better than the fixed limit in a replay | first ask how much a perfect choice could gain. The best limit for each request adds only 0.6 to 1.4 points |
| MTP with 2 or 3 tokens in place of DFlash-2 | 203 and 221 against 272 tok/s, better only on prose | a drafter that drafts more tokens wins where the text is easy to guess, and the mean counts |
| Larger prefetch of the code of a kernel by the driver | 16.0, 15.6 and 16.3 ms with 1, 16 and 256 KB | - |
| Address translation as the reason for slow kernels in the model | 0.3 to 2 us for each launch with 24 GB of weights, nothing up to 16 GB | a plausible reason can be tested in minutes. Do that before you write it into three documents |
| Draft length from the running mean of the accepted tokens | -9 to +3% speed in a replay | the drafter knows more about the next token than the last rounds do |
| Another path through the candidates of the drafter | no gain in a replay | on prose the right token is often not among the candidates at all |
| Bound for the output head from the norms of rows and input | 99.8 to 100% of the rows stay possible | the best token has a cosine of only 0.1 to 0.3 with the input, so a bound for the worst case says nothing. Use the probable error |
| Low-rank copy of the output head, fitted to saved inputs | the best token is among 64 finalists in 99.9% of the cases with a random split, in 75 to 83% on another kind of text | split by text. A method without a fit has no such problem |
| Another order of the reads in the expert kernel | 25 variants within 3% | the memory controller does not care, so look elsewhere |
| Exact integer trick for the conversion of bytes to floating point | 1% faster, not used | take the kernel apart first, then you know what a trick can bring |
| `GGML_SYCL_DYNAMIC_PRECISION=F32` for more precision | larger error (0.0149 instead of 0.0104) | a switch that sounds exact can select a worse path |
| Uncached L2 hint for weight loads | expert kernel 2.4 times slower, 130 to 91 tok/s; such loads get only 138 GB/s | a cache hint for "read once" data can cost the bandwidth of the memory controller |
| `GGML_SYCL_MMID_SCHED=0`, the other path for the expert down projection | 3.6% slower | an upstream result for all expert tensors together did not hold for one of them |
| Server threads only on performance cores | no effect | the host work of one round runs on about one core |
| Repairing two "regressions" of 35 to 55 tok/s (fast top-k, graph slots) | no effect in alternating sessions | they were differences between single runs |
| Attention kernel with one staging step | 27% slower for each call | |
| 128 registers forced on wide kernels | spills, slower | the compiler had a reason for the large register file |
| Choosing kernels by their spill count | no relation to the speed | time every variant |

Two lessons of the evening of 2026-12-24 are about measuring. First, compare only runs with equal texts, or compare the times of requests with the same text. Four builds in a row wrote the same 48 texts, so differences of 0.4 ms were certain after two blocks. The next kernel rounded in another way, and 1.9% less time came with 4.0% more speed, because the new texts happened to be easier to draft. Second, a benchmark that sends its requests one after the other, behind a warm-up, does not see what a user sees after a pause.

One lesson is about the work itself. In about one day the bibliography grew to 473 entries with more than 900 numbered ideas, while the few speeds behind them were single runs. Entries then quoted each other's projections as if they were results. An idea is worth writing down only with the test that would refute it, and the next step after an idea is that test, not the next idea.

## 10. Traps

| Trap | What happens | Instead |
|---|---|---|
| `GGML_SYCL_GRAPH=1` as an environment variable | nothing: the name is a build option | `GGML_SYCL_ENABLE_GRAPH` |
| `SYCL_UR_USE_LEVEL_ZERO_V2=0` | turns off the default adapter of Battlemage | leave it unset, or measure both |
| Settings copied from another GPU | the advice against the V2 adapter came from an integrated GPU | measure again on the new card |
| `GGML_SYCL_DYNAMIC_PRECISION=F16` | possible overflow: the earlier effort reports activations above 65504, without a file that shows it | `BF16`, or `F32` with more host waits above 8 columns |
| `GGML_SYCL_MMID_ESIMD=2` | large spills in 96 expert kernels | keep the default |
| `examples/passkey` | ignores `-c` and allocates more than a million cells | test long contexts through the server |
| Looking for the embedding table in the memory of the process | a mapped file is page cache, and the kernel may drop it while memory is free | count major page faults |
| A trace of the whole run | the load and the prompt distort the sums | use only the last rounds |
| `EnableDirectSubmission=1` on the UHD 770 | the GPU hangs | leave the default |
| A second graphics card that its driver no longer supports | the module is loaded and dropped in a loop, and 1.5 cores stay busy. A line `install MODULE /bin/false` does not stop it: kmod ignores the line for a module that has a `softdep` ([source](https://github.com/kmod-project/kmod/blob/v31/libkmod/libkmod-module.c#L1206)) | look at `journalctl -k` before the first measurement, and test a block with `modprobe -n -v MODULE` |
| Batches whose size changes from round to round, for example by the draft length | each new pair of size and cache length builds a graph again, 3 ms each. The tensors then get other addresses, and a recording of the same shape must be updated launch by launch | read "graphs reused" in the server log and count the updates of recordings. Make the addresses depend only on the shape of the graph, and use few shapes: large steps for the cache size ([BIB-491](bibliography/BIB-491.md)) |
| A key for a recorded graph that looks only at some of its nodes | graphs that differ elsewhere share one recording. It is updated again and again, or the graph runs launch by launch. The results stay right, so no test fails | a hash over all nodes and their inputs. It is needed only for a graph that the backend has not seen yet |
| A key for a recorded graph with shapes and addresses only | it does not see a weight whose layout changed in place, nor a new buffer at the address of a freed one. The replay then gives wrong values: the drafter filled its cache with NaN and never recovered | a counter of layout changes and an id for each buffer in the key ([BIB-494](bibliography/BIB-494.md)) |
| Memory of the backend that grows by replacing the old block | recorded launches still use the old address: SIGSEGV or faults of the GPU, long after the change | add a larger block and keep the earlier ones until the context ends |
| A series of operator tests with recorded graphs switched on | each graph runs once, so nothing is ever recorded or replayed | `tests/test-graph-replay` |
| A drafter that suddenly drafts nothing useful | the text stays right, only the speed falls, from about 200 to 35 tok/s here, so nobody reports a fault | watch the share of accepted tokens. `long_context.py` fails below 2% |
| Recordings that are dropped after 120 s without use (`GGML_SYCL_GRAPH_EVICTION_TIMEOUT`) | after a longer pause the next request records all its graphs again. A benchmark without pauses does not see it | a larger value, there are only 64 places anyway. Not measured yet ([BIB-491](bibliography/BIB-491.md)) |
| `SYCL_GRAPH_FORCE_NATIVE_RECORDING=1` with this backend | an exception at the first recording: the backend makes its graphs `updatable`, and native recording refuses that (read in the source, not tried) | leave it unset. PyTorch uses native recording on newer Intel cards and records again instead of updating |
| A new sampler on the device for each request | the context drops all graphs, also the ones that fit | keep the sampler while the parameters stay the same |
| A launch with fewer groups than the card has cores | the other cores have no work: 18.0 us with 16 groups, 14.4 us with 32 | at least as many groups as cores ([BIB-493](bibliography/BIB-493.md)) |
| Arguments of a kernel that are indexed with a value from the run time | each thread copies all of them to its private memory first, up to 2.5 us per launch | constant indices into registers, then select there ([rules](#7-rules-for-small-launches)) |
| `barrier()` of ESIMD as protection for data in the global memory | it orders only the local memory. A load can still be on its way when another group stores over its source | use the loaded value before the barrier, or a global fence ([rules](#7-rules-for-small-launches)) |
| `reduce()` of ESIMD with a maximum | it compiles and returns no defined value | `hmax` |
| A speed test on text that repeats itself | the same experts and table rows come back, so it is too fast | use real prompts |
| A memory test with constant data | the card compresses it and shows more than 1 TB/s | random data and a check of the sum |
| Waiting in a kernel with a plain block load in a loop | the kernel hangs: the compiler moves the load out of the loop | an atomic load |
| Integer divisions in a kernel by values known only at run time | slow | calculate them on the host, or use shifts and multiplications |
| Waiting for each load before the next one | the L1 cache gives 74 to 87 bytes per clock with one load in flight and 216 with two | read everything that a thread needs at its start |
| A fusion that checks its inputs only while the graph is planned | wrong results at random. The matchers run again at compute time, and the meta backend never plans fusions | check at compute time that no output overlaps an input that is still needed ([BIB-481](bibliography/BIB-481.md)) |
| Data for a library call in memory that is reused after the call | oneMKL reads the sizes of a grouped product later, and a recorded graph reads them again in each replay | memory that lives as long as the graph |
| Blocks of the memory pool freed in another order than they were allocated | the pool is a stack, so a block in use is given out again | free in the reverse order |
| The kernel property `grf_size` on ESIMD kernels in an ahead-of-time build | it is ignored, and the kernels get 128 registers, which made the expert kernels 1.7 to 3.9 times slower ([intel/llvm #12704](https://github.com/intel/llvm/issues/12704)) | use `maximum_registers`: all 65 kernels that asked for 256 registers with it got them, with `grf_size` only 21 of 56. Read the number from the device image after the build |
| Tags such as `</think>` in a file that an agent reads | the server turned them into real control tokens, and the model saw turns that never happened (`DEF-043`, repaired in `7def6ea50`) | tokenize the text of messages without control tokens. With another engine, count the control tokens of a request against the ones that the template writes ([BIB-504](bibliography/BIB-504.md)) |
| A product of 16-bit values in a library, with a matrix at an address that is not a multiple of 4 | oneDNN gives wrong values and no message | another path for such matrices, and tests with an offset of 2 bytes (`DEF-044`) |
| Weights aligned to 128 bytes, as the loader does it | a kernel for a large matrix takes 1.5 to 1.8 us longer than with weights at a multiple of 256 bytes | align large weights to 256 bytes |
| `queue.prefetch` for device memory | nothing: the driver handles only shared memory there | prefetch messages inside a kernel |
| Rows put into a list in the order in which the threads arrive | the last bits of the results change from run to run, because the rounding depends on the place of a row | sort the list before it is used |
| A state that one work-group overwrites while another one may still read it | wrong values, only sometimes, and the operator tests pass | the thread that reads the old values writes the new ones, after all its reads. If two groups need the same values, count the readers, and the last one writes ([BIB-493](bibliography/BIB-493.md)) |
| Fit and test on rows that are drawn at random from the same texts | neighboring tokens have nearly the same hidden state, so the test looks perfect | split by text, or better by kind of text |
| Strong single inputs taken out of a sketch | nothing changes as long as the input of the sketch still contains them | take them out on both sides |
| Random failures of a test that passes most of the time | they are taken for noise | fix the seed, repeat the test, and use the V1 adapter to provoke races |

The earlier effort also kept the memory of the card below 82 C because of possible transfer errors above that. Nobody verified that limit here. The benchmark prints the temperature, and 62 C was typical.

### Graphs that a backend keeps

A recorded graph keeps addresses, sizes and layouts, and no runtime checks at a replay that they still fit. PyTorch describes what happens then: if the memory was freed, a replay "can hit an illegal memory access", and if it belongs to new tensors, the replay "can corrupt the values seen by those tensors" ([notes](https://docs.pytorch.org/docs/2.16/notes/cuda.html#graph-memory-management)). Other projects use three guards. The first is to own the memory: PyTorch takes everything that a capture allocates from a private pool, which lives as long as the graph and all tensors made during the capture. The second is to compare addresses: the graph trees of PyTorch copy changing inputs to a fixed address, check the addresses of the weights at run time, and record again when one has changed ([documentation](https://github.com/pytorch/pytorch/blob/v2.16.0/docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md)). [vLLM](https://github.com/vllm-project/vllm/blob/6ddf09533610343abc106d27cc8370e9705d6737/vllm/compilation/cuda_graph.py#L393-L402), [SGLang on Intel cards](https://github.com/sgl-project/sglang/blob/b63cb83afa6856f33ccae05eeaa1560dd736d5ea/python/sglang/srt/compilation/xpu_piecewise_backend.py#L110-L119) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/cd49dcbf4497c3b81d82117033f08a19c7fa3e18/tensorrt_llm/_torch/compilation/piecewise_optimizer.py#L283-L290) compare the addresses of the inputs too, but only in a debug mode. The third is to let the object itself say that it is invalid: in Vulkan a command buffer becomes invalid as soon as anything that it uses is destroyed or freed ([specification](https://docs.vulkan.org/spec/latest/chapters/cmdbuffers.html#commandbuffers-lifecycle)), and Metal wants the buffers of an indirect command buffer named again for each run or kept in a residency set ([sample](https://developer.apple.com/documentation/metal/encoding-indirect-command-buffers-on-the-cpu), [residency sets](https://developer.apple.com/documentation/metal/mtlresidencyset)). SYCL and Level Zero leave all of this to the program. A command list must not be destroyed or changed while the card uses it ([`zeCommandListDestroy`, `zeCommandListUpdateMutableCommandsExp`](https://github.com/oneapi-src/level-zero/blob/61e3dd36d7ffe7ae23b2b9407f47d6056da31e12/include/ze_api.h)), and the memory behind a pointer is the business of the program. In the parts that we read, nobody looks at the layout of the data behind an address, because nobody converts weights in place after a recording. The tests of PyTorch are the model for ours: they record, then drop or change a tensor, and expect an error or a new recording ([example](https://github.com/pytorch/pytorch/blob/v2.16.0/test/inductor/test_cudagraph_trees.py#L3770-L3785)).

Rules for this backend, from the three defects of [BIB-494](bibliography/BIB-494.md):
- The key has two hashes over all nodes, one of the shapes and one of the addresses with the ids of the buffers, and next to it the counter of layout changes. Whatever else a kernel reads must be constant, or it must go into the key.
- Memory of the backend that a recorded launch reads is never freed or moved before the recording is. A block that is too small stays, and a larger one is added. If this ever needs too much memory, a graph can hold its blocks itself: `set_destruction_callback()` of the command graph runs when the recording is destroyed, and it is in the installed oneAPI 2026.2.
- The conversion of a weight in place counts as a layout change, and it must not happen while the queue records.
- A weight in another layout has more readers than the kernels made for it: reading back, copies, views, `GET_ROWS`, other graphs. Each of them needs the layout of the file or a check (`DEF-048`).
- Each new kind of such memory or layout gets a case in `tests/test-graph-replay`.

### Experts in RAM: the RTX 4070

The card has 12 GB, so the experts stay in RAM, a cache on the card holds a part of them, and the CPU computes a share of the misses at the same time (`--cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`). Measured on 2026-12-26 with `spec_bench.py --nvidia` (`MEASURED_LOCAL`):

- UD-Q4_K_XL with the DFlash-2 drafter, 190,000 tokens of context (`-c 204800`), tools, temperature 1.0, cache of 5200 MiB, 2 prompts per category: 72.7 tok/s without the CPU, 94.4 with a share of 0.5, 114.3 with 0.7 and 116.4 with 0.9.
- The same with `-ub 1024` and 4850 MiB, 3 prompts per category: 112.3 tok/s with a path limit of 0.25, 114.4 with 0.4 and 108.6 with 0.55, all with a share of 0.8, and 102.0 with 0.4 and a share of 0.95. The three limits do not differ by more than the noise.
- A prompt of 39,732 tokens: 497 tok/s with `-ub 512`, 801 with `-ub 1024`. `-ub 2048` does not start with 4350 MiB, `-ub 4096` not with 3200 MiB.
- With both cards in the board the 4070 has 8 lanes: 13.1 GB/s from RAM, against about 21 GB/s noted before. The build of 2026-12-21, with the same prompt and settings as then, loses most without the CPU share: 103.3 to 83.3 tok/s with 262144 tokens of context, 87.2 to 61.8 with 409600. With the CPU share it is 105.7 to about 96, and 96.9 to about 87.

## 11. For another model or another GPU

First of all, search for results with the same model on the same card, also from engines that you do not use. Look at their pull requests and changelogs, not only at papers. Here the first survey covered `llama.cpp`, vLLM, SGLang and engines for NVIDIA cards. Strata, with the same files on the same card, was found only in the third search. Arcane, which runs the same target file and publishes its rounds, was found in the fourth, in the repository of a single person. Their times per round would have been better references from the start than any projection.

Another model:
1. List the tensors with their types and sizes. Note what stays on the host.
2. Calculate the floor for a batch of 1 and for the batch of a verification. For a MoE model, count the distinct experts.
3. Check which weight types have a fast path for 1 and for 2 to 8 columns.
4. Check that the drafter was converted for this target, and measure its length on each kind of text.
5. Count the major page faults during decode.

Another GPU:
1. Measure the bandwidth for reads of random data (`mem-bench`), the cost of one dependent launch in a recorded graph (`submit-bench`) and the cost of a barrier. They decide whether bytes or launches limit the speed, and whether fusing kernels pays off.
2. Start with the defaults of the runtime and the driver. Take no environment variable from another card without a measurement.
3. Run the operator tests, then the noise test, then the first trace.
4. Reuse the method and the questions, not the numbers. The results for the RTX 4070 in [DEFECTS.md](DEFECTS.md) list what failed there and why, which is a good source of questions.

## 12. Keep the record

- A result goes into [STATUS.md](bibliography/STATUS.md) with its date, build and file. Failed attempts too.
- New knowledge with a source goes into an entry of the [bibliography](bibliography/README.md). Ids are never reused or renumbered.
- When a result contradicts an entry, add a dated correction line at the top of that entry.
- When a rule holds for the model and not only for one card, write it here, so that it is not lost with the next change of hardware.

The open ideas, in order, are at the end of [STATUS.md](bibliography/STATUS.md#open-ideas-in-order).
