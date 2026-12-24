# Playbook: making a MoE model fast on a GPU backend

This is the path taken to speed up Qwen4-35B-A3B on an Intel Arc Pro B70 with the SYCL backend. It is written so that someone else can repeat it with another model or another GPU. Each step says what to do, how to check it, and what went wrong here.

Measured results with their files are in [bibliography/STATUS.md](bibliography/STATUS.md). This file repeats only the numbers that teach something. Literature and derivations are in the [bibliography](BIBLIOGRAPHY.md).

Last update: 2026-12-24.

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

## 1. Goal and rules

The goal here is more than 400 tok/s in decode for UD-Q4_K_XL (24.7 GB) with a server that runs with `-c 409600`: one request at a time, short prompts, the mean over prose, code and math prompts. UD-IQ4_XS (20.5 GB) is the control.

Rules that must not be traded for speed: native SYCL only, no weights with fewer bits, KV cache in Q8_0 or better, recurrent state in F32, no pruning of experts.

What does not count as progress:
- A projection. The entries hold many projections of 300 to 860 tok/s, and no run came close to one.
- Fewer registers, spills or launches, as long as no time goes with them.
- A gain on a small test only. One candidate was faster on a slice of 4 layers and 7.9% slower on all 40 layers ([BIB-058](bibliography/BIB-058.md)).
- A single run. The first run after a start can be far too slow: the same old build gave 184.5 tok/s in its first run and 258.8, 263.5 and 262.5 in the next three.

The opposite mistake is as easy. An old peak of 262 tok/s was called noise here, because a second run of the same configuration had given only 187.9. Four new runs of the old build showed that the peak is real and that the low value was the first, cold run. So repeat an old number before you reject it.

## 2. Setup and build

The tools are in `profiling/intel`, with their own [README](../profiling/intel/README.md). The build runs in a container that holds the compiler and the GPU runtime.

```sh
podman build -t localhost/llama-sycl-dev:latest -f profiling/intel/Containerfile profiling/intel
profiling/intel/run.sh env JOBS=8 profiling/intel/build.sh bmg   # ahead of time for the B70, into build-sycl-bmg
profiling/intel/run.sh env JOBS=8 profiling/intel/build.sh jit   # compiled by the driver at the first start, into build-sycl
```

- Use the ahead-of-time build for measurements. With the JIT build the first run also measures the compiler.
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
- `synth` accepts a fixed number of drafted tokens, so every variant does the same rounds. Its text soon repeats itself and hits the same experts and the same rows of the embedding table. Use it to compare the runtime, not to state a speed.

Rules that came out of mistakes:
1. Run one session that you throw away. The first session was up to 30% slower than the following ones.
2. Compare the same build with itself first. Here the difference was 0.7%, so a claimed gain of 1% needs more sessions.
3. Compare variants block by block and give an interval, not only a mean.
4. Look for time that does not belong to the code: disk reads, clock, memory temperature, other programs. The next section shows a case that made each round 25% longer. The column `other cores` of the benchmark must be near 0. Here it was never below 1.46, because of a [driver loop](bibliography/STATUS.md#a-driver-loop-keeps-the-host-busy).
5. Say which prompts you used. Published lengths for the same kind of drafter are 5.4 to 5.8 tokens per round on GSM8K and 3.5 on the math prompts of SPEED-Bench.
6. Make sure that the test takes the path of a user. A logit bias, and `ignore_eos` is one, turns the short sampling path off and copies 7.9 MB of logits in each round.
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

The count must not grow during decode. This table failed in three ways before it was right, and each way teaches something:

1. A mapped file. The kernel dropped its pages while the model was loaded, although memory was free. The first repair loaded the table early and turned off the batched prefetch. Nobody counted the faults afterwards, so nobody saw that most pages were gone again: 64 to 86 disk reads per round, 28.7 instead of 23.0 ms. The lost time was then explained with slow kernels. Check a fix by the condition that it should establish, here zero faults, and not only by one speed.
2. `-lzm off` with the old code. The kernel swapped out parts of the server itself.
3. Host memory of SYCL that the GPU reads. It is called pinned in many texts, but the xe driver does not pin it. The kernel moved the whole table to the swap space, and the GPU waited up to 20 s for it ([BIB-479](bibliography/BIB-479.md)).

What works: the CPU copies the few rows of a batch (9 KB for 8 tokens) into an input tensor, and the table stays in the memory of the process. Test it with pressure: run the benchmark while another program takes most of the free memory. The time per round went from 38.8 to 21.0 ms in this test and from 20.75 to 20.21 ms without pressure.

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
5. A long context: hide several facts in about 395000 tokens and ask for them through `llama-server`.

The file with the saved logits takes 3.8 GiB for 4 chunks of 4096 tokens. `llama-perplexity -c 409600` would need about 379 GiB of host memory, so test the long context through the server.

State on 2026-12-24, mean divergence with 16 chunks of 512 tokens (error of the mean 0.0004 to 0.0006):

| Build | Batch of 8 | Batch of 512 |
|---|---|---|
| before the expert tiles | 0.0160 | 0.0102 |
| with the expert tiles, commit `22b6a92ac` | 0.0164 | 0.0104 |
| with the dense kernel in FP32, commit `189a2584a` | 0.0105 | 0.0094 |
| commit `15d5f9c1a`, with the repaired window of the convolution | 0.0105 | 0.0093 |
| with the kernels of the evening, commit `7f65744da` | 0.0088 | 0.0101 |

So the tiles gave speed without a larger error, and the dense kernel lowers the error of the verify batches at the same speed. Such a change is worth keeping too, but call it a gain in quality. Step 1 failed from the expert tiles on and passes again since `7f8a44658`, with and without the drafter. The kernels that were joined in the evening did not make the verify batches worse.

The test must take the path that the server takes. With a drafter, tokens stay pending and are replayed into the recurrent state by the next batch, and then other kernels run, such as the joined one of the delta net. `llama-perplexity` does this only if `n_rs_seq` is set, for example by a small library that is loaded in front of it. On this path, in batches of 8, the error fell from 0.0184 for the code before this work to 0.0102 for commit `15d5f9c1a` and 0.0085 with the kernels of the evening. Step 4: `test-llama-archs` passed 12 times with each adapter (commit `7f07e4d7e`, before the tiles). Step 5 is open. About 3% of the positions still have another best token than the reference, so do not write "KL = 0" or "lossless" about the output.

What step 1 taught here:
- The benchmark had printed lines like "same text in 5 of 48 requests" for hours before anybody asked why. A comparison of two builds says nothing about the text as long as one build does not agree with itself.
- One of the two faults gave wrong values: a state was overwritten while another thread could still read it. All operator tests passed with it, also when they were made to provoke it. Only the model showed it.
- Equal texts count only for the path that they took. The builds before the tiles already contained this fault, and all of their 1034 pairs of texts were equal. But each of these runs had a drafter, and then the faulty kernel does not run. So repeat the test with and without a drafter.
- Compare batches of 8 with batches of 512 first. It took one test to see that only long batches were affected ([BIB-481](bibliography/BIB-481.md)).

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

Launches have a floor too. A launch that reads memory costs 1.1 to 1.3 us more than its reads, and a round has more than 1000 of them. So estimate a kernel as `bytes / 595 GB/s + 1.2 us`. What a real kernel takes above this estimate is arithmetic or a stall. The table shows the largest share of the bandwidth that one launch can reach (`DERIVED`):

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
| kernels as good as in basalt, Strata or Arcane, full drafts | 13.9 to 14.5 | 301 to 314 |
| the same, drafts that end early | 10.6 to 11.5, 12.3 to 13.3 and 13.0 to 14.1 | 325 to 352 |
| floor, full drafts | 8.9 | 491 |
| floor, drafts that end early | 7.0, 8.1 and 8.6 | 533 |

A second engine gives nearly the same answer. Strata, which is also written in SYCL, spends 10.45 ms on a round with 5 verified tokens of UD-IQ4_XS on the same Arc Pro B70 ([BIB-485](bibliography/BIB-485.md)). That is 64% of the bandwidth for reads. The third one, Arcane, runs the same UD-Q4_K_XL file on the same card and publishes its rounds and rows: 15.0 ms with 7.1 verified tokens, which is 61% ([BIB-487](bibliography/BIB-487.md)). Three teams end at 61 to 66%.

The last build here uses 62 to 63%, so it has reached this range. 400 tok/s need 73 to 76%, or with kernels at 61 to 66% 14 to 23% more tokens per round than now. The fairest published comparison is Arcane with 277.9 tok/s for UD-Q4_K_XL, the mean of three short prompts for code, math and prose. The highest published results with a stated prompt on cards of this class are 299.9 tok/s (Strata, UD-IQ4_XS, long prompts about a program) and 272 tok/s on a Radeon AI PRO R9700 with 640 GB/s ([STATUS.md](bibliography/STATUS.md#measured-by-others-on-this-model)). A release note of Strata also names a peak of 324.3 tok/s, without the text. A goal of 400 tok/s for one request is beyond everything published for such a card. That should be said at the start.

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
- The start of a request is in the tree too: the copy of the recurrent state to the host, the first token, short batches of the prompt. Divide such a line by the number of requests, not by the rounds.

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
2. Launches: a kernel that depends on the one before costs 1.1 to 1.3 us on the B70 in a recorded graph, whatever it computes, and 1.5 to 2.1 us without a graph. If the number of registers per thread changes from one kernel to the next, add 0.75 us in a chain ([BIB-476](bibliography/BIB-476.md)). Whether the same number for all kernels helps the model is not decided: small kernels lose with 256 registers, and the first test had too much noise ([BIB-488](bibliography/BIB-488.md)).
3. Bytes that are read twice, for example an expert once per token instead of once per batch.
4. The efficiency of the large kernels.

## 6. Speculative decoding

A round drafts up to 7 tokens, verifies 8 positions in one batch, and keeps the accepted prefix and one more token.

- Give the drafter the features that it was trained on. This drafter needs the input of the attention block of five target layers. A GGUF without the key `dflash.target_feature_tap = attn_input` still runs, but it gave 1.65 instead of 5.28 tokens per round on a GSM8K prompt. Convert it with `convert_hf_to_gguf.py --target-model-dir <target>` and check the key. `--override-kv` does not repair an old file. Public GGUF files can lack the key too, for example the one of dymoo with blocks of 16. Then convert the `safetensors` file.
- Measure each kind of text. The same drafter keeps 4.47 tokens per round on code and 2.12 on prose.
- Every verified token costs time. It brings 2 to 5 new experts per layer, which is 0.3 to 0.6 ms at the full bandwidth. Here a token costs 0.71 +- 0.02 ms, in another engine on this card 0.83 to 0.87 ms ([BIB-487](bibliography/BIB-487.md)). It decides how long a draft should be. It comes from a fit over the requests of a benchmark with several draft rules, with a constant of its own for each request, and with the number of new graphs as a second value. Without that second value a part of the graphs hides in the price of a token. An older estimate from two runs, one of them without a drafter, said 1.0 ms and was wrong.
- End the draft where the probability of its whole path falls below a limit. On prose 63% of the drafts get the first token right and only 11% the fourth, so most rows are wasted. Measured with one limit of 0.25 for all texts: +12% on prose, +2% on code, -2% on math, +2.1% on the mean ([BIB-489](bibliography/BIB-489.md)). The first replay had promised +3 to +9%, because it did not know the cost of new graphs. With that cost it gives +2.0 to +3.3%. This cost is nearly gone since then. With the present times the replay gives +6 to +7%, and no other limit is more than 0.5% better than 0.25. A limit for each single token was as good on prose and code.
- Do not teach the limit during the answer. A calibration that learns the real chance of the drafted tokens was not better than the fixed limit in the replay: it needs 20 to 40 rounds, requests of one kind hardly differ, and even the best limit for each request would add only 1 point ([BIB-489](bibliography/BIB-489.md)).
- Compare the probabilities of the drafter with what really happens before you set a limit. This drafter is too sure: paths to which it gives 0.25 are right in 11% of the cases.
- Record the hidden states of real drafts once, and try a new rule in a replay on the CPU before you write it. First let the replay repeat the recorded run: it must give the same tokens and the same number of accepted tokens. Here it showed in one day that four ideas are not worth a build: another path through the candidates, a draft length from the running mean of the accepted tokens, a tree on top of the limit, and a limit that calibrates itself. Then measure the time model of the replay as well. With assumed times its answer was two to three times too high.
- A longer draft helps only where the whole draft is often right. All 7 tokens are right in 40% of the rounds on code, in 66% on math and in 3% on prose. In a replay a second block with the present drafter gives +3 to +5% speed if a further row costs 0.71 ms, and nothing if it costs 1 ms. The fast kernels end at 8 rows, so a further row costs about 1.1 ms now ([BIB-492](bibliography/BIB-492.md)). Look up the largest batch of the fast kernels before you plan a longer draft.
- More accepted tokens are not more speed. A drafter for blocks of 16 accepts 26% more tokens on math questions with 15 instead of 7 drafted ones, and its author measured 23% less speed. A trained drafter that raised the accepted tokens from 4.37 to 7.07 on another model was 3.6% faster in one engine and 9.3% in another ([BIB-492](bibliography/BIB-492.md)). Compare milliseconds and tokens together.
- A shorter draft is a cheap test for text with low acceptance (`--spec-draft-n-max`). It also shortens the block that the drafter sees. That is harmless only if the drafter looks back: check `dflash.attention.causal = true` in the GGUF file. The drafter used here has it, so its first tokens stay the same, apart from rounding. For another model and drafter, [PR #35503](https://github.com/ggml-org/llama.cpp/pull/35503) reports a loss. One shorter length for all texts is no solution: 5 instead of 7 drafted tokens cost 4 to 9% in the replay, because code and math lose more than prose gains.
- Do not search for the most probable draft. A draft counts only up to its first error, so the greedy walk through the candidates is better ([BIB-474](bibliography/BIB-474.md)). In the replay no other rule for the path was better either.
- Look for a better drafter file before you train one or tune around a weak one. A file with the same layout needs no change of the code and cannot change the answers. Prefer comparisons by a second group: one author measured gains of 4 to 10% for an own drafter, and another group found 1 to 2% on other prompts. The winner of a public contest promised 15.9% more tokens per round and gave 2.4% on the prompts used here ([BIB-475](bibliography/BIB-475.md)). A drafter shines on the kind of text it was trained on. Six groups that fine-tuned a drafter for this model, with 3500 to 30000 answers, gained 0.4 to 3% on English, code and math, and one of them lost 5% on code and math when it was served ([BIB-475](bibliography/BIB-475.md)). So compare their files first. They show what a run of your own could bring, before you write any answers and features to the disk.
- A smaller draft vocabulary (`--spec-draft-vocab`) never changes the output, but a token outside of it is a certain rejection. So the share of the text that the list covers multiplies the chance of every drafted token. The list here was a range of token ids that covers 91.6% of the answers, and nobody had counted it. Twice as many ids gave 5% more tokens per round and 7.4% more speed, all tokens gave 11% and 8.4%, which is more than any drafter file that was compared has gained ([BIB-482](bibliography/BIB-482.md)). Count the coverage on answers of the target before you accept a short list.
- An approximation in the drafter is harmless, because the target checks every token. In the target it needs a proof. For the output head there is one: a copy of the matrix with 2 bits per weight, after a random rotation, has an error with a known width, so one can tell which tokens may still win and score only those exactly ([BIB-486](bibliography/BIB-486.md)). Test the copy for the drafter by all candidates that the selector gets, not only by the best one: 99.2% for the best token went together with 92.5% for all 16.
- A tree of drafts does not need more rows than a chain. A second candidate for an unsure position can take the place of a row at the end, which is rarely reached. Another engine gained about 4% this way ([BIB-487](bibliography/BIB-487.md)). In the replay a tree brings 3% here, but only 0 to 1 point when the draft already ends by the probability of its path.
- Compare the whole path of the drafter with its bytes too. A larger draft vocabulary is worth its reads only if the kernel of the output head runs near the bandwidth.
- Compare with no speculation at all. With the `w09` code plain decoding was probably faster on prose than the drafter. Now the drafter gives 153.3 tok/s on prose, 171.5 with the path limit, and plain decoding 128.7.
- Compare the drafters that you have in one run. MTP with 2 or 3 tokens gives 167 tok/s on prose, more than full DFlash-2 drafts and less than drafts with the path limit, and 203 to 221 on the mean against 272 and 277. An old calculation had said that DFlash-2 is 15% faster on prose.

## 7. What worked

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
| Radix kernel for top-k with more than 4 results | 1587 to 25 us for 40 of 248320 values | the scan-and-merge kernel is only good for a few results | test of the single operator, one run |

## 8. What did not work, and why

| Attempt | Result | Lesson |
|---|---|---|
| Preload of the embedding table before the model is copied | most pages are often gone again when decoding starts | check the condition that a fix should establish |
| Embedding table in host memory of SYCL, read by the GPU | stalls of up to 20 s | host memory of SYCL is not pinned on the xe driver |
| One persistent kernel with barriers instead of many launches | a barrier over all work-groups costs 2.5 to 5 us, a launch in a recorded graph 1.0 to 1.3 us with its work | measure the barrier first; published gains came from another vendor |
| The same dense kernel as a gain in speed | 17.3 to 17.5 ms per round, although about 200 launches were gone | the estimate compared a kernel alone with a kernel in the model, and it forgot the drafter |
| 32 kept graphs instead of 8, against graphs that are built again | 13.8 to 14.1 ms per round, with the same texts | before you keep more of something, count how often it could be used again. The cache only grows within a request, so the same graph never comes back there, and at the next request the context dropped all of them. The log of one run was enough to see it. With the samplers kept and the right key for the recordings the same 32 graphs help |
| One block selection for all sparse attention layers, with the old key of the recordings | 13.38 to 13.75 ms, although the card had less to do | a second fault can hide the gain of a good change. When a change that must help makes things slower, look for the reason with a profile before you drop it |
| Larger steps for the cache size in the graphs, alone | 12.23 to 12.27 ms | the attention read the empty cells too. The step helps requests with new shapes, and the new kernel took away its price |
| Each core reads only one of the four streams in the down projection of the hyper-connections | 11.7 to 17.3 us instead of 9.3 | the traffic from the L2 cache to the cores was not the limit. A sum over several groups costs more than reading the inputs in every group |
| The same number of registers per thread in all kernels | 15.62 instead of 15.80 ms per round, inside the noise; taken back until a better test | the expected gain, 0.26 ms, was calculated only after the test. The two builds wrote different texts, and that alone changes a round by more |
| Prefetch of the next matrix into the L2 cache as a launch of its own | the kernel behind it saves 2.2 and 6.1 us, the prefetch costs 4.6 and 15.7 us | a prefetch takes as long as a read. It pays only inside a kernel that leaves the memory bus idle |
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

## 9. Traps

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
| Recordings that are dropped after 120 s without use (`GGML_SYCL_GRAPH_EVICTION_TIMEOUT`) | after a longer pause the next request records all its graphs again. A benchmark without pauses does not see it | a larger value, there are only 64 places anyway. Not measured yet ([BIB-491](bibliography/BIB-491.md)) |
| A new sampler on the device for each request | the context drops all graphs, also the ones that fit | keep the sampler while the parameters stay the same |
| A launch with fewer groups than the card has cores | the other cores have no work: 18.0 us with 16 groups, 14.4 us with 32 | at least as many groups as cores ([BIB-493](bibliography/BIB-493.md)) |
| A speed test on text that repeats itself | the same experts and table rows come back, so it is too fast | use real prompts |
| A memory test with constant data | the card compresses it and shows more than 1 TB/s | random data and a check of the sum |
| Waiting in a kernel with a plain block load in a loop | the kernel hangs: the compiler moves the load out of the loop | an atomic load |
| Integer divisions in a kernel by values known only at run time | slow | calculate them on the host, or use shifts and multiplications |
| Waiting for each load before the next one | the L1 cache gives 74 to 87 bytes per clock with one load in flight and 216 with two | read everything that a thread needs at its start |
| A fusion that checks its inputs only while the graph is planned | wrong results at random. The matchers run again at compute time, and the meta backend never plans fusions | check at compute time that no output overlaps an input that is still needed ([BIB-481](bibliography/BIB-481.md)) |
| Data for a library call in memory that is reused after the call | oneMKL reads the sizes of a grouped product later, and a recorded graph reads them again in each replay | memory that lives as long as the graph |
| Blocks of the memory pool freed in another order than they were allocated | the pool is a stack, so a block in use is given out again | free in the reverse order |
| The kernel property `grf_size` on ESIMD kernels in an ahead-of-time build | it is ignored, and the kernels get 128 registers, which made the expert kernels 1.7 to 3.9 times slower ([intel/llvm #12704](https://github.com/intel/llvm/issues/12704)) | use `maximum_registers`: all 65 kernels that asked for 256 registers with it got them, with `grf_size` only 21 of 56. Read the number from the device image after the build |
| Weights aligned to 128 bytes, as the loader does it | a kernel for a large matrix takes 1.5 to 1.8 us longer than with weights at a multiple of 256 bytes | align large weights to 256 bytes |
| `queue.prefetch` for device memory | nothing: the driver handles only shared memory there | prefetch messages inside a kernel |
| Rows put into a list in the order in which the threads arrive | the last bits of the results change from run to run, because the rounding depends on the place of a row | sort the list before it is used |
| A state that one work-group overwrites while another one may still read it | wrong values, only sometimes, and the operator tests pass | the thread that reads the old values writes the new ones, after all its reads. If two groups need the same values, count the readers, and the last one writes ([BIB-493](bibliography/BIB-493.md)) |
| Fit and test on rows that are drawn at random from the same texts | neighboring tokens have nearly the same hidden state, so the test looks perfect | split by text, or better by kind of text |
| Strong single inputs taken out of a sketch | nothing changes as long as the input of the sketch still contains them | take them out on both sides |
| Random failures of a test that passes most of the time | they are taken for noise | fix the seed, repeat the test, and use the V1 adapter to provoke races |

The earlier effort also kept the memory of the card below 82 C because of possible transfer errors above that. Nobody verified that limit here. The benchmark prints the temperature, and 62 C was typical.

## 10. For another model or another GPU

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

## 11. Keep the record

- A result goes into [STATUS.md](bibliography/STATUS.md) with its date, build and file. Failed attempts too.
- New knowledge with a source goes into an entry of the [bibliography](bibliography/README.md). Ids are never reused or renumbered.
- When a result contradicts an entry, add a dated correction line at the top of that entry.
- When a rule holds for the model and not only for one card, write it here, so that it is not lost with the next change of hardware.

The open ideas, in order, are at the end of [STATUS.md](bibliography/STATUS.md#open-ideas-in-order).
