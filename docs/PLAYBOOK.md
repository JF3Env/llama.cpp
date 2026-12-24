# Playbook: making a MoE model fast on a GPU backend

This is the path taken to speed up Qwen4-35B-A3B on an Intel Arc Pro B70 with the SYCL backend. It is written so that someone else can repeat it with another model or another GPU. Each step says what to do, how to check it, and what went wrong here.

Measured results with their files are in [bibliography/STATUS.md](bibliography/STATUS.md). This file repeats only the numbers that teach something. Literature and derivations are in the [bibliography](BIBLIOGRAPHY.md).

Last update: 2026-12-24.

## The recipe in short

1. Fix the goal: model file, context, prompts, quality limits, and the one number that counts.
2. Build a binary that you can identify, and store its fingerprint with every result.
3. Measure the noise: the same build against itself.
4. Set up the quality check before you change code.
5. Calculate the floor: the bytes that one round must read, divided by the memory bandwidth.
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
| 2026-12-24 | benchmark with alternating sessions, trace of whole rounds, count of the distinct experts, count of the page faults | first reliable numbers: a mean of 174 tok/s for UD-Q4_K_XL with real prompts. A part of the time had been lost to the disk and to an old setting of the runtime |

## 1. Goal and rules

The goal here is more than 400 tok/s in decode for UD-Q4_K_XL (24.7 GB) with a server that runs with `-c 409600`: one request at a time, short prompts, the mean over prose, code and math prompts. UD-IQ4_XS (20.5 GB) is the control.

Rules that must not be traded for speed: native SYCL only, no weights with fewer bits, KV cache in Q8_0 or better, recurrent state in F32, no pruning of experts.

What does not count as progress:
- A projection. The entries hold many projections of 300 to 860 tok/s, and no run came close to one.
- Fewer registers, spills or launches, as long as no time goes with them.
- A gain on a small test only. One candidate was faster on a slice of 4 layers and 7.9% slower on all 40 layers ([BIB-058](bibliography/BIB-058.md)).
- A single run. On a busy host the same configuration gave 187.9 and 262.3 tok/s within 13 minutes.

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

### Check that the model is in memory

Qwen4 has an embedding table of 10.7 GiB that stays on the host. Each token reads 16 rows at random places. When the table is not in memory, each row is a separate read from the disk, and the GPU waits.

```sh
P=$(pgrep -f bin/llama-server | head -1)
awk '{print $12}' /proc/$P/stat    # major page faults so far: read it before and after a request
```

The count must not grow during decode. Here it did: 64 to 86 disk reads per round, and 28.7 instead of 23.0 ms per round for UD-Q4_K_XL. A count of zero is not a proof when the program prefetches the rows, because a page that is still being read counts as a minor fault. In that case compare with a run after `cat FILE > /dev/null` has loaded the file. The history of this problem is worth knowing:
- The ledger of the CUDA work already warned about it and had the rule "always pass `-lzm off` for this model" ([DEF-013](defects/DEF-013.md)). The warning was not carried over to the B70. The rule alone would not have been enough there: the kernel then swaps out parts of the server.
- [BIB-350](bibliography/BIB-350.md) found the page faults again and measured them. The fix loads the table before the model is copied to the card.
- Nobody counted the faults after the fix. The kernel drops the table while the model loads, and the fix also turned off the batched prefetch that would have helped.
- The lost time was then explained with slow kernels.

So check a fix by the condition that it should establish, here zero faults, and not only by the speed of one run.

## 4. Quality

"Lossless" is a result of a measurement. Speculative decoding keeps the output of the target model only if a token gets the same logits in every batch size, and that does not hold here: the text at temperature 0 changes with the draft length.

Keep two questions apart:
- Does a change of the code alter the result? Compare with the same model file on the CPU backend, or with the build before the change.
- Does a weight format lose quality? Compare with the model in full precision. That file is not on the machine so far.

Two things that others learned about this model:
- It amplifies every small change. With BF16 weights, a KV cache in int8 alone gives a mean divergence of 0.137, but a median of 0.003 ([651762 positions](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2)). So compare the median, the 99th percentile and the agreement of the best token, and measure a control with a harmless change next to it.
- Speculation without any loss needs kernels in which the result of a row does not depend on the number of rows. Two engines reach this by dividing the sum only along the input dimension, in the same order for 1 and for 8 rows ([Radiance, `gemm_mxfp4a8_gemv`](https://codeberg.org/StillDeadcode/radiance/src/branch/main/libr4d/README.md), [basalt](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md)). basalt states that its greedy text is then bitwise the same with and without a drafter.

Order of the checks:
1. Run the same binary twice. Their difference is the resolution of all later checks. oneMKL needs `MKL_CBWR=AUTO` to repeat a matrix product exactly, and the BF16 product of oneDNN is not exact from run to run either ([#33941](https://github.com/ggml-org/llama.cpp/issues/33941)).
2. Operators and architectures against the CPU backend: `profiling/intel/run.sh profiling/intel/validate.sh ops` and `archs`.
3. Kullback-Leibler divergence over the full vocabulary against saved logits:

```sh
llama-perplexity -m REFERENCE.gguf -f wiki.test.raw -c 4096 --chunks 4 --save-all-logits ref.kld
llama-perplexity -m CANDIDATE.gguf -c 4096 --chunks 4 --kl-divergence --kl-divergence-base ref.kld
```

4. The same tokens in batches of 1 and of 8, because speculative decoding verifies in batches.
5. A long context: hide several facts in about 395000 tokens and ask for them through `llama-server`.

The file with the saved logits takes 3.8 GiB for 4 chunks of 4096 tokens. `llama-perplexity -c 409600` would need about 379 GiB of host memory, so test the long context through the server.

State on 2026-12-24: for the current build there is one part of step 1. Six sessions of the same binary gave the same text in 12 of 12 greedy requests, so the output repeats as long as the batches have the same shape. The other steps are open. For earlier states of the code there are operator and architecture tests that passed, and one perplexity run each (3.7670 at the start of the work, 3.7868 for `c008`, 3.7521 with the recurrent state in F32). Until they are done, write "not established" and not "KL = 0".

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

| Target | Dense | Per expert and layer | 8 tokens | Floor at 510 GB/s |
|---|---|---|---|---|
| UD-IQ4_XS | 2.11 GB | 1.62 MiB | 4.2 GB | 8.3 ms |
| UD-Q4_K_XL | 2.44 GB | 1.99 MiB | 5.0 GB | 9.9 ms |

The drafter is not included. The floor tells you when to stop working on kernels, and whether the goal is possible at all. Today the drafter gives 2.15 tokens per round on prose, 5.07 on code and 4.99 on math, a mean of 4.07. With these lengths 400 tok/s need rounds of 10.2 ms. The floor of UD-Q4_K_XL is 9.9 ms, and the drafter adds roughly 0.6 ms, so even perfect kernels end near 390 tok/s. For this goal faster kernels alone are not enough: it also needs more accepted tokens or fewer bytes.

Then ask how close to the floor others get. A round has a part that reads weights and a fixed part for small kernels, launches and waits:

$$T = \frac{B}{\eta W} + T_0$$

| Symbol | Meaning | Unit |
|---|---|---|
| $T$ | time of a round | s |
| $B$ | bytes read in a round by target and drafter | GB |
| $W$ | nominal bandwidth of the card | GB/s |
| $\eta$ | share of the bandwidth that the large kernels reach | - |
| $T_0$ | time that does not depend on the bytes | s |

Two published runs of the engine basalt with this model, a DFlash-2 drafter of the same layout and blocks of 8 give both unknowns: 6.5 ms per round on an RTX 5090 with 1792 GB/s ([changelog](https://github.com/jesdga95/basalt/blob/main/docs/changelog/0.7.1.md)) and 29.8 ms on a DGX Spark with 273 GB/s ([report](https://github.com/momokokong/Qwen4-35B-A3B-Dflash2-TC-v1)). With 24 to 32 distinct experts per layer the result is $\eta$ = 0.71 to 0.77 and $T_0$ = 2.0 to 2.8 ms. For UD-Q4_K_XL on the B70 (5.4 GB with the drafter, 608 GB/s) this means (`DERIVED`):

| State | ms per round | tok/s with 4.07 tokens per round | with 10% more tokens |
|---|---|---|---|
| today | 23.0 | 174 (measured) | 191 |
| as good as basalt | 14.0 to 14.8 | 275 to 291 | 302 to 320 |

At 14 to 15 ms per round, 400 tok/s need 5.6 to 5.9 tokens per round. The fastest published result on a card of the same class fits this estimate: 272 tok/s on a Radeon AI PRO R9700 with 640 GB/s, with another 4-bit format and the same drafter ([STATUS.md](bibliography/STATUS.md#measured-by-others-on-this-model)). So much is left to gain, but a goal of 400 tok/s is beyond everything published for such a card. That should be said at the start.

The plain path shows where to look. Without a drafter, UD-IQ4_XS reads its weights at 59% of the nominal bandwidth, all waits included (7.4 ms per token in older single runs), and basalt reaches 55% on the RTX 5090. In a round of 8 tokens the same backend falls to 34%, and basalt to 37 to 42%. The loss is in the path for several tokens, not in the card.

### Work or wait

`profiling/intel/kernel-trace.cpp` writes the start and the end of every kernel and copy to a file, and `kernel-trace.py` sums them up per round.

```sh
KERNEL_TRACE=out.tsv LD_PRELOAD=$PWD/kernel-trace.so llama-server ...
profiling/intel/kernel-trace.py out.tsv --marker gated_delta_net --per-round 30
```

- The times of the kernels are exact. The gaps are not, because tracing adds about 9.7 us to each launch: a round of 21 ms became 68 ms. So take the round time from a run without tracing: `waiting = round without tracing - busy time of the trace`.
- The marker must be a kernel that runs a fixed number of times per round. This model has 30 gated delta net layers.
- The busy counter of the driver (`drm-cycles-ccs`) stays near 97% whatever happens, because the driver keeps the engine active. It cannot show waiting time.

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

1. Waiting time on the host: disk reads, synchronizations, graphs that are built again in each round.
2. Launches: a small kernel that depends on the one before costs about 1.7 us on the B70, whatever it computes.
3. Bytes that are read twice, for example an expert once per token instead of once per batch.
4. The efficiency of the large kernels.

## 6. Speculative decoding

A round drafts up to 7 tokens, verifies 8 positions in one batch, and keeps the accepted prefix and one more token.

- Give the drafter the features that it was trained on. This drafter needs the input of the attention block of five target layers. A GGUF without the key `dflash.target_feature_tap = attn_input` still runs, but it gave 1.65 instead of 5.28 tokens per round on a GSM8K prompt. Convert it with `convert_hf_to_gguf.py --target-model-dir <target>` and check the key. `--override-kv` does not repair an old file.
- Measure each kind of text. The same drafter keeps 4.47 tokens per round on code and 2.12 on prose.
- Every verified token costs bytes, because it brings new experts. For UD-Q4_K_XL on prose the floor is about 8.0 ms for 4 tokens and 9.7 ms for 8.
- A shorter draft is a cheap test for text with low acceptance (`--spec-draft-n-max`). It also shortens the block that the drafter sees. That is harmless only if the drafter looks back: check `dflash.attention.causal = true` in the GGUF file. The drafter used here has it, so its first tokens stay the same, apart from rounding. For another model and drafter, [PR #35503](https://github.com/ggml-org/llama.cpp/pull/35503) reports a loss.
- Do not search for the most probable draft. A draft counts only up to its first error, so the greedy walk through the candidates is better ([BIB-474](bibliography/BIB-474.md)).
- Look for a better drafter file before you train one or tune around a weak one. A file with the same layout needs no change of the code and cannot change the answers. Prefer comparisons by a second group: one author measured gains of 4 to 10% for an own drafter, and another group found 1 to 2% on other prompts ([BIB-475](bibliography/BIB-475.md)).
- A smaller draft vocabulary (`--spec-draft-vocab`) never changes the output, but tokens outside of it can never be drafted. The list is a range of token ids. It covers 83 to 95% of the tokens, depending on the text.
- Compare with no speculation at all. On prose, DFlash-2 with UD-IQ4_XS reached 103.6 tok/s, and plain decoding had reached 133 to 137 tok/s in older single runs.

## 7. What worked

| Change | Effect | Why | Evidence |
|---|---|---|---|
| Small kernels of the layers fused, faster expert kernels | plain decoding from 88 to 137 tok/s | launches per token went from about 2380 to 834, and the large kernels take less time | single runs, UD-IQ4_XS |
| Drafter converted with the right features | 1.65 to 5.28 tokens per round | the drafter saw the inputs of its training | one GSM8K prompt |
| `c008` to `w09`: each distinct expert decoded once per batch, hyper-connection and gated delta net kernels for several tokens | 25.3 to 20.9 ms per round | fewer bytes and fewer launches for batches of 8 | alternating sessions, UD-IQ4_XS |
| Batched prefetch of the rows of the embedding table | 28.7 to 23.9 ms per round when the table is not in memory | 128 reads at once instead of one after the other | one session each, UD-Q4_K_XL, real prompts |
| Level Zero V2 adapter | -6% time per round | it is the default for this card, and an old setting had turned it off | alternating sessions, needs one more run |
| No recorded graph | -4% time per round | not known | alternating sessions, needs one more run |
| Radix kernel for top-k with more than 4 results | 1587 to 25 us for 40 of 248320 values | the scan-and-merge kernel is only good for a few results | test of the single operator, one run |

## 8. What did not work, and why

| Attempt | Result | Lesson |
|---|---|---|
| Preload of the embedding table before the model is copied | most pages are often gone again when decoding starts | check the condition that a fix should establish |
| Uncached L2 hint for weight loads | expert kernel 2.4 times slower, 130 to 91 tok/s | a cache hint for "read once" data can cost the bandwidth of the memory controller |
| `GGML_SYCL_MMID_SCHED=0`, the other path for the expert down projection | 3.6% slower | an upstream result for all expert tensors together did not hold for one of them |
| Server threads only on performance cores | no effect | the host work of one round runs on about one core |
| Repairing two "regressions" of 35 to 55 tok/s (fast top-k, graph slots) | no effect in alternating sessions | they were differences between single runs |
| Attention kernel with one staging step | 27% slower for each call | |
| 128 registers forced on wide kernels | spills, slower | the compiler had a reason for the large register file |
| Choosing kernels by their spill count | no relation to the speed | time every variant |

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
| A speed test on text that repeats itself | the same experts and table rows come back, so it is too fast | use real prompts |

The earlier effort also kept the memory of the card below 82 C because of possible transfer errors above that. Nobody verified that limit here. The benchmark prints the temperature, and 62 C was typical.

## 10. For another model or another GPU

Another model:
1. List the tensors with their types and sizes. Note what stays on the host.
2. Calculate the floor for a batch of 1 and for the batch of a verification. For a MoE model, count the distinct experts.
3. Check which weight types have a fast path for 1 and for 2 to 8 columns.
4. Check that the drafter was converted for this target, and measure its length on each kind of text.
5. Count the major page faults during decode.

Another GPU:
1. Measure the bandwidth and the cost of one small dependent launch (`submit-bench`). They decide whether bytes or launches limit the speed.
2. Start with the defaults of the runtime and the driver. Take no environment variable from another card without a measurement.
3. Run the operator tests, then the noise test, then the first trace.
4. Reuse the method and the questions, not the numbers. The results for the RTX 4070 in [DEFECTS.md](DEFECTS.md) list what failed there and why, which is a good source of questions.

## 11. Keep the record

- A result goes into [STATUS.md](bibliography/STATUS.md) with its date, build and file. Failed attempts too.
- New knowledge with a source goes into an entry of the [bibliography](bibliography/README.md). Ids are never reused or renumbered.
- When a result contradicts an entry, add a dated correction line at the top of that entry.
- When a rule holds for the model and not only for one card, write it here, so that it is not lost with the next change of hardware.

The open ideas, in order, are at the end of [STATUS.md](bibliography/STATUS.md#open-ideas-in-order).
