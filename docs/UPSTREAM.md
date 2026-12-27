# Plan: sending this work to ggml-org/llama.cpp

Goal: every change of this fork that is useful for upstream arrives there as a small, tested and measured pull request. Every commit that upstream does not have belongs to one row below. Maintainers decide what they take, so a refused row is a valid end state and gets its reason in the table.

States: `todo`, `ready` (branch, tests and text exist), `open`, `merged`, `refused`, `not needed` (upstream has it already).

## Rules that shape the plan

- One logical change per pull request. One open pull request at a time until the first one is merged, also no drafts ([CONTRIBUTING.md](../CONTRIBUTING.md), [AGENTS.md](../AGENTS.md)).
- The user approves each push for a pull request and each text before it is public, and must be able to explain the change without an agent. The text says truthfully how AI was used.
- A bug fix needs a reproducible case and a test that fails before the change. A change for speed needs numbers with and without it, on the newest upstream code.
- A large or new pattern (part 2 from 2.2 on, 3.1, 3.2, 5.2, part 6) needs an issue first, in which the maintainers agree with the direction.
- Nothing private, no paths of this machine, ASCII only.

## Phase 0: the base line

1. Build upstream `master` for the B70, with the same compiler and options as our build.
2. Measure it with `profiling/intel/spec_bench.py` against our build: UD-Q4_K_XL without and with the DFlash-2 drafter, short prompts and 400,000 tokens of context, `GGML_SYCL_ENABLE_GRAPH` 0 and 1. If a mode or an option does not exist upstream, write that down in place of a number.
3. Run `test-backend-ops` and `test-graph-replay` of this fork on the upstream build. Each failure decides if a row of part 1 is a real upstream bug or `not needed`.
4. Put the numbers here, then sort part 2 by gain per changed line.

Done when: the table of part 1 has a yes or no for each defect and part 2 has a measured base line.

Seen on 2026-12-26 with upstream `5595b906d` on the B70: `test-backend-ops` stops at `POOL_2D` (1.2), then at `IM2COL` with a BF16 output (`im2col.cpp:146`, #35496 of somebody else covers it). 

Speed of UD-Q4_K_XL on the B70 without a drafter, `llama-bench -fa 1 -lzm off -p 4096 -n 128 -r 2`, one card, tok/s:

| Cache | Upstream: prompt, answer | This fork: prompt, answer |
|---|---|---|
| F16 | 1178 to 1181, 87.1 | 3303, 133.1 |
| Q8_0 | 1158 to 1161, 86.0 | 3040 to 3054, 133.6 |

With the drafter (`dflash-v9`, Q8_0, up to 7 tokens), K/V in Q8_0, greedy, prompts of about 500 tokens without tools, `spec_bench.py real --blocks 1 --prompts 3`:

| Build | tok/s | ms per round | tokens per round |
|---|---|---|---|
| Upstream, graphs off | 160.1 | 29.8 | 3.60 |
| Upstream, graphs on | 154.1 | 30.2 | 3.49 |
| This fork, graphs on, `--spec-draft-vocab 0 --spec-draft-p-path 0.25` | 411.9 | 10.3 | 3.46 |

One block with 18 requests for each build. The tokens per round are about equal, so the gain is the time of a round. This build of upstream compiled its kernels at run time, ours before it for `bmg_g31`. Upstream built like ours gives the same: 159.4 tok/s against 412.2 in 2 blocks, prompt 1,146 to 1,176 tok/s, answer 86 to 87 tok/s (one run of 78). The upstream build ran with `SYCL_CACHE_PERSISTENT=0`: with 1 it stops with a segmentation fault in `libsycl` (`PersistentDeviceCodeCache::getItemFromDisc`). The cause is not known.

Behind 400,000 tokens of context, without tools, greedy, `--blocks 1 --prompts 4`, both builds for `bmg_g31`:

| Build | tok/s | ms per round | tokens per round |
|---|---|---|---|
| Upstream, graphs off | 88.2 | 50.4 | 3.48 |
| This fork, graphs on, `--spec-draft-vocab 0 --spec-draft-p-path 0.25` | 369.5 | 11.0 | 3.38 |

Upstream read the 400,000 tokens with 366 to 368 tok/s, this fork with 2,082 to 2,084. It also had 2.94 page faults from the disk or the swap in each round, this fork 0.01, and what they cost is not known.

The upstream builds above had `GGML_SYCL_F16=OFF`, the default, and ours had it `ON`. With `ON` for both, upstream `9835ebd03` reads the prompt of 4,096 tokens with F16 K/V at 2,182 tok/s (`OFF`: 1,177). The answer stays at 86 to 87 tok/s, and at 28.4 ms per round with the drafter. Compare builds with the same setting only. Behind 400,000 tokens upstream with `ON` has 92.3 tok/s, 48.9 ms per round, 3.63 tokens per round and 0.03 page faults in each round, and reads the context at 673 tok/s.

## Work on one row

1. Search upstream again for open and merged work on the topic. If somebody has it, the row becomes `not needed`, or we test and comment there after the user agreed.
2. New worktree and branch `up/<nr>-<topic>` from the newest upstream `master`. Do not cherry-pick without reading: most commits build on code that upstream does not have. Take the present state of the code, and only what the topic needs.
3. Remove what only this fork needs: links to BIB and DEF numbers, switches for experiments, helpers with one user.
4. Test: the new test fails without the change and passes with it; `test-backend-ops` for the device; `test-llama-archs`; for shared code also CPU and CUDA builds; `test-graph-replay` when recorded graphs are touched.
5. Quality: KL divergence against the state before with `llama-perplexity` for a changed kernel, greedy text for a change that must be exact.
6. Speed: `llama-bench` at least 3 alternating runs per build, plus one model that does not use the change, to show no loss there. Report the numbers as measured, with hardware and driver.
7. Review the diff with `skills/code-review/SKILL.md`. Target below 400 changed lines, tests not counted. Split the row (2.2a, 2.2b) if it is larger.
8. Write the text with the template of upstream, show diff and text to the user, wait for the approval, push the branch to the fork, open the pull request.
9. Answers to reviewers also go through the user. After the merge: bring upstream into our `master`, delete the branch and the worktree, set the state here, start the next row.

## Branches

Each `up/*` branch is small enough for one review, builds and passes its tests alone, and is on top of upstream `9835ebd03` or of the branch it depends on. Issue [35954](https://github.com/ggml-org/llama.cpp/issues/35954) lists the pushed ones with what they do and what was measured. A branch is not a pull request: only one of those is open at a time.

| Branch | On top of | State |
|---|---|---|
| `1.1a-sycl-unary-strides`, `1.1b-sycl-supports-op`, `1.1c-sycl-launch-ranges` | upstream | pushed |
| `1.2-sycl-pool-f16` | upstream | open: [35919](https://github.com/ggml-org/llama.cpp/pull/35919) |
| `1.3-sycl-onednn-16bit-alignment`, `1.4-sycl-soft-max-masked`, `1.8-sycl-weight-layouts`, `1.9-sycl-padded-activations` | upstream | pushed |
| `2.1-sycl-vector-attention-long-rows`, `2.3a-sycl-dense-fp32-xe2` | upstream | pushed |
| `3.1-small-batch-graphs`, `3.2-key-range-mask`, `3.3-qwen4exp-gpu-graph`, `3.5-dflash-path-probability`, `3.7-server-saved-prompts`, `3.8-chat-control-tokens`, `3.9-mlock-host-ranges` | upstream | pushed |
| `3.4a-shared-sampler-node`, `3.11-server-draft-checkpoint` | upstream | pushed |
| `3.4b-logits-on-demand` | `3.4a` | pushed |
| `3.2b-block-key-table` | `3.2` | pushed. No gain alone; with the kernel chain 193 to 273 tok/s behind 100,000 tokens |
| `2.10b-dflash2-ops` | upstream | pushed, part of `2.10c` |
| `2.3b-sycl-dense-joined` | `2.3a` and `1.8` | pushed |
| `2.2-sycl-moe-tiles`, `2.4-sycl-attention-few-tokens`, `2.5-sycl-delta-net`, `2.6-sycl-hyper-connections`, `2.8-sycl-block-select`, `2.10a-sycl-attention-heads`, `2.9-sycl-output-search`, `2.10c-sycl-dflash` | the one before, first `2.3b` | pushed |

`2.8` also needs `3.2`, and `2.10c` needs `2.10b`. On the B70 with the drafter, greedy, UD-Q4_K_XL, the whole chain gives 162 to 278 tok/s behind 500 tokens and 127 to 198 behind 100,000. Its logits are as near to a CPU run as those of upstream: the same best token in 933 of 1170 outputs against 936. The sum of the kernel chain is the present state of `ggml/src/ggml-sycl` in this fork without the experiments. In numbers of this table `3.11` is the checkpoint of the server, not the row on documentation in part 3.

## Order

The first pull request is a repair from part 1 which phase 0 shows to be real upstream: 1.2, 1.3, 1.4 are the smallest ones. It builds trust, and it cannot be refused for the lack of a benchmark. Then 1.5 to 1.8, because the kernels of part 2 rely on them. Then part 2 by measured gain. Rows of part 3 that do not depend on SYCL (3.6 to 3.10) can go between them when a review waits for a decision.

Dependencies: 2.4, 2.5, 2.6, 2.8 need the ESIMD helpers of 2.3. 2.2 needs 1.6 and 1.8. 2.7 has no use alone and is divided over the rows that need it. 2.10 needs 2.3 and 2.4. 2.9 is useful only with 3.4. 3.1 brings its gain only with 1.7. 4.2 and 4.3 need 4.1.

## Part 1: wrong results and crashes of the SYCL backend

The numbers of open upstream work were seen on 2026-12-26.

| Nr | Topic | Commits | Proof | Compare with | State |
|---|---|---|---|---|---|
| 1.1 | `supports_op` and wrong results, one pull request per op family | `08ec0feaf` | `test-backend-ops` on Arc and on an integrated GPU | #35770, #35355, #35496 | ready: `up/1.1a` to `up/1.1c` |
| 1.2 | F16 input of the pooling ops | `0045476d4` | upstream's own `POOL_2D` cases stop the program (`pool.cpp:117`), all pass after it | - | open: [35919](https://github.com/ggml-org/llama.cpp/pull/35919), branch `up/1.2-sycl-pool-f16` |
| 1.3 | oneDNN and 16-bit matrices at odd addresses | `59d81259c` | 7 of 3533 `MUL_MAT` cases fail before, one of them is upstream's own; 0 after it | #34417 | ready: `up/1.3-sycl-onednn-16bit-alignment` |
| 1.4 | masked values in `soft_max` get exactly zero | `b7a3b3781` | 2 new `SOFT_MAX` cases with `-inf` fail before, 243 of 243 pass after it | - | ready: `up/1.4-sycl-soft-max-masked` |
| 1.5 | fusions whose inputs are gone | `7f07e4d7e` | no failure on upstream: `test-llama-archs` passes 4 of 4 runs. The normal allocator gives the GLU the memory of the gate, never that of the input. The race of `7f8a44658` was only in our own kernel, the matcher of upstream refuses a state that is the cache itself | - | not needed alone, goes with the fusions of 2.6 |
| 1.6 | greedy answers that change from run to run | `9d1ccba0e` `77d5342a9` `2a6135f94` | upstream gives 6 different answers in 6 runs of a prompt of 2,665 tokens. The cause there is oneDNN, not the order of the rows: 24 of 24 repeated `MUL_MAT_ID` cases have the same bits. `set_deterministic(true)` gives 1 answer in 8 runs and costs 5 % of the prompt speed | #33941, #35259 | done by others: #35259 has the same repair. The order of the rows goes with 2.2 |
| 1.7 | recorded graphs: found by all nodes, row buffers, changed layouts | `040eb8359` `8e09d4470` `bd70d5f36` `d00531512` | `test-graph-replay`; speed with changing batch sizes | #34643 | todo |
| 1.8 | layout of a weight for its other readers | `64006950a` `77d3a2d49` | 59 of 232 cases of `test-graph-replay` fail on upstream, also without recorded graphs. No effect on normal use found: the expert cache gives right text | #34070, #35569 | ready: `up/1.8-sycl-weight-layouts` |
| 1.9 | padded activations with reordered weights | - | 4 of 18 new `MUL_MAT` cases give NaN before (Q4_0, Q8_0, Q4_K, Q6_K with 3 tokens), 0 after it | - | ready: `up/1.9-sycl-padded-activations` |

Upstream finds a recorded graph by the address of its first node and records it after 8 equal calls (`GGML_SYCL_GRAPH_RECORD_THRESHOLD`), and recording is off by default. So 1.7 must be written again for upstream, and its gain there is unknown.

## Part 2: speed of the SYCL backend

The direction of this part is asked in [issue 35954](https://github.com/ggml-org/llama.cpp/issues/35954), open since 2026-12-26. Read the answers there before a pull request of this part.

Gains are ms per round with the drafter and short prompts, from the [playbook](PLAYBOOK.md#speed-trail). They were measured on our code, one after the other, and are not promises for upstream.

| Nr | Topic | Commits | Measured here | Compare with | State |
|---|---|---|---|---|---|
| 2.1 | vector attention without unrolled loops for long rows | `2fc906ce0` | kernel 1.2x to 2.2x on UHD 770 | #34832, #35447 | ready: `up/2.1-sycl-vector-attention-long-rows` |
| 2.2 | MoE blocks on the systolic array: a tiles, b shared expert, c choice of the experts | `28e44a5e0` `849ab9299` `25cea6ce3` `0ec375ecc` | a 20.2 to 17.4, b 14.4 to 13.8 | #33717, #32961 | ready, about 2200 lines in one step: `up/2.2-sycl-moe-tiles` |
| 2.3 | dense matrices on Xe2: a ESIMD helpers and FP32 kernel, b joined launches | `189a2584a` `d00498c1f` `a29b47f16` `1c1fdf2f1` `0ffdf7727` `c2ca5621e` | a KL 0.0164 to 0.0105, same time | #32604 | a: ported to upstream for 2 to 8 tokens, local branch `up/2.3a-sycl-dense-fp32-xe2`; 28.3 to 27.8 ms per round with the drafter there. With one token it is 5 % slower than the kernels of upstream, so that case stays with them. b: todo |
| 2.4 | attention for up to 8 tokens | `7f65744da` `1e3b6fe10` `ee68f90b7` `36b4786a3` `88924b79e` `fc780dbb6` | 12.2 to 11.9, then 11.0 to 10.7 together with 2.3b | #34832, #35447 | ready: `up/2.4-sycl-attention-few-tokens` |
| 2.5 | delta net and its convolution window | `8de14c456` `7cea44c8a` `ba64b8664` | 13.8 to 13.4 | #35005 | ready: `up/2.5-sycl-delta-net` |
| 2.6 | hyper-connections | `595cb02d8` `3703f5830` | 11.9 to 11.3 together with 2.7 | - | ready: `up/2.6-sycl-hyper-connections` |
| 2.7 | kernels for each number of tokens, shared helpers and checks of the fusions | `ee8ee409a` `ef8402b87` `8f855b105` `8655290af` | see 2.6 | - | divided over the branches that need it |
| 2.8 | block selection of the sparse attention | `60cc886fa` `91358ce5e` `fb08ad82b` `58ee2216b` `52acd0c59` | part of the gain for long contexts | #35256 | ready, its gain comes only with 3.2b: `up/2.8-sycl-block-select` |
| 2.9 | best tokens without the logits of the whole vocabulary | `15d5f9c1a` | 18.8 to 16.4 | - | ready, no gain measured in the chain: `up/2.9-sycl-output-search` |
| 2.10 | layers and pair scores of the DFlash drafters | `0535995b2` `8e41d8d18` `9035f10d7` | part of 12.55 to 10.81 with tools at 400k | #35918, #35740 | ready: `up/2.10a`, `up/2.10b`, `up/2.10c` |
| 2.11 | no wait for the work of other contexts | `0aeaa6936` | see 2.10 | #35865 | todo |

A checkpoint commit (`0ec375ecc`, `ba64b8664`, `3703f5830`) holds several topics, and later commits rewrote most of its code. It stands in the row of its main topic. When all rows are done, compare the remaining diff of `ggml/src/ggml-sycl` with upstream, so that nothing of a checkpoint is lost.

## Part 3: llama, common and server

| Nr | Topic | Commits | Compare with | State |
|---|---|---|---|---|
| 3.1 | graphs of small batches stay | `ae1072d21` `cc9859578` `2f5694481` | #31156, #35280 | ready: `up/3.1-small-batch-graphs` |
| 3.2 | qwen4exp: one block selection, lists of cells, table of pooled keys | `faaf21b98` `0ab2fd02c` `203a60727` `c7c59623b` `d2addc82a` `475d6aa35` | #34959, #33873 | ready: `up/3.2-key-range-mask`, `up/3.2b-block-key-table` |
| 3.3 | qwen4exp: embedding rows gathered on the CPU, input on the card | `ec52573b2` | #34015, #33976 | ready: `up/3.3-qwen4exp-gpu-graph` |
| 3.4 | samplers on the device: one node for all rows, with a grammar, kept over requests | `175663a3f` `5e3ef90fe` `66b0ee4f6` `dd5ee8fa1` | #30196 | ready: `up/3.4a`, `up/3.4b` |
| 3.5 | DFlash drafts cut by the probability of their path | `8f065afb7` `c0278f8c2` `31e6a4852` | #35503 | ready: `up/3.5-dflash-path-probability` |
| 3.6 | states that an n-gram drafter needs, checkpoint for a recurrent drafter | `a6de4a165` `a2e150b8d` `9bf62f816` | - | todo |
| 3.7 | server: saved prompts, wake-ups, copies of the prompt | `0d358f86a` `e1319816b` `60b5aed78` | - | ready: `up/3.7-server-saved-prompts` |
| 3.8 | control tokens inside of chat messages | `7def6ea50` `5d6d8c9e8` | - | ready: `up/3.8-chat-control-tokens` |
| 3.9 | `mlock` only for host ranges | `73a34836f` | - | ready: `up/3.9-mlock-host-ranges` |
| 3.10 | host buffer for the MoE cache with mmap | `fb87a36f7` `b68c85237` | #28223, #35485 | not sent: #28223 makes the same change, and `-lm dio` or `--moe-cache-fit` already pin the experts on upstream |
| 3.11 | right defaults in the documentation, goes with 1.7 | `ead6ac8fd` | - | todo |

## Part 4: F16 state of the gated delta net

| Nr | Topic | Commits | State |
|---|---|---|---|
| 4.1 | ggml, CPU and refusal in the other backends | `87954ab50` `1b691ff79` `51051291d` | todo |
| 4.2 | CUDA | `9025891b5` `113431b81` | todo |
| 4.3 | SYCL | `a1682767b` `9c13b1c4d` | todo |

## Part 5: CPU

| Nr | Topic | Commits | State |
|---|---|---|---|
| 5.1 | IQ4_XS dot product with VNNI | `618a22be0` `8fd810a2e` | not sent: the kernel alone is 22 % faster and exact, but a model gains nothing (Qwen3-0.6B on an i5-12600K, 6 threads: prompt 702 to 697 tok/s, answer 121.5 to 123.0). Local branch `up/5.1-cpu-iq4-xs-vnni` |
| 5.2 | fused MoE path for the CPU share of the expert cache | `25cbeef19` | todo |

## Part 6: CUDA (RTX 4070)

About 11,800 lines, not part of the B70 work, so it comes last. Later clean-ups rewrote the earlier commits: each row takes the present code and is divided by kernel family.

| Nr | Topic | Commits | State |
|---|---|---|---|
| 6.1 | matrix products | `2ab1f76da` `897527754` `c4936941e` `8b72fb951` `82ec715d4` `50ccbd7e8` `6dd1f497a` `2ce51f75b` `1cdb48aa5` `d1ef1765a` `52df9a0b6` `4694032c5` `67b9ac1ca` `a6c0883f8` `9afd763c9` `dc1f92f90` `71ea19a27` `40407b44c` `ca60c9197` `189fb852f` `edb0eaf50` `aa54284aa` `c336191ea` `ba807e279` `d2f3b1931` `1b15d1bfa` `0aaff9dbd` `f4c12ca4a` `fff555680` `3171240fc` `138db68f9` `7a494984e` `af3307eaa` | todo |
| 6.2 | copies of the q8_1 activations | `3abcc3749` `c24a23948` `93a19dfb9` `f1f8093fb` `1ed7727d0` `e7b26076b` `bede86d85` `d4ad3b191` `e5395e4be` `f9f8c08e4` `33f76de54` `572ebbcd5` `6353d7aa7` `96432096e` `7eac13717` | todo |
| 6.3 | delta net, convolution, hyper-connections, norms and small ops | `07c8c8e0b` `7828abb9b` `360d3e215` `7592284dc` `e00ba46c6` `ab65392be` `aa3d86260` `09cc8a2aa` `565e386be` `86462e104` `c84eac3e1` `3fbd4b470` `c2abd9b8b` `3fb536ede` `fc8d2668a` `590a14425` `2eb736522` | todo |
| 6.4 | attention, indexer and top-k | `28608d298` `c52f6316b` `0b5f7d5a2` `36178c2da` `2706359be` `95d72a608` `d36c5ba39` `c6b6a10f5` `3d2c88b9f` `de2eba17d` `17eb95c52` | todo |
| 6.5 | MoE and the expert cache | `ed3ba7b78` `cdf72f030` `eab8ab1de` `69209b0e6` `f3c5fc7b4` `c9dc6fbdb` `daa1804c4` `e10bac10d` `a470be544` `6c128d1f6` `b6a8e3f6a` `33f0c43ef` | todo |
| 6.6 | size and number of the kept graphs | `2e40c11a2` `ff96c6af0` `4719370d3` | todo |

## Not for upstream

Research notes, measurement tools and results of this fork: `4c3917a65` `2ae315679` `3cc91bd68` `c7f2a96b6` `b4a67c60c` `c28c0f057` `22b6a92ac` `c0cd4c1c3` `65a1d07d9` `ee5ed5f02` `fb3e323d0` `b11ee0bc6` `71f345d69` `15c64b459` `b160988dc` `4f069ab58` `7a236c3ae` `57cdd1f68` `daa129397` `2eb6c4019` `559120068` `4d2132a5b` `3c4a75dc7` `1059988ab` `c2360045d`


Code that stays here for now, with the reason:

- The reduced draft vocabulary (`--spec-draft-vocab`): the token ranges are fixed for one vocabulary and the value travels through a `kv_override`. The fastest settings do not use it (`0`).
- The `ngram-suffix` drafter: it copies and scans too much in long contexts (`DEF-040`). It needs that repair and a measured gain first.
