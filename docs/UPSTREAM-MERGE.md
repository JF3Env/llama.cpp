# The merge of all branches, and what is still missing

`up/all` starts at upstream `9835ebd03` and merges every `up/*` branch. The branches stay as they are. It is no pull request. It shows two things: which branches do not work together, and what `master` of this fork has that no branch brings.

Rules:

- A change that `up/all` needs is a commit of its own, never part of a merge, so that it can be cherry-picked into a new branch. It gets a row in the first table.
- A conflict that a merge resolves gets a row in the second table, because a cherry-pick does not bring it.
- A row is done when its change is in a small branch that is tested alone and described in issue 35954.

## Commits on `up/all` that no branch has

| Commit | Change | Why | Where it goes | State |
| --- | --- | --- | --- | --- |
| `91c0eab56` | one copy of `test_mul_mat_src1_padded` | 1.9 and 2.3a both add it: no conflict in git, but it does not compile | the second of the two to be sent drops its copy | open |
| `8781fedd4` | `sched.get()` -> `get_active_sched()` for the inputs of the output matrix | 3.1 plus 3.4b: `llama-server` stops at an assert with the DFlash-2 drafter | 3.4b, on top of 3.1 | open |
| `54d518470` | `GGML_SYCL_DNN_DETERMINISTIC`, off by default | taken with its author from the open upstream PR 35259, not ours | none, wait for that PR | not ours |
| `c865cc5b0` | the same switch on by default | with `GGML_SYCL_F16=ON`, state save and load of `glm5-next` fails in 4 of 4 runs without it and passes in 4 of 4 with it. Costs about 1 % of the prompt speed | new branch after PR 35259 | tested |
| `ac377eaf5` | keep the oneDNN products | no gain: 2572 against 2595 tok/s in a prompt of 4096 tokens | nowhere, reverted by `dc50b1a01` | dropped |

## Conflicts resolved inside merges

| Merge | File | Resolution |
| --- | --- | --- |
| 1.8 | `ggml-sycl` | `-s ours`: the kernel chain holds the same commit and builds on it |
| 1.9 | `tests/test-backend-ops/gemm.cpp` | both groups of cases stay |
| 3.4a | `src/llama-context.cpp`, `src/llama-sampler.h` | the new branches of the `if` use `get_active_sched()`, both declarations stay |
| 3.4b | `src/llama-context.cpp` | `res->raw_logits` with `get_active_sched()` |

## What `master` has and no branch brings

From `git diff up/all master`, without documents and profiling tools. Eleven upstream commits are newer than the base of `master`, so a part of the difference is only that. "Gain" is measured or open, never assumed.

| Part | Where | Target | Gain |
| --- | --- | --- | --- |
| attention with row lists: staged tiles, tiles shared by turns, empty tiles skipped | `fattn-dpas.cpp` | B70 | `up/2.12-sycl-attention-row-lists`, on the fork, base `fd36a77cf` |
| oneDNN: deterministic products, products kept | `gemm.hpp`, `common.hpp` | B70 | see the first table |
| hyper-connections joined with the norm, the shared expert and the MoE sum | `fusion.cpp`, `dsv4-hc.cpp`, `binbcast.cpp` | B70 | the output of the hyper-connections with whole vectors is `up/2.15-sycl-hc-post-vec4`, on the fork. The sum of the experts (`up/2.13-sycl-moe-weighted-sum`, 2610 -> 2693 tok/s) is not sent: the open PR 36043 of another author does the same. Open: the joined kernels |
| delta net with its norm, gate and convolution window in one launch | `gated_delta_net.cpp`, `ssm_conv.cpp`, `norm.cpp` | B70 | open |
| rope and Walsh-Hadamard transform that write straight into the cache | `rope.cpp`, `fwht.cpp`, `set_rows.cpp` | B70 | open |
| lightning indexer that reads Q8_0 keys in place, on by default | `lightning-indexer.cpp` | B70 | `up/2.14-sycl-indexer-q8-keys`, on the fork. Open: the keys of a row list read without the GET_ROWS before |
| two block selections in one launch | `top-k-mask.cpp`, `topk-radix.cpp`, `topk-moe.cpp` | B70 | open |
| older single-expert kernels (ESIMD and reordered) | `dmmv.cpp`, `mmvq.cpp`, `esimd.hpp` | B70 | probably replaced by the expert tiles, to be checked |
| activations kept in Q8_1 (`GGML_SYCL_Q8_1_CACHE`) | `ggml-sycl.cpp` | B70 | open |
| recorded graphs found by a hash of all nodes | `ggml-sycl.cpp` | B70 | none here: 2 % slower prompts, equal rounds |
| plan of its own for each graph of a shared scheduler, small host inputs without a wait | `ggml-backend.cpp` | all | open |
| draft vocabulary (`--spec-draft-vocab`) | `common`, `llama-model.cpp`, `llama-context.cpp`, `dflash*.cpp` | all | none in this measurement: 346.8 against 346.9 tok/s |
| n-gram drafter with a suffix automaton (`ngram-suffix`) and recurrent states for the n-gram drafters | `common/speculative.cpp`, `common/common.h` | all | open |
| MTP drafter: stop at the product of the probabilities, one decode for several sequences | `common/speculative.cpp` | all | open |
| CPU path of the MoE cache, pinned experts, shared expert during the copies | `ggml-cpu.cpp`, `llama-moe-cache.cpp`, `common.cpp` | RTX 4070 | -2.7 % and -0.7 % per round |
| CUDA kernels: `fusion.cu`, `mmvq.cu`, `dsv4-hc.cu`, delta net, Q8_1 store and others | `ggml-cuda` | RTX 4070 | together 26.3 -> 21.9 ms per round, single parts open |
| `TCP_NODELAY`, shorter replay of the sampler for long prompts | `tools/server` | all | open |

`up/all` also has something that `master` lacks: a draft longer than the recurrent snapshots uses its checkpoint (3.11). `master` cuts the draft instead.

Upstream moved on after `9835ebd03`: #32458 takes the top-k candidates straight from the logits, a part of what 3.4b does. 3.4b has to be cut before it is sent.

## Speed

B70, UD-Q4_K_XL, K and V in Q8_0, both built with `GGML_SYCL_F16=ON`, `up/all` at `8781fedd4`. Drafter: DFlash-2 with `--spec-draft-p-path 0.25`, 48 greedy requests of about 540 tokens.

| | `up/all` | `master` |
| --- | --- | --- |
| prompt of 4096 tokens | 2595 tok/s | 3044 tok/s |
| answer without a drafter | 122 tok/s | 132 tok/s |
| round with the drafter | 11.66 ms | 10.12 ms |
| tokens per round | 3.41 | 3.10 |
| answer with the drafter | 344 tok/s | 347 tok/s |

With `GGML_SYCL_F16=OFF`, the published kernel chain reads the prompt at 1857 tok/s. The numbers in issue 35954 were measured that way.

With 2.12 and 2.13, `up/all` reads the prompt at 2693 tok/s, with the indexer switch at about 2850 tok/s.

With 2.12, `up/all` reads the prompt at 2610 tok/s, with the indexer switch at 2773 tok/s, against 3053 tok/s for `master`.

## Upstream in the master of the fork, 2026-12-27

Merge of `fd36a77cf` (25 commits), commit `982d749f4`.

| Change made for the merge | Why | Where it goes |
|---|---|---|
| `887b258e2`, `ggml-sycl.cpp`: the strided mat-vec kernel takes F32 inputs only | a strided BF16 weight with a BF16 input stopped at `GGML_ASSERT(src1->type == GGML_TYPE_F32)`; upstream has the same dispatch, the test came with #36014 | new branch, wanted upstream |
| the top-k search of #32458 inside `set_best_logits` | one search in place of two | 3.4b after its rebase |
| `fattn-dpas.cpp` of 2.12 on top of #34832 and #35447 | keeps the overlapped staging and the row lists | 2.12 after its rebase |

Checks, UD-Q4_K_XL, the old master against the merge:

| Check | Old master | Merge |
|---|---|---|
| B70, test-backend-ops | - | 28002 of 28002 |
| B70, prompt of 4096 tokens | 3054 tok/s | 3041 tok/s |
| B70, drafter, 48 prompts, about 540 tokens of context, greedy | 347.2 tok/s | 347.4 tok/s |
| B70, divergence from FP32, context 512, batches of 512 / 8 | 0.0107 / 0.0070 | 0.0098 / 0.0070 |
| B70, divergence from FP32, context 4096, batches of 512 / 8 | 0.0079 / 0.0079 | 0.0075 / 0.0067 |
| RTX 4070, test-backend-ops | - | 27177 of 27177 |
| RTX 4070, experts on GPU and CPU, drafter, 48 prompts, about 540 tokens of context, greedy | 26.42 ms per round | 26.46 ms per round |

Contexts of 100k and 400k tokens were not measured with the merge. The texts differ between the two versions (24 of 48 equal on the B70), each version repeats its own texts.

## Audit of the master of the fork, 2026-12-27

Compared with `master`: all local and remote branches, the uncommitted changes of all worktrees, and what each merge dropped. Found missing and added:

- 1.1a: `SQR`, `SQRT`, `SIN`, `COS`, `LOG` and `LEAKY_RELU` of rows that are not contiguous run on the card. The master gave them to the CPU.
- 1.1b: `ARGMAX` of a row with only NaN gave the index -1 below 8192 columns, now 0 as on the CPU.
- The ordered list of rows in `fattn-sparse.cpp` (off by default). The merge of upstream took the version with an atomic counter, whose order changes from run to run.
- Test cases of 1.4, 2.3a, 2.14, 2.16 and 6.1.

Dropped by the merge and not needed: our row lists in the XMX, tile and vector attention, the flat `CONCAT` and the `IQ4_NL` table helper, upstream has its own versions of all of them.

## New branches alone, on upstream `fd36a77cf`

B70, UD-Q4_K_XL, Q8_0 K/V, `GGML_SYCL_F16=ON`, prompt speed in tok/s, mean of two runs (32768 tokens: one run). The speed of the generation without drafter does not change (86 tok/s).

| Branch | Prompt | Upstream | Branch alone | Gain |
|---|---|---|---|---|
| 2.12 | 4096 | 2188 | 2462 | +12.5 % |
| 2.12 | 32768 | 1823 | 1884 | +3.3 % |
| 2.14 | 4096 | 2189 | 2237 | +2.2 % |
| 2.14 (upstream with the switch on) | 32768 | 1823 | 2097 | +15.0 % |
| 2.15 | 4096 | 2188 | 2239 | +2.3 % |
| 2.16 | 4096 | 2190 | 2215 | +1.2 % |

`test-llama-archs` fails for the MoE variant of `glm5-next` with plain upstream too (2 of 2 runs), PR 35259 corrects it.

## All branches together against the master of the fork

`up/all` = upstream `fd36a77cf` and all `up/*` branches. B70, UD-Q4_K_XL, Q8_0 K/V.

| Step added to `up/all` | Prompt of 4096 | Generation |
|---|---|---|
| 2.12, 2.13, 2.14, 2.15 | 2958 of 3048 tok/s | 122 of 134 tok/s |
| 2.16, 1.12, rows of skipped experts in 2.2 | 3050 of 3048 tok/s | 123 of 133 tok/s |

With the drafter, 3.12 included, short prompts with tools, sampled, 64 prompts in 2 interleaved blocks for each version:

| Version | Speed | Round | Mean accepted length |
|---|---|---|---|
| master of the fork | 325.0 tok/s | 10.57 ms | 3.06 |
| `up/all` | 325.4 tok/s | 11.23 ms (+5.4 %, 95 % interval +4.5 to +7.0) | 3.25 |

The difference of the accepted length is not significant (95 % interval -1 to +15 %).

Earlier numbers of this section (+8.7 to +17.9 % for a round) were wrong and are removed: `spec_bench.py` gave `--spec-draft-vocab 32768` to each binary that knows the option, so only the master ran with a cut vocabulary in the drafter. The script gives no such option any more.

The time of a round is the fair number: the texts differ, and so do the accepted tokens. All 27601 cases of `test-backend-ops` passed before 3.12 was added.

- `up/1.12-sycl-strided-mat-vec-f32`: a strided BF16 or F16 weight with an input that is not F32 stops at an assert, in upstream too.
- `up/2.16-sycl-conv-window-in-place`: on top of the open PR 35866 (cwriter), which does the same for one token. Send it only after that PR is merged.
- `up/3.12-dflash-graph`: a scale by 1.0 and an output that nobody reads kept the output search (2.9) and the DFlash kernels (2.10c) from the draft graph. No gain without these two.
- Prompts of the gated delta net: the open PR 35005 (cwriter) works on it. Compare it with our kernel first.

Open, from the kernel trace with the drafter (ms for each round, all branches against the master of the fork): gated delta net of a prompt with its convolution, norms and state copies; the scan of the output search (0.72 against 0.40); the full top-k of the target (0.20 against 0); 44 small copies from the host against 0.3.
Open without a drafter: 908 kernel launches for a token against 527, measured before 2.16. Many of them are the norms, gates and copies around the gated delta net.
