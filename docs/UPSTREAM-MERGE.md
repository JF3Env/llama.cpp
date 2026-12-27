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
| attention with row lists: staged tiles, tiles shared by turns, empty tiles skipped | `fattn-dpas.cpp` | B70 | +1.6 % prompt speed, branch `up/2.12-sycl-attention-row-lists`, merged, 4912 of 4912 attention tests pass |
| oneDNN: deterministic products, products kept | `gemm.hpp`, `common.hpp` | B70 | see the first table |
| hyper-connections joined with the norm, the shared expert and the MoE sum | `fusion.cpp`, `dsv4-hc.cpp`, `binbcast.cpp` | B70 | trace of a batch of 512: output of the hyper-connections 10.4 -> 5.1 ms, sum of the experts about 12 -> 3.3 ms. The sum is written as `up/2.13-sycl-moe-weighted-sum`, not built |
| delta net with its norm, gate and convolution window in one launch | `gated_delta_net.cpp`, `ssm_conv.cpp`, `norm.cpp` | B70 | open |
| rope and Walsh-Hadamard transform that write straight into the cache | `rope.cpp`, `fwht.cpp`, `set_rows.cpp` | B70 | open |
| lightning indexer that reads Q8_0 keys in place, on by default | `lightning-indexer.cpp` | B70 | the existing switch `GGML_SYCL_LIGHTNING_INDEXER=1` alone gives +6 % prompt speed (2610 -> 2773 tok/s), the kernel for Q8_0 keys is open |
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
