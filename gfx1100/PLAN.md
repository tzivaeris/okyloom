# Okyloom: an engine for AMD Radeon cards

Okyloom, from the Greek ωκύς (swift): a fast local inference engine for AMD Radeon cards, companion to Eidoloom. RDNA3 first (the card we have), then RDNA4, RDNA3.5 and RDNA2, each tested by people who own one before it is called supported.

Built on llama.cpp (MIT, tag b13595, `upstream-b13595`). Target: AMD RDNA3 (gfx1100, 1101, 1102: RX 7900 XTX/XT/GRE,
7800 XT, 7700 XT, 7600), which the newer engines leave out. Our changes stay in their own commits on top of upstream,
so a newer llama.cpp can be taken in by rebasing them.

## What it adds
1. Works at once: one archive with the ROCm 7 libraries it needs, no ROCm on the system, the gfx110x fixes applied.
2. Card, RAM and SSD: the model is placed by the memory there is. Adds what llama.cpp lacks today: RAM as a level
   between the disk and the card under direct I/O (today every miss past the card goes to the disk), and prefetch of
   the experts likely next. RAM held for the model must give way when the system needs it, so a large model does not
   make the machine fragile.
3. Kernels for RDNA3: where a measured step is slow on the 7900 XTX, our own HIP kernel, one at a time,
   each against the one it replaces.
4. Tested as an agent engine: every release through a coding-agent benchmark with Eidoloom, not only tok/s.
5. One button in Eidoloom's Tools & setup.

## Steps
0. This repository, the gfx110x fixes, `gfx1100/build.sh`. (done)
1. Build and check against the current llama.cpp-b13595 server: same tok/s writing and reading on Mistral 5 Nano and Qwen4
   (`llama-bench`, and the speed probe on a 4K and a 32K prompt). 
2. Routing traces (LLAMA_MOE_CACHE_TRACE) from real agent tasks; a three-level replay (card, RAM, disk) on the CPU.
3. The "model bigger than RAM" baseline without a download: Mistral under systemd-run -p MemoryMax=40G/30G/20G,
   -lm mmap, direct I/O on and off.
4. RAM level and prefetch in src/llama-moe-cache.cpp, only if 2 and 3 show a gap; measured against 3.
5. Kernel profile on the 7900 XTX (rocprofv3): where decode and prefill spend their time; our kernels where it pays.
6. Packaging: an archive with the ROCm libraries (done: `gfx1100/pack.sh`), the Eidoloom item.

## How each change is judged
Writing and reading tok/s on Mistral 5 Nano and Qwen4 against the step before, 3 runs each, nothing else on the card;
correct output (the same text at temperature 0 on a fixed prompt set); and before a release, the coding-agent benchmark.

## Licence
llama.cpp is MIT; its LICENSE stays. Our changes are MIT too.

## What the profile of Qwen3.8-Flash-Next says (2026-12-23)

`GGML_CUDA_OP_PROFILE`, RX 7900 XTX, IQ3_XXS, 14 GB of experts cached:

- **Writing** is bound by the number of kernels, not by their work or by missing experts: about 2200 launches a token, most of them 20 us
  with a wait after each. With every expert on the card a token would still take 22.5 ms. Next: fuse the shared expert (gate, up, GLU,
  down, its gate, sigmoid, product, sum: 8 launches a layer) and the hyper-connection gates.
- **With a drafter** the missing experts do matter: 4 to 6 tokens at a time ask for more of them, and the device copies them at about 15 GiB/s
  while the link does 20 to 26. Computing part of them on the CPU needs the host calls, which are still off for HIP.
- **Reading** 14K tokens took 10 s, of which 2.7 s waited for experts to be uploaded. Done: see below. What is left, by operation: the expert
  products 2.4 s, flash attention 0.9 s, linear attention 0.6 s, the hyper-connections 0.6 s.
- HIP graphs: find what ROCm keeps after a graph is destroyed, or update graphs in place.

## Uploads while the card computes (2026-12-23)

- The experts of the next split are uploaded on a second stream (`ggml_backend_sched_upload_ahead`), into two slots kept for the whole graph.
  Flash-Next reads 32K tokens at 1680 instead of 1350 tok/s, Mistral 5 Nano at 1960 instead of 1600; the text at temperature 0 is the same.
  `LLAMA_EXPERTS_AHEAD=0` turns it off. `GGML_SCHED_AHEAD_SPLITS` says how many splits early (3, see "Reading long prompts").
- A whole tensor in one copy beats sparing the experts already on the card: those left 40,000 small copies a pass.
- The slots take room from the cache: prompts under 1,400 tokens read 2 to 5% slower. Smaller slots (half a tensor at a time) may win that back.
- Not done when the experts are read from the model file (`-lm mmap` with direct I/O).

## Why the card stalled

- `hipHostMalloc` memory is not pinned: it is shared memory registered with the driver (fmm.c, `HSA_USERPTR_FOR_PAGED_MEM`). When Linux swaps or
  moves one page of it, the driver stops all queues until everything is mapped again (`svm_range_restore_work` in the kernel log).
  Reproduced with 50 GB of cached files: one start in three swapped 32 GB, took 231 s instead of 78 and read at 36 tok/s.
  Direct loading and an emptied file cache: no swapping in 5 starts out of 5. Another program that fills the RAM later can still cause it.
- The scratch pool was not part of the plan and kept its old buffers: the card reached 24.3 of 24.5 GB on the first long prompt. The pool now frees
  what a larger buffer replaces when less than 1 GB would be left (`GGML_CUDA_POOL_MIN_FREE_MIB`), and a drafter gets 1 GB more margin.

## The ready archive (2026-12-23)

- `gfx1100/pack.sh` builds in `build-pack` (`PORTABLE=1`: AVX2 instead of this processor, no OpenMP, no paths of the machine inside) and
  collects the libraries by following what each one asks for. HIP opens `libamd_comgr.so.3` by itself, and that one asks for `libLLVM`.
- `gfx1100/compat.cpp` answers the few newer glibc and libstdc++ names, so it asks for glibc 2.34 and GCC 12's libstdc++. Started on
  Debian 12 (glibc 2.36), Debian 13 and Ubuntu 24.04; Ubuntu 22.04 follows from the versions asked for and has not been tried.
- 8 of 8 models pass `bench/smoke.py` from the archive (`OKYLOOM=.../okyloom`). Reading 26K tokens, archive against the build here:
  Qwen3.6 3180 and 3200 tok/s, Flash-Next 1640 and 1550 to 1635, with the same text.
- Not tried: a card other than the RX 7900 XTX, and a real machine with integrated graphics beside the card.

## Writing Qwen3.8-Flash-Next (2026-12-23)

- A small launch costs about 2.5 us inside a HIP graph (2,200 empty kernels more made a token 5.6 ms longer). Fused so far: the
  hyper-connection mix (6 to 2), the gated shared expert (4 to 1), the copies of an expert's three tensors (3 to 1).
- A kernel that waits for each load is bound by the latency of the memory: the first version of the mix took 141 us, with all loads of a
  step issued before the first use 44 us.
- The bus is full: one kernel copies from RAM at 25 GB/s, more blocks, wider loads or other kinds of host memory change nothing. Only fewer
  misses help. With a drafter they were a third of each step.
- The cache in the compute buffer held 82% of the experts of 4 layers while the other 44 had 26% of theirs. Now layers move from every
  group until the shares are about equal: the hit rate went from 84.0 to 88.6%, a step from 52 to 47 ms.
- Not worth it: the copies on a side stream next to the cached experts (`GGML_CUDA_CACHE_SIDE_STREAMS=1`, `LLAMA_MOE_CACHE_TWO_PASS=1`), sampling
  on the device (1%).
- Next: gate and up of the shared expert have different types and are not fused, alpha and beta of the linear attention in one product,
  a smaller margin with a drafter (1 GB gives 4%), experts of the next draft fetched while the drafter runs.

## Speed in a chat of an agent (2026-12-24)

24 coding tasks, twice, Qwen4 35B-A3B from the same file through Ollama and through Okyloom, showed what the speed runs had missed:

- With 128K of context the model still fits on a 24 GB card with 1.2 GB to spare, but not with the margin of 2 GB, so Okyloom set up its cache of
  experts for nothing: 70 tokens a second instead of 92. A model that fits wholly now needs half the margin. 70 requests of up to 100K tokens
  in 8 minutes: the memory in use stayed the same and no reply was slow.
- Every prompt of more than 31 tokens overwrote the experts in the compute buffer, so each tool result cost 0.1 to 0.2 s and the first tokens
  after it were slow. Prompts of up to 1024 tokens leave them alone now (`LLAMA_MOE_CACHE_BORROW_KEEP`): Mistral 5 Nano reads the turns of
  a chat 15% faster and writes 6% faster, Qwen3.8-Flash-Next writes 4% faster.
- Measure turns of a chat (20 to 2,000 new tokens, 120 written) beside long prompts and long replies.

## Experts of the next layer, ahead of time (2026-12-24)

The router of a layer, given the residual of the layer before (the mean of its normed streams), names two thirds of the experts that will be missing.
They are copied while the device computes: Qwen3.8-Flash-Next with its MTP drafter writes 8 to 10% faster (a step 47 to 43 ms), without it 3%, and the
text and its probabilities are the same to the last bit. `LLAMA_MOE_CACHE_AHEAD=0` turns it off.

- The copies must run on the copy engine (SDMA). A kernel that reads host memory next to the graph slows the graph down by a fifth, SDMA by a twentieth.
- The card has two such engines and the runtime uses the first one: copies there took several times longer, some a millisecond.
- A second stream may share the hardware queue of the first: a kernel that waits there stops the graph. Streams with a CU mask have their own.
- The estimate took 150 us as a kernel of its own, most of it registers that did not fit (look at `.vgpr_spill_count`) and loads that were waited for one
  by one. It now runs in the kernel that copies what is still missing, where the device waits for the bus anyway, with the bookkeeping of the cache.
- One block must decide for all where an expert comes from: a copy may end while the kernel starts. Compare the copied bytes with the host's when this changes.
- Not worth it: longer drafts (7 for 5), more copies at a time, copies that do not give way to the ones the layer waits for.
- The estimate learns from the experts that the next layer really took: a fifth fewer copies for the same catch, 1% faster.
- 46% of the misses are there in time. The rest is not named or comes too late; asking two layers ahead does not help (simulated from recorded states).
- Next: fewer kernels a layer (gate, up and GLU of the shared expert; logits, top-k and weights of the router; the sums at the end), about 1% for
  every two. The output matrix of the drafter takes a third of its time: its first 96K rows cover code and English, but only a third of Greek.

## Reading long prompts (2026-12-24)

Qwen3.8-Flash-Next reads 28K tokens at 2050 instead of 1715 tok/s with its drafter and at 2140 instead of 1690 without. Qwen4 reads 8 to 11% faster,
Mistral 5 Nano up to 5%, Qwen3.6 about 3%, Inkling 2 Mini the same. Prompts under 1,000 tokens are as before.

- **Sorting the tokens by expert** took 2.3 ms per product: each expert read the ids of all tokens. A counting sort (three small kernels) takes about 0.3.
- **The last tile of an expert** is mostly empty (a third of all columns here). The product now computes a quarter, half or three quarters of a tile.
  The width is chosen once per tile: a check in the innermost loop made it 60% slower.
- **Gate, up and GLU in one kernel** on AMD too, also for IQ2_XXS, IQ2_XS and IQ3_XXS. Not yet used where the experts are uploaded: gate and up are in
  different splits there. Worth about 1%.
- **The linear attention** takes four tokens at a time: 0.6 s instead of 1.8 for 28K tokens. The matrix-unit version of llama.cpp gives almost nothing on this
  card. It rounds differently, so the text can change as it does with another `--ubatch-size` (same size of difference).
- **Uploads three splits ahead**: with faster kernels the card waited for up and down. +9 to 12%.
- Everything else gives the same text bit for bit. `test-backend-ops`: all supported cases pass.

Tried without gain: other tile and occupancy settings, F16 for the library products, two and eight columns per wave in the linear attention.

Next, by what is left of 13 s of kernels for 28K tokens:

- **Attention**, 1.9 s: past 8K tokens each token gathers its own 2,000 rows of K and V, three times (4 of 12 query heads at a time). Row lists shared
  by 8 tokens work after enabling the indirection of the MMA kernel, but gain 1% only. A kernel for 12 heads and 8 tokens at once could gain about 6%.
- The concat before the convolution of the linear attention can be left out for large batches as it is for small ones: about 2%.
- A `10240x4` product takes 34 ms in the library: about 1%.
- Inkling 2 Mini reads at 720 tok/s only: not profiled yet.

## A crash after the first long prompt (2026-12-25)

- With a drafter, about one fresh start in five to ten ended with `an illegal memory access was encountered` when a long prompt followed the first reply.
  The drafter's compute buffer grew, and a kernel still read the old one, always 4 KiB after its start.
- `hipGraphExecUpdate` is the cause (ROCm 7.10): a launch after it can run with the old addresses. 9 of 28 starts failed with the update, also when the
  HDP was flushed after it, none of 42 with a new executable instead. No cost: 89 tok/s and the same memory over 100 requests.
- To repeat it: a reply of 64 tokens, then a prompt of 2,200 tokens, on a fresh server each time, `LLAMA_GRAPH_REUSE_DISABLE=1` for more updates.
  Tests that begin with a long prompt do not find it.

## Short prompts (2026-12-25)

The turns of an agent, 39 different texts, Qwen3.8-Flash-Next with its drafter: 140 tokens in 0.57 instead of 0.71 s, 410 in 0.91 instead of 1.08,
1,130 in 1.24 instead of 1.61. Same probabilities bit for bit. Mistral 5 Nano: 1,100 tokens in 1.36 instead of 1.53 s, shorter ones as before.

- A prompt of 540 tokens computed for 0.39 s and copied for 0.75 s: 35,000 small copies. One kernel now gathers all the experts that a tensor needs, from
  the cache and from RAM (`ggml_backend_cuda_gather_rows`). It needs the experts in locked RAM, else the copies stay as they were.
- After a reply only the card knew which experts it holds. The host now asks for that before it copies.
- Above 1,024 tokens the experts that the last prompts used often are uploaded before the ids are known: they are 230 to 280 of the 306 that a layer uses.
- Not below 1,024: the memory for these uploads takes 1 GB from the experts kept for writing, which then is 3% slower, for 0.1 s a turn.

## Edits: longer drafts do not help (2026-12-25)

Qwen3.8-Flash-Next, five edits of a file, two rounds that agree within 1%:

| Drafts from | writes, tok/s |
|---|---|
| the MTP drafter, up to 5 tokens | 98 to 115 |
| the drafter, and up to 16, 32 or 48 tokens of text already seen (`ngram-mod`) | 75 to 108, slower in all five |

- A step with 6 tokens takes about 52 ms, one with about 20 takes 180: each more token costs about as much as writing it, because it brings
  its own experts over the bus. Of the copied drafts 80 to 98% were accepted, so better guesses would not change it.
- Lookups within the graph for up to 24 tokens instead of 8 (`max_in_graph`): steps of 12 to 20 tokens 4 to 7% faster, the others the same. Not kept.
- What is left for edits is fewer misses, not more drafts.
- A prompt is computed in two parts, its last 4 tokens on their own: 90 to 105 ms in each turn of a chat. See "The turns of a chat".

## Pictures (2026-12-25)

`--mmproj FILE` works with Qwen4 35B-A3B, Inkling 2 Mini, Qwen3.8-Flash-Next (also with its MTP drafter) and Mistral 5 Nano: shapes, a table with
Greek names, a bar chart, a 10-megapixel picture, ten pictures in one message and a picture after 17K tokens of code were all read right.

Writing speed on prompts the model had not seen (a repeated prompt is drafted from its own copy and looks faster):

| | text only | with pictures |
|---|---|---|
| Qwen4, 64K | | 93 to 94 tok/s, wholly on the card |
| Qwen4, 128K | 94 | 53: it no longer fits the card and its experts go to a cache |
| Qwen3.6, 128K | 118 to 134 | 121 to 126 |
| Inkling 2 Mini, 128K | 60 | 60 |
| Mistral 5 Nano, 128K | 45 to 49 | 41 to 44 |
| Flash-Next with drafter, 64K | 92 to 106 | 85 to 98 |

- The check for a model that fits wholly halved the whole margin, with the room of the picture part in it. It now halves only our own margin
  (`fit_params_media`): Qwen4 with 96K had 80 MiB of the card left after a photo, and now 1051 with its experts in a cache (72 to 75 tok/s);
  with 64K it stays wholly on the card.
- Qwen3.6 misread numbers in small pictures, on the processor too: 17 of 24 right. With at least 1024 tokens a picture, 24 of 24, for half a second
  more a picture. The launcher asks for that with the Qwen models llama.cpp warns about; Qwen4 reads all 24 without it.

## The turns of a chat (2026-12-25)

Models whose state cannot be rolled back (the Qwen ones, Inkling 2 Mini, Mistral 5 Nano) save it a few times in each turn, so that a chat can return
to an earlier point. That was most of what looked like "the last 4 tokens". One turn of 70 new tokens, in ms:

| | Qwen3.6 | Flash-Next with drafter |
|---|---|---|
| three saves of 68 and 128 MiB | 3 x 30 | 3 x 47 |
| the 1 or 2 tokens between the last reply and the new message, on their own | 17 | 37 |
| the last 4 tokens on their own | 17 | 42 |

- The card copies 128 MiB in 6 ms into memory that was written before, and in 45 into new memory, whose pages Linux clears one at a time while the
  copy waits. The saves now take blocks from a small store of ready ones, filled by the states that are deleted and by a thread in the background
  (`common_warm_alloc`, at most two blocks for each of two sizes). Huge pages would also help (15 ms), but Linux may move other memory to make one,
  and moved pages stop the card.
- The few tokens before a new message are computed together with it, with one save before them instead of one on each side. A state that a
  turn was started from is not saved again.
- `bench/turns.py` measures the turns and checks the returns. The last 4 tokens stay on their own: without the save after them, each reply that the
  template shortens (thinking that is dropped) would cost the whole message again.
- What is left in a short turn of Flash-Next is the experts that the new tokens bring over the bus: about 330 of 500 ms for 70 tokens.

## A graph kept for each draft length (2026-12-25)

A draft has 1 to 5 tokens, and each change of its length replaced the graph of the last step: 3.7 ms to build, place and capture the new one, in 30% of
the steps of Qwen3.8-Flash-Next, and once or twice a step for the drafter. Batches of up to 8 tokens now keep a graph for each length, each with its own
scheduler in the same compute buffers (`step_plans` in `src/llama-context.cpp`, `LLAMA_STEP_PLANS=0` turns it off).

| Flash-Next with its drafter, tok/s | before | after |
|---|---|---|
| Python, Go, prose | 96, 107, 74 | 100, 110, 83 |
| five edits | 96 to 114 | 98 to 115 |
| 48 mixed requests, medians over the run | 67 to 87 | 76 to 95 |

- 84 of 84 replies are the same on six models; models without a drafter of their own write as fast as before. 20 MiB more on the card, 200 after long prompts.
- What is left are the rebuilds when the chat grows past a block of 256 cells, once for each length.
- Where a step of 44 to 50 ms goes, by the profile less what its waits cost: expert products 9 to 10 ms (near the speed of the memory), copies of missing
  experts 7 to 12, the hyper-connections 4, choosing and weighing experts 3, the drafter's output matrix 2.5 to 3, the shared expert 2.5, attention 4 to 5.5.
- More room for experts is worth little: 1 to 1.5 GB more gave 0 to 2%, since most of them are copied ahead of time.
- Tried without gain: the drafter's experts at 2 or 3 bits, or in a cache; one hardware queue (a quarter slower with long prompts).
- Next: the kernel of the hyper-connections (95 times 35 us for little work), fewer launches around the experts, sampling on the host (0.9 ms).
