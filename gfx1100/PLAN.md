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
6. Packaging: an archive with the ROCm libraries, an installer, the Eidoloom item.

## How each change is judged
Writing and reading tok/s on Mistral 5 Nano and Qwen4 against the step before, 3 runs each, nothing else on the card;
correct output (the same text at temperature 0 on a fixed prompt set); and before a release, the coding-agent benchmark.

## Licence
llama.cpp is MIT; its LICENSE stays. Our changes are MIT too.
