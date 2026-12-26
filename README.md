<p align="center">
  <img src="docs/okyloom-mark.svg" width="140" alt="The Okyloom logo">
</p>

<h1 align="center">Okyloom</h1>

<p align="center">
  <img src="https://img.shields.io/badge/AMD%20Radeon-RDNA3%20tested%20%C2%B7%20RDNA2%20%C2%B7%20RDNA3.5%20%C2%B7%20RDNA4%20planned-ED1C24?logo=amd&amp;logoColor=white" alt="AMD Radeon: RDNA3 tested; RDNA2, RDNA3.5 and RDNA4 planned">
  <img src="https://img.shields.io/badge/ROCm-7%20%C2%B7%20no%20system%20install-ff6a1a" alt="ROCm 7 from Python wheels, nothing installed on the system">
  <img src="https://img.shields.io/badge/based%20on-llama.cpp%20b13595-555" alt="Based on llama.cpp b13595">
  <br>
  <img src="https://img.shields.io/badge/Mistral%205%20Nano%2095B-45%20tok%2Fs%20on%20one%20RX%207900%20XTX-2ea44f" alt="Mistral 5 Nano 95B-A7B: 45 tokens a second on one RX 7900 XTX">
  <img src="https://img.shields.io/badge/status-early-orange" alt="Status: early">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-blue" alt="Licence: MIT"></a>
</p>

Okyloom (from the Greek ωκύς, *swift*) is a local inference engine for AMD Radeon cards. It runs large language models,
including mixture-of-experts models far larger than the card, on one consumer GPU: the busiest experts stay on the card,
the rest in RAM.

It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), whose README follows below, unchanged.
Okyloom's own changes sit in their own commits on top of tag `upstream-b13595`, so each one can be read, measured and
offered upstream. Okyloom is an independent project, not affiliated with AMD.

## Cards

| Family | Cards | Target | State |
|---|---|---|---|
| RDNA3 | RX 7900 XTX/XT/GRE, 7800 XT, 7700 XT, 7600 | gfx1100, gfx1101, gfx1102 | tested on an RX 7900 XTX |
| RDNA4 | RX 9070 XT/9070, 9060 XT | gfx1200, gfx1201 | not yet built or tested |
| RDNA3.5 | Ryzen AI 300, Ryzen AI Max (Strix Halo) | gfx1150, gfx1151 | not yet built or tested |
| RDNA2 | RX 6900/6800/6700/6600 | gfx1030, gfx1031, gfx1032 | not yet built or tested |

If you have one of the untested cards, a speed run and a short report in an issue helps a lot: `bench/speed.py` measures loading, writing and reading.

## Start a model

On an RX 7000 card, take the ready archive from the [releases](https://github.com/tzivaeris/okyloom/releases), unpack it and run
`./okyloom check`: ROCm is inside, nothing is installed on the system. Or let [Eidoloom Studio](https://github.com/tzivaeris/eidoloom-studio),
a coding agent in the browser, install and start it: Account & settings → Tools & setup → Okyloom.

```bash
./okyloom serve model.gguf -c 40960      # an OpenAI-compatible server on http://127.0.0.1:9931
./okyloom plan model.gguf                # what it would start, and why
./okyloom serve model.gguf --mmproj mmproj.gguf   # with the model's picture file: it reads pictures too
```

`okyloom` reads the model and the card and chooses the settings; any `llama-server` option you add wins over its choice.

- **Drafting, on by itself.** Text the model has already seen is drafted and only checked, which speeds up returning an
  edited file. A model with its own drafting head (Qwen3.6, Qwen3.8) uses that too.
- **RAM.** The experts of a model larger than the card go to RAM that the card reads directly, only when 16 GB stay free for everything else.
  They are loaded past the system's file cache, and a RAM full of cached files is emptied first (about 15 seconds). Otherwise Linux may swap
  that RAM, and the driver stops the card each time: one start in three then took minutes instead of one.
- **Room left on the card.** 2 GB on cards of 16 GB and more. With llama.cpp's 1 GB, Mistral 5 Nano filled a 24 GB card
  after a long prompt and fell from about 40 tok/s to 1 or less, in 3 of 3 runs (`bench/slowdown.py`).
- **A start that gets stuck is tried again.** With no sign of progress for 60 seconds the server is stopped and started
  anew, three times at most. If the drafting head does not load, the model starts without it.

## Speed

RX 7900 XTX, 22 and 23 December 2026, `okyloom serve` with nothing set by hand against Ollama 0.40.21, the same model
files, thinking off where the model allows it. The first two columns are tokens a second while the model writes a new
program from nothing. The others are five edits of an existing 110-line file, and how many times faster than Ollama
Okyloom writes each. Every edited file was run against its tests, and all passed (`bench/edits.py`).

| Model | Ollama, new program (tok/s) | Okyloom, new program (tok/s) | Edit: one constant renamed | Edit: only the changed function | Edit: types and docstrings | Edit: a name changed everywhere | Edit: rewritten as a class |
|---|---|---|---|---|---|---|---|
| Qwen4 35B-A3B | 76 | 89 | 4.9x | 2.0x | 1.9x | 1.3x | 1.2x |
| Qwen3.6 35B-A3B | 179 | 238 | 2.9x | 1.7x | 1.5x | 1.2x | 1.2x |
| Muse Glimmer 28B | 37 | 40 | 5.0x | 1.8x | 1.8x | 1.4x | 1.1x |
| Inkling 2 Mini 26B | 49 | 57 | 3.0x | 1.5x | 1.7x | 2.3x | 1.2x |
| Gemma 4 31B | 32 | 34 | 5.6x | 2.2x | 1.7x | 1.5x | 1.1x |
| Qwen3.8 27B | 95 | 101 | 2.1x | 1.3x | 1.1x | **0.9x** | **0.98x** |

- The gain comes from drafting text that the model has already read, so it is large when little changes and small when
  much does. The drafting is llama.cpp's; Okyloom turns it on, starts with short drafts and lets them grow.
- Okyloom's numbers are from one round after the last changes, Ollama's from two (Gemma 4: one). Rounds before that
  agreed within a few percent.
- Reading long prompts was about even in this comparison, from 6% slower to 11% faster. Version 0.1.4 reads faster, see below.
- Not yet compared with llama.cpp on Vulkan or with Lemonade.

In the work of a coding agent, 24 tasks with hidden tests, twice each, Qwen4 35B-A3B from the same file with 128K of context and the
same settings, 24 December 2026:

| | Ollama 0.40.21 | Okyloom |
|---|---|---|
| Time for the 48 runs | 139 min | 105 min |
| Writing, over all replies (tok/s) | 71 | 108 |
| Reading new text, over all prompts (tok/s) | 1440 | 1500 |
| Tasks solved | 33 of 48 | 34 of 48 |

The model writes something else in each run, so the solved tasks say that both work equally well, not that one is better. Ollama ran with
HIP graphs off, which avoids crashes of ROCm on this machine and costs it some speed.

Larger than the card, with 64 GB of RAM, in tokens a second, version 0.1.4 from its archive, 26 December 2026:

| Model | Writing a new program | Editing a file | Reading a 25K prompt |
|---|---|---|---|
| Mistral 5 Nano 95B-A7B Q4 (53 GB) | 47 | 50 to 88 | 2240 |
| Qwen3.8-Flash-Next 125B IQ3_XXS (76 GB), alone | 51 | 52 to 114 | 2800 |
| the same with its MTP drafter (`-md`, `--spec-draft-n-max 5 --spec-draft-p-min 0.5`) | 95 | 98 to 111 | - |

The edited files all passed their tests.

Reading new text, in tokens a second, 0.1.3 against 0.1.4, both from their archives, middle of three rounds (`bench/reading.py`):

| Model | About 1K tokens | About 7K tokens | About 25K tokens |
|---|---|---|---|
| Qwen4 35B-A3B Q4 | 3017 → 3966 | 3187 → 4917 | 3422 → 5167 |
| Qwen3.6 35B-A3B Q4 | 2646 → 3584 | 3927 → 5761 | 3226 → 4615 |
| Inkling 2 Mini 26B | 1613 → 2344 | 1793 → 1977 | 1381 → 1488 |
| Qwen3.8 27B Q4 | 867 → 970 | 954 → 1036 | 876 → 943 |
| Muse Glimmer 28B Q4 | 919 → 959 | 1014 → 1057 | 981 → 1018 |
| Gemma 4 31B Q4 | 751 → 833 | 755 → 798 | 569 → 594 |
| Qwen3.8-Flash-Next 125B IQ3_XXS | 833 → 834 | 2191 → 3191 | 2121 → 2803 |
| Mistral 5 Nano 95B-A7B Q4 | 683 → 644 | 2195 → 2272 | 2129 → 2245 |

The same text is counted differently by each model: Inkling, Gemma 4 and Muse Glimmer read 8K to 9K, 8K and 6K tokens in the middle column, and 33K, 31K
and 24K in the last. Flash-Next's last number moved between 2355 and 3269 from round to round.

How long a chat waits before the reply starts when it goes on, by how much new text the turn brings (`bench/turns.py`, both from their archives):

| Model | New text | 0.1.3 | 0.1.4 |
|---|---|---|---|
| Qwen3.6 35B-A3B Q4 | 80 tokens | 0.10 s | 0.10 s |
| | 1,400 tokens | 0.55 s | 0.43 s |
| Qwen4 35B-A3B Q4 | 80 tokens | 0.09 s | 0.09 s |
| | 1,400 tokens | 0.52 s | 0.38 s |
| Inkling 2 Mini 26B | 130 tokens | 0.34 s | 0.35 s |
| | 1,900 tokens | 3.30 s | 1.81 s |
| Qwen3.8-Flash-Next with its drafter | 80 tokens | 0.52 s | 0.53 s |
| | 1,400 tokens | 1.40 s | 1.37 s |
| | 2,300 tokens | 1.86 s | 1.64 s |
| Mistral 5 Nano | 100 tokens | 0.65 s | 0.67 s |
| | 1,400 tokens | 1.42 s | 1.55 s |

## What works today

- The FlashAttention fixes RDNA3 needs with ROCm 7's clang 22: the mask-less WMMA path and its `ncols2 == 1` kernel,
  which do not build for gfx110x, are left out on RDNA3 only.
- A build with the ROCm 7 SDK from Python wheels, with no ROCm installed on the system:

```bash
python3 -m venv rocm
rocm/bin/pip install --index-url https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/ "rocm[libraries,devel]" cmake ninja
ROCM_WHEELS=$PWD/rocm/lib/python3.12/site-packages gfx1100/build.sh gfx1100
```

  For RDNA4 use the `gfx120X-all` index, for RDNA2 `gfx103X-all`, for RDNA3.5 `gfx1151` (or `gfx1150`), and pass the
  card's target to `build.sh` (these builds are not yet tried).
- A ready archive (`gfx1100/pack.sh`, 148 MB, 0.9 GB unpacked): the server, the launcher and the ROCm 7 libraries they need, for gfx1100,
  gfx1101 and gfx1102 (only gfx1100 has been tried). It starts on Debian 12 and 13 and Ubuntu 24.04 with no ROCm installed, as fast
  as a build on the machine itself.
- `okyloom check` looks at the card, the driver, the account's rights and the system, and says what is missing. A processor's integrated
  graphics beside the card are left out by themselves.
- Checked before each release (`bench/smoke.py`): every model answers four questions with known answers when started by
  `okyloom serve`. Passing now: Mistral 5 Nano, Qwen4 35B-A3B, Qwen3.6 35B-A3B, Qwen3.8 27B, Muse Glimmer 28B, Inkling 2
  Mini, Qwen3.8-Flash-Next and Gemma 4 31B (text only, also from Ollama's file).
- The expert cache's lookup on the device, which llama.cpp has for NVIDIA only: ported to RDNA, 21 of 21 of llama.cpp's
  own checks of these kernels pass. About 8% faster writing for Qwen3.8-Flash-Next.
- The experts of the next layer are copied while the card computes the current one, chosen by the model's own router: 8 to 13% faster
  writing of Qwen3.8-Flash-Next with its drafter.
- HIP graphs, 8% faster writing. ROCm 7 loses about 0.7 MB of the card with each request while they are on, so no new
  ones are made once less than 1 GB is free.

## Next

RAM as a level between the SSD and the card for models larger than RAM, kernels tuned per family, and ready archives for
the other families. See [gfx1100/PLAN.md](gfx1100/PLAN.md).

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
