# Okyloom, ready to run

A fast local AI engine for AMD Radeon cards of the RX 7000 family. Everything it needs from ROCm 7 is inside: nothing is installed on
the system, and nothing runs with root rights.

## What you need

- An RX 7900, 7800, 7700 or 7600 (RDNA3). Tried on an RX 7900 XTX; the others are built the same way but not yet tried.
- Linux from 2022 or later (Ubuntu 22.04, Debian 12, Fedora 37, Arch) with Python 3 and OpenSSL 3, which they normally have.
- A processor with AVX2.
- A model as a GGUF file.

## Start

```bash
./okyloom check                      # looks at the card and the system, and says what is missing
./okyloom serve ~/models/MODEL.gguf  # picks the settings for the model and the card, and starts the server
```

It answers at http://127.0.0.1:9931, in the browser and as an OpenAI-style API at `/v1`. `./okyloom plan MODEL.gguf` shows the settings
and why, without starting. Any llama-server option can be added at the end and wins over the one chosen.

To call it from anywhere: `ln -s "$PWD/okyloom" ~/.local/bin/okyloom`. To remove it, delete this folder.

If `check` says that your account may not use the card: `sudo usermod -aG render,video $USER`, then sign in again.

Source, speeds and what is still missing: https://github.com/tzivaeris/okyloom. Licences are in `LICENSE` and `licenses/`.
