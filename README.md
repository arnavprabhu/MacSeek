<div align="center">

# MacSeek

**Run DeepSeek-V4.1-Flash (200K context) on 64GB+ Macs.**

From-scratch C++20 / Objective-C++ / Metal 4 inference engine streaming 223–233 GB MoE GGUFs from SSD.

[![Platform](https://img.shields.io/badge/platform-macOS%20·%2064GB%2B%20Macs-000000?logo=apple&logoColor=white)](#requirements)
[![Metal 4](https://img.shields.io/badge/GPU-Metal%204-7b61ff)](#docs)
[![API](https://img.shields.io/badge/API-OpenAI--compatible-10a37f)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

<img src="assets/benchmark.svg" alt="MacSeek on DeepSeek-V4.1-Flash-1214 (64GB+ Macs): 499 tok/s prefill, 26.9 tok/s at 200K depth, up to 44.9 tok/s 0-ULP bit-exact speculative decode" width="860">

</div>

## Highlights (64GB+ Macs · DeepSeek-V4.1-Flash-1214 `UD-IQ1_S`)

| Metric | Result |
|---|---:|
| Cold startup (warm shader cache) | **1.5–2.6 s** |
| Prefill (16K / 4K @ 199K depth) | **499 / 427 tok/s** *(7.3× vs llama.cpp at 200K)* |
| Decode @ 31K / 199K depth (warm) | **25.5 / 25.7 tok/s** *(11.8× vs llama.cpp at 200K)* |
| Speculative decode (`MACSEEK_SPEC=8`, 0-ULP bit-exact) | **up to 44.9 tok/s** (CJK/C++), **26.9 tok/s** @ 199K |
| 200K needle-in-a-haystack | **Pass**, bit-identical to non-spec |

- **Streams MoE experts from internal SSD** while keeping dense weights + hot expert arena resident on GPU (zero swap growth).
- **Native Metal 4 kernels** across all GGUF quantizations, built-in 0-ULP speculative decoding, external/in-GGUF Engram, optional `mmproj` vision, state snapshots, and an OpenAI-compatible server + web chat UI.

## Requirements

- **64GB+ Macs** running **macOS 26+** (Metal 4) with a fast internal SSD and ~240 GB free disk
- Xcode Command Line Tools, CMake ≥ 3.26, Ninja (`brew install cmake ninja ccache`)

## Quick start

```sh
# 0. Check macOS 26+, 64GB+ RAM, build tools, and free disk space (~245 GB)
git clone https://github.com/arnavprabhu/MacSeek.git && cd MacSeek
tools/preflight.sh

# 1. Download DeepSeek-V4.1-Flash-1214 (233 GB, 5 splits; auto-discovered from HF cache or ~/.omlx/models)
pip install -U huggingface_hub
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include "UD-IQ1_S/*.gguf"

# 2. Build & test (or download a prebuilt tarball from GitHub Releases)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
(cd build && ctest)

# 3. Start OpenAI-compatible server + web UI (http://127.0.0.1:8080)
tools/serve.sh
```

Point to a custom model folder with `export MACSEEK_MODEL_DIR="/path/to/splits"` (check with `python3 tools/model_path.py`). Only one process should load the model at a time (`tools/modellock.sh`). For CPU-only builds/tests on Linux, configure with `-DMACSEEK_BUILD_METAL=OFF` and run `ctest -L cpu`.

## Docs

- [SPEC.md](SPEC.md) — architecture, forward pass, memory plan, correctness gates
- [docs/serve.md](docs/serve.md) — HTTP/SSE API, vision (`--mmproj`), web chat UI, security flags
- [docs/speculative.md](docs/speculative.md) — 0-ULP bit-exact speculative decoding (`MACSEEK_SPEC=8`)
- [docs/env.md](docs/env.md) — complete `MACSEEK_*` environment variable reference
- [docs/integration.md](docs/integration.md) — decode, verify, and prefill schedules
- Modules: [store](docs/modules/store.md) · [quant](docs/modules/quant.md) · [attn](docs/modules/attn.md) · [arch](docs/modules/arch.md) · [dec_gpu](docs/modules/dec_gpu.md) · [dec_sync](docs/modules/dec_sync.md) · [tok](docs/modules/tok.md) · [oracle](docs/modules/oracle.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) · Legacy llama.cpp recipe: [legacy/llama-cpp-recipe](legacy/llama-cpp-recipe/README.md)

## License

[MIT](LICENSE) — built on [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai), Unsloth's `UD-IQ1_S` quant, and [llama.cpp](https://github.com/ggml-org/llama.cpp) as correctness oracle/baseline.
