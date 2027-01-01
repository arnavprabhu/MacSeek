# Contributing to MacSeek

MacSeek is a from-scratch C++20 / Objective-C++ / Metal 4 inference engine for DeepSeek-V4.1-Flash on 64GB+ Macs. Contributions are welcome — bug fixes, kernel work, benchmarks from other Macs, tests, and docs.

## Before you start

Build and test on 64GB+ Macs (macOS 26+, Metal 4, CMake ≥ 3.26, Ninja, Xcode CLT):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
(cd build && ctest)          # all tests: cpu (incl. Node/Playwright web UI and docs parity when installed) + metal_gpu
```

To run the Node test suites directly (no build or GPU required):

```sh
node tests/test_web_markdown.mjs
node --test tests/test_web_ui.mjs
node --test tests/test_docs_parity.mjs
```

To verify the responsive mobile header layout in `web/index.html` with Playwright (registered in CTest as `test_web_header_responsive` when Python 3, `playwright`, and Chromium are available; can also be run directly):

```sh
python3 tests/test_web_header_responsive.py
```

Portable CPU-only build and tests (Linux or macOS without Metal — builds `macseek_core` and the `cpu`-labeled test suite):

```sh
cmake -S . -B build-cpu -DMACSEEK_BUILD_METAL=OFF -DMACSEEK_REQUIRE_NODE_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --parallel
ctest --test-dir build-cpu -L cpu --output-on-failure
```

- **Preflight & releases:** Before building or downloading the model on macOS, run `tools/preflight.sh` (add `--build-only` to check OS and toolchain without requiring model splits). Portable macOS arm64 builds override the default `-DMACSEEK_APPLE_MCPU=native` cache variable to `apple-m1` via `tools/package_release.sh` (which builds and packages a relocatable tarball + `.sha256`). GitHub releases are automated by [`.github/workflows/release.yml`](.github/workflows/release.yml) (publishes verified source archives on `v*` tags and optionally builds/attaches a relocatable macOS arm64 binary via `workflow_dispatch` with `include_macos_binary=true`).
- **Test labels & CI:** CTest splits tests into `cpu` (portable C++ `macseek_core` tests, plus Node web UI/docs-parity tests when `node` is installed and the Playwright responsive header test when Python 3 with `playwright` is installed) and `metal_gpu` (Metal kernel/engine tests linking `macseek_lib`). `MACSEEK_REQUIRE_NODE_TESTS=ON` fails configure if `node` is unavailable; `MACSEEK_REQUIRE_PLAYWRIGHT_TESTS=ON` fails configure if Python 3 with `playwright.sync_api` is unavailable. GitHub Actions runs the `MACSEEK_BUILD_METAL=OFF -DMACSEEK_REQUIRE_NODE_TESTS=ON -DMACSEEK_REQUIRE_PLAYWRIGHT_TESTS=ON` / `ctest -L cpu` guardrail suite on `ubuntu-latest` in [`.github/workflows/cpu-tests.yml`](.github/workflows/cpu-tests.yml). `metal_gpu` tests can be run locally with `tools/metal_gate.sh` (add `--model-gate` for Gate C model checks) or on a self-hosted 64GB+ Mac runner via [`.github/workflows/metal-gpu-gates.yml`](.github/workflows/metal-gpu-gates.yml) (manual `workflow_dispatch` or the `run-metal-gpu` PR label).

- Only one process may load the model at a time. Wrap model runs with `tools/modellock.sh`.
- Model-level checks and quality gates are described in [docs/modules/oracle.md](docs/modules/oracle.md) and [SPEC.md](SPEC.md#6-correctness-gates).
- Never state performance, hardware support, or features you have not measured. Mark untested things as untested.
- Do not copy llama.cpp or ggml code into the engine; llama.cpp is used only as an oracle and baseline.

## Pull requests

**All changes go through a pull request — do not push directly to `main`.** Work on a branch in your fork and open a PR against `main`.

Every PR must fill in the PR body template at [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) (GitHub pre-fills it automatically):

1. **Summary** — what changed and why, in one or two sentences.
2. **Changes** — bullet list of the concrete edits.
3. **Type of change** — `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, or `chore`.
4. **Verification** — build and `ctest` results, plus model-level gates or measured numbers for perf changes (mark anything untested as untested).
5. **AI disclosure** — required when a Claude model was used (see below).
6. **Checklist** — no llama.cpp/ggml code in the engine, claims measured, docs updated.

### AI use — Claude models (mandatory)

**AI-assisted PRs are very welcome.** If Anthropic/Claude models helped author the PR or any part of the contribution, please **double-check your work** before opening it: review every changed line yourself, run the build and tests, and verify any performance or quality numbers are actually measured. You are responsible for the correctness of what you submit.

If you use a Claude model in any way to prepare a contribution — **Claude Code, Claude API, or any Claude model** — you:

- **MUST open a pull request** (never push directly to `main`).
- **MUST state clearly in the PR body that the PR was written by Claude.** Set the PR template's AI disclosure line to:

  ```markdown
  - Written by Claude: **yes** — Claude <model> via <tool/API> (<short description of what Claude wrote>)
  ```

  Do not omit, hide, or weaken this statement. A PR without it will be sent back for disclosure.
- Use the human user's own git identity for commits. Do not add `Co-Authored-By: Claude` or similar trailers; disclosure belongs in the PR body.

## Commit messages

Use the format already used in this repository:

```text
<type>(<scope>): <summary>

Why:
<the motivation or bug being fixed>

What:
<concise description of the change>

Verification:
<tests run and results; measured numbers only, mark untested items as untested>
```

- `type`: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `bench`, `chore`.
- `scope`: `core`, `gguf`, `model`, `store`, `kernels`, `sample`, `tok`, `server`, `app`, `vision`, `build`, `docs`, `bench` (pick the closest module directory; use `docs` for documentation-only changes).
- `summary`: imperative mood, 72 characters or fewer, no trailing period.
- Keep one logical change per commit. Explain *why* in the body; put measured before/after numbers in `Verification`.

A ready-to-use commit message template lives at [`.github/commit_template.txt`](.github/commit_template.txt). Enable it for this clone with:

```sh
git config commit.template .github/commit_template.txt
```

## Code and docs guidelines

- **C++20 / Objective-C++ / MSL 4.** Match the style of the module you are editing; keep host/GPU interfaces consistent with the existing `src/` layout (`src/core`, `src/gguf`, `src/model`, `src/store`, `src/kernels`, `src/sample`, `src/tok`, `src/server`, `src/app`).
- **Tests.** Every kernel needs a CPU reference and a `ctest`; add or update tests in `tests/` for behavior changes. Algorithm invariants (e.g. chunked prefill equals one-shot, bit-exact snapshot round trips) must keep passing.
- **Perf changes.** Include `tools/quick.sh` output or equivalent before/after measurements. Until a model-level gate passes, label the change untested.
- **Scripts.** Keep shell scripts macOS bash 3.2-compatible, `set -euo pipefail`, and shellcheck-clean.
- **Docs.** Plain language, no personal paths or credentials. Update the relevant `docs/` page and `README.md` when flags, behavior, or numbers change.
- **Legacy code.** `legacy/llama-cpp-recipe` is a separate runtime and shares no code with the engine; engine PRs must not modify it unless the change is specifically for that recipe.
