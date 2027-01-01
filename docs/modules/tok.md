# Module tok: tokenizer, chat format, detokenizer, CLI, HTTP server

Files: `src/tok/{tokenizer,chat,json}.{hpp,cpp}`, `src/tok/unicode_table.inc` (generated), `src/server/http.{hpp,cpp}`, `src/server/http_vision.mm`,
`src/core/cli.{hpp,cpp}`, `src/app/{main.cpp,model_cmds.mm,model_backend.mm}`, `tests/test_tok.cpp`, `tests/test_cli.cpp`,
`tests/test_server.cpp`, `tests/test_http_e2e.cpp`, `tests/test_http_parser.cpp`, `tests/test_http_server.cpp`
(+ `tests/data/{tok,chat}`), `tools/{gen_unicode_table,tok_oracle_check,chat_check}.py`.

## Status (verified)

| what | result |
|---|---|
| ids vs Homebrew `llama-tokenize` 0.8.0 (b11960), `--no-escape`, parse_special on | **100% identical** on 15 files / 3.1M tokens: prose (multi-script), Python / C++ / JS code, JSON (tokenizer.json slice), CJK+kana+hangul, emoji (ZWJ, flags, skin tones, VS16), numbers (Arabic-Indic, fullwidth, superscripts, Roman), mixed whitespace (NBSP, U+3000, U+2028, VT/FF, NEL, BOM), chat-formatted text, special-token edge cases (adjacent / nested / partial), random Unicode fuzz (8K + 400K codepoints, incl. Unicode 16 additions, PUA, tags), invalid UTF-8 fuzz, **8.4 MB concatenated Python stdlib (2.28M tokens)** |
| ids with `--no-parse-special` | identical (special_edge, chat, prose) |
| detokenizer | `decode(encode(x)) == x` for every valid-UTF-8 corpus file; streaming decoder never emits partial UTF-8 |
| chat format vs DeepSeek `encoding.py` test vectors 1-5 (HF `encoding/tests`) | **5/5 byte-exact** |
| chat format vs `encoding.py`, 2000 random conversations | 2000/2000 identical |
| chat format vs GGUF jinja template (jinja2 3.1.6), 2000 random conversations | 2000/2000 identical |
| HTTP server + echo backend (`ctest -L cpu`: `test_server`, `test_http_e2e`, `test_http_parser`, `test_http_server`) | RFC 9112 framing, bounded worker pool & poll deadlines, concurrency/timings/tool-call isolation, models, chat + completions, stream + non-stream, stop strings, max_tokens, keep-alive, 4xx/503 |
| `ctest -L cpu -R test_tok` (`tests/test_tok.cpp`) | passes hermetically without model GGUF (run `ctest -L cpu -R test_tok --output-on-failure`) |

Speed (reference 64GB+ Mac, single thread, Release): load from split 00001 **26 ms**; encode **81 MB/s** on the 8.4 MB stdlib file
(22K tokens/ms: a 200K-token prompt takes ~10 ms), 29 MB/s on dense random Unicode, 100 MB/s on repeated code.
Worst cases (one 2 MB letter run / one 1 MB whitespace run) still 6-7 MB/s. Target was >= 5 MB/s.

## Tokenizer (`ms::tok::Tokenizer`)

```cpp
auto tk = ms::tok::Tokenizer::load_from_gguf(path, &err);   // reads tokenizer.* keys via ms::read_gguf_metadata
std::vector<int32_t> ids = tk->encode(text, /*parse_special=*/true, /*add_bos=*/false);
std::string_view bytes = tk->piece(id, /*special=*/true);    // raw bytes of one token
std::string s = tk->decode(ids);
ms::tok::StreamDecoder dec(*tk); out += dec.push(id); ... out += dec.flush();
```
- Uses the shared GGUF metadata reader (`ms::read_gguf_metadata` in `src/gguf`) via `read_gguf_vocab()` to fill
  `ms::tok::VocabData` (tokens, token_type, merges, bos/eos, chat template) and call `Tokenizer::init()`.
- `default_gguf_path()` = `$MACSEEK_GGUF` or the UD-IQ1_S split 00001 (5.8 MB; holds all metadata).
- The contract is "same ids as `llama_tokenize(parse_special=true, add_special=false)`", because the llama.cpp
  logits oracle (SPEC §6 gate C) tokenizes that way. Details that matter for exactness:
  1. **Special tokens** = token_type CONTROL (1278) | USER_DEFINED (5: `<think>`, `</think>`, `｜DSML｜`, `<dsml:`,
     `</dsml:`) | UNKNOWN. Partition like llama.cpp: tokens ordered by text length desc (same `std::sort` call on ids
     0..n), each token takes its leftmost non-overlapping occurrences inside still-raw text. Implemented as one trie
     scan collecting all occurrences + priority-ordered acceptance (O(text) not O(text x 1283)).
     `parse_special=false` skips CONTROL/UNKNOWN but still matches USER_DEFINED (llama.cpp/HF behaviour).
  2. **Invalid UTF-8**: each bad byte -> U+FFFD (llama.cpp's decoder rules: overlongs rejected, surrogates
     accepted, <= U+10FFFF).
  3. **Pre-tokenizer `joyai-llm`** = three regexes applied in sequence, each splitting the pieces of the previous
     one (`Isolated`): `\p{N}{1,3}`, `[一-龥぀-ゟ゠-ヿ]+`, and
     `[!-/:-@[-`{-~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+`.
     Hand-written matcher (no std::regex) over llama.cpp's "collapsed" codepoint classes: ASCII is itself, other
     codepoints map to one of {White_Space, N, L, P, M, S, other}; `\s` is the C-locale set plus non-ASCII
     White_Space. Backtracking semantics of the alternatives were derived case by case (see `match3`).
  4. **Unicode tables**: `tools/gen_unicode_table.py` builds a two-stage 46 KB table from Python's `unicodedata`
     (16.0). llama.cpp's tables are Unicode 15.1, so the 5185 codepoints added in 16.0 are masked as unassigned
     (verified: with masking the class of every codepoint equals llama.cpp's). `--unicode16` disables it; HF
     `tokenizers` (Unicode 16) differs from llama.cpp only on those codepoints (2 tokens in the 400K fuzz).
  5. **BPE**: merges resolved to (left_id, right_id) -> (rank, merged_id) in an open-addressing table (all 127741
     merges have their parts and result in the vocab, checked at load). Lowest rank first, leftmost on ties
     (== llama.cpp's bigram queue). O(n^2) array merge for pieces <= 96 bytes, heap + linked list above.
     Per-call piece cache (pieces <= 48 bytes) gives most of the speed.
- `piece()`: NORMAL tokens are GPT-2 byte-decoded; CONTROL tokens return their text only with `special=true`;
  USER_DEFINED always return their text. `is_eog()` = eos (id 1) only; integration may extend.
- `StreamDecoder`: holds back an incomplete trailing UTF-8 sequence (max 3 bytes), replaces invalid bytes with
  U+FFFD, `flush()` releases the tail. Output chunks are always valid UTF-8 (safe for JSON/SSE).

## Chat format (`ms::chat`)

```cpp
ms::chat::Options o;                  // thinking_mode "thinking"|"chat", drop_thinking, reasoning_effort, add_generation_prompt, add_bos
ms::chat::format(messages, tools, response_format, o, prompt, &err);
ms::chat::format_request(openai_body, prompt, &err, &resolved);   // reads extensions, see below
ms::chat::Reply r = ms::chat::parse_reply(generated_text, thinking);   // reasoning / content / tool_calls
```
Hard-coded port of `reference/encoding/encoding.py` (normative; byte-exact on its vectors) covering: BOS,
`<｜System｜>` first/mid-conversation, `Reasoning Effort: N (range 1-100, ...)` line (thinking mode only;
low 50 / medium 62 / high 75 / max 100 / int 1..100, default high), multi-turn user/assistant, drop_thinking
(reasoning kept only after the last real user turn; disabled when any tools are present), `</think>` / `<think>`
generation headers, tool schemas (`## Tools` block, Python `json.dumps(ensure_ascii=False)`-exact JSON incl. float
repr and key order, namespaces `ns::name` and namespace descriptions), assistant tool calls in DSML
(`<｜DSML｜ calls>/invoke/parameter string="true|false"`, JSON-string arguments parsed like encoding.py), tool
results merged into user turns as `<tool_result>...</tool_result>` and reordered to the call order,
`latest_reminder`, tasks (`action`, `query`, ...), `wo_eos`, image blocks -> `<｜deepseek_image｜>`.
From the GGUF template on top: `reasoning_effort: "medium"`, top-level `tools`/`response_format` attached to a
leading system message (an empty one is inserted if needed), `thinking` as alias of `reasoning_content`, tool
definitions without the `function` wrapper, `add_generation_prompt=false`.
`format_request` reads (top level or in `chat_template_kwargs`): `thinking_mode`, `enable_thinking`, `thinking`
(bool), `reasoning_effort`, `drop_thinking`, `add_generation_prompt`. Default thinking_mode = "thinking"
(template default; encoding.py's CLI test harness uses "chat").
Not implemented: encoding.py's `context=` (prefix-cache continuation) parameter.

`ms::json` (`src/tok/json.hpp`): ordered-object JSON value, parser (\u surrogate pairs, NaN/Infinity) and a
serializer matching Python `json.dumps(ensure_ascii=False)`; also used by the server.

## HTTP server (`ms::server`)

`Server(tokenizer, backend, ServerConfig{...})`, `start()`, `stop()`, `wait()`. Dependency-free POSIX sockets with a
bounded fixed worker pool (`min(worker_threads, max_connections)` joinable worker threads; default `worker_threads = 64`,
`max_connections = 64`, rejecting excess connections with HTTP `503 Service Unavailable`), HTTP/1.1 keep-alive (disabled
when queued connections are pending), HTTP/1.1 `Transfer-Encoding: chunked` request bodies on `POST` endpoints (bounded
by `max_body_bytes` and body read timeout), RFC 9112 absolute-form target normalization, `HEAD` support and `Allow`
headers on all known routes, opt-in constant-time Bearer API-key auth, `Host` (`allowed_hosts` / loopback) and `Origin`
validation (`403`), `Content-Type: application/json` enforcement on `POST` routes (`415`), same-origin-by-default
exact-match CORS (rejecting wildcard `*`, echoing sanitized `Access-Control-Request-Headers` with `Vary`), baseline
security response headers plus API/UI `Content-Security-Policy`, and one generation at a time (`gen_mu_` mutex around
the backend). Streamed SSE responses use an asynchronous bounded `SseWriter` over HTTP/1.1 chunked transfer encoding (or
unchunked `HTTP/1.0 200 OK` with `Connection: close` for HTTP/1.0 clients): a per-request writer thread drains queued
frames (batched up to 64 KiB) with `sse_max_queued_chunks = 1024`, `sse_max_queued_bytes = 2 MiB`, a `200 ms`
backpressure wait before overflow cancellation, an effective write deadline of `min(sse_write_timeout_ms,
send_timeout_ms)` (`5000 ms` default), periodic `: keepalive\n\n` SSE comment heartbeats every `sse_keepalive_ms`
(`10000 ms` default, `<= 0` disables) during silent stretches, and mid-stream `data: {"error": ...}\n\n` error frames
followed by `data: [DONE]\n\n` on `Finish::Error`.

**`ServerConfig` fields (`src/server/http.hpp`):**

| Field | Default | Meaning |
|---|---|---|
| `host` | `"127.0.0.1"` | Bind IPv4 address (`"localhost"` maps to `127.0.0.1`; non-loopback logs a warning) |
| `port` | `8080` | TCP listen port (`0` = ephemeral; read back via `Server::port()`) |
| `model_name` | `""` | Exposed model ID (defaults to `backend.model_id()`) |
| `default_max_tokens` | `1024` | Default `max_tokens` when omitted from a request |
| `ui_path` | `""` | HTML file served on `GET /` and `GET /index.html` (read per request; CLI sets `web/index.html`) |
| `max_body_bytes` | `64 MiB` (`64u << 20`) | Max HTTP request body size (`413` if exceeded) |
| `api_key` | `""` | Empty = no auth; non-empty = require `Authorization: Bearer <api_key>` on protected routes |
| `cors_origins` | `{}` | Exact-match CORS origin allowlist (empty omits `Access-Control-Allow-Origin`; `*` rejected) |
| `allowed_hosts` | `{}` | Optional extra allowed `Host` values (`host` or `host:port`) for loopback or non-loopback reverse proxies (`403` otherwise) |
| `max_ui_bytes` | `4 MiB` (`4u << 20`) | Max UI HTML file size (`413` if exceeded) |
| `max_prompt_bytes` | `4 MiB` (`4u << 20`) | Fallback formatted prompt byte cap when `backend.max_context() == 0` |
| `max_completion_batch` | `16` | Max prompts in a single `/v1/completions` batch request (`0` = unbounded) |
| `max_header_bytes` | `64 KiB` (`64u << 10`) | Max HTTP header block size (`431` if exceeded) |
| `max_header_count` | `128` | Max number of HTTP headers per request (`431` if exceeded) |
| `max_request_line_bytes` | `8 KiB` (`8u << 10`) | Max HTTP request line length (`431` if exceeded) |
| `max_connections` | `64` | Upper bound on active + queued connections (`503` when full) |
| `worker_threads` | `64` | Fixed pool size of joinable worker threads (clamped to `[1, max_connections]`) |
| `header_timeout_ms` | `10000` | Deadline to finish reading request headers (`408` on timeout) |
| `body_timeout_ms` | `30000` | Deadline to finish reading request body (`408` on timeout) |
| `keep_alive_timeout_ms` | `30000` | Idle wait between keep-alive requests before closing the socket |
| `write_timeout_ms` | `30000` | Deadline for normal (non-SSE) response writes |
| `sse_write_timeout_ms` | `5000` | Short deadline for SSE chunk writes |
| `sse_keepalive_ms` | `10000` | SSE `: keepalive\n\n` comment heartbeat interval during silent stretches (`<= 0` disables) |
| `send_timeout_ms` | `5000` | `SO_SNDTIMEO` / SSE send deadline on accepted client sockets (`<= 0` disables) |
| `sse_max_queued_chunks` | `1024` | Per-request async `SseWriter` queue chunk limit (`0` = unbounded) |
| `sse_max_queued_bytes` | `2 MiB` (`2u << 20`) | Per-request async `SseWriter` queue byte limit (`0` = unbounded) |

**Routes** (see `docs/serve.md` for full schemas and HTTP hardening / error-code rules):
- `OPTIONS *` (CORS preflight, `204`), `GET`/`HEAD` `/` and `/index.html` (web UI from `ui_path`), `GET`/`HEAD`
  `/health` (and `/v1/health`), `GET`/`HEAD` `/v1/models` (and `/models`).
- `GET`/`HEAD` `/props` (and `/v1/props`): returns `model`, `n_ctx`, `default_max_tokens`, `max_body_bytes`, `tokenize`,
  `supported_params`, `modalities.vision`, `vision_loaded`, optional `vision_limits`, `speculation` (`enabled`,
  `spec_k`), and `props_extra()` telemetry (`quant_profile`, optional `engram`, optional `dense_weights`).
- `GET`/`HEAD` `/v1/stats` (and `/stats`): returns `backend.status_json()` — live runtime fields (`model`, `phase`
  `"idle" | "vision_encoding" | "prefill" | "decode"`, `prefill_done`, `prefill_total`, `generated`, `decode_tok_s`,
  `context_used`, `context_max`, `requests`) plus nested `last`, `vision` (`loaded`, `proj_dim`, `max_image_tokens`,
  `last_images`, `last_tokens`, `last_encode_ms`, `total_images`, `total_encode_ms`), `cache`, `arena`, `io`, `spec`,
  optional `engram`, and optional `memory` objects (`{}` on `EchoBackend`).
- `POST /v1/tokenize` (and `/tokenize`): accepts mutually exclusive `messages` (formatted via `chat::format_request`) or
  `content` (string with optional `parse_special` default `true`, `add_special` default `false`) plus optional
  `return_tokens` (default `false`); returns `{count, context_max, remaining}`, optional `image_tokens`, and optional
  `tokens`. For multimodal `messages`, counts SigLIP2 vision tokens on CPU via explicit `width`/`height` metadata or
  inline base64 header inspection (`inspect_image_header` / `count_image_tokens`), expands `<｜deepseek_image｜>`
  placeholders when `return_tokens: true`, and enforces vision/prompt limits (`400` / `413`).
- `POST /v1/chat/completions` (and `/chat/completions`): messages -> `chat::format_request` -> `encode` (+ multimodal
  image attachment expansion when `mmproj` is loaded) -> backend; non-stream returns `message.{content,
  reasoning_content (thinking mode), tool_calls}` + usage + llama.cpp-style `timings`; stream sends `role` chunk,
  `reasoning_content` deltas until the `</think>` token, then `content` deltas, a final `tool_calls` delta if the reply
  contains a DSML block (content is held back only while its tail could still be the `\n\n<｜DSML｜ calls>` marker),
  `finish_reason` (`stop` | `length` | `tool_calls`), optional usage (`stream_options.include_usage`), `[DONE]`.
- `POST /v1/completions` (and `/completions`): `prompt` string (special tokens parsed, no BOS added), flat token-id array, or bounded batch (`string[]` or nested `number[][]`, capped by `ServerConfig::max_completion_batch`).
- Params: `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`,
  `frequency_penalty`, `repetition_penalty` (alias `repeat_penalty`), `repeat_last_n`, `seed`, `logit_bias`,
  `ignore_eos`, `stop` (string or list; streamed text never contains a prefix of a pending stop string).
- Backends: `ms::ModelBackend` (`src/app/model_backend.mm`) runs `ms::ds41::Model` with prefix reuse (`hist_` and
  `RollbackCheckpoint` `ckpt_` / `ckpt_toks_` / `ckpt_imgs_`), GPU sampling, and 0-ULP bit-exact speculative decoding
  (`MACSEEK_SPEC` / `--spec`); `ms::server::EchoBackend` (`--echo`) is the lightweight test double.

## CLI (`build/macseek`)

Commands and flags are declared in one shared table (`src/core/cli.{hpp,cpp}`); run `build/macseek --help` or
`build/macseek <command> --help` for full descriptions and defaults. All subcommands accept the global `--engram GGUF`
option (sets `MACSEEK_ENGRAM` for external standalone Engram tables).

```
macseek tokenize    [-m GGUF] (-p TEXT | -f FILE | --stdin) [--no-parse-special] [--bos] [--pieces] [--count] [--bench N]
macseek detok       [-m GGUF] (IDS... | -f FILE | --stdin) [--no-special] [--stream]
macseek chat-format [-m GGUF] (-f REQ.json | --stdin) [--thinking-mode M] [--effort E] [--no-drop-thinking] [--no-gen-prompt] [--ids] [--batch]
macseek serve       [-m GGUF] [--mmproj GGUF] [--engram GGUF] [--spec K] [--host H] [--port P] [--max-tokens N] [--ui PATH] [--model-id ID] [--api-key KEY] [--cors-origin ORIGIN] [--allowed-hosts HOST] [--echo]
macseek gen         (-p TEXT | --ids FILE) [--chat] [-n N] [--temp T] [--ignore-eos] [--spec K] [--state FILE] [--quiet] [--out FILE] [--stats]
macseek bench       --ids FILE [--state FILE] [--decode N] [--prefill N] [--warm N] [--verify-exact K] [--spec K] [--spec-bigram 0|1] [--spec-byte 0|1] [--warm-ctrl 0|1] [--verify K] [--save-routing FILE] [--stats]
macseek logits      --ids FILES --out FILES [--decode K] [--stats]
macseek snapshot    --ids FILE --save FILE [--n N] [--save-routing FILE]
macseek profile     --ids FILE [--n N] [--decode N] [--stats]
```
`tokenize` prints `[id, id, ...]` exactly like `llama-tokenize --ids`. `serve` runs `ModelBackend` by default (forwarding
`-m` to `MACSEEK_MODEL`, `--mmproj` to `MACSEEK_MMPROJ`, `--engram` to `MACSEEK_ENGRAM`, and `--spec` to `MACSEEK_SPEC`)
or `EchoBackend` with `--echo`. `gen`, `bench`, `logits`, `snapshot`, and `profile` are implemented in
`src/app/model_cmds.mm`.

## Re-running the checks

```
ninja -C build && (cd build && ctest -R test_tok --output-on-failure)
python3 tools/tok_oracle_check.py [--export-dir tests/data/tok]   # needs llama-tokenize; split 00001 only (vocab-only load, ~0.2 s, 135 MB RSS)
<venv-with-jinja2>/bin/python tools/chat_check.py --n 2000        # encoding.py + GGUF jinja template
python3 tools/gen_unicode_table.py > src/tok/unicode_table.inc    # regenerate the category table
```
Note `llama-tokenize -f` applies escape processing unless `--no-escape` is given (the check script passes it).

## Known limits / notes for integration
- Equal-length special tokens that overlap in text are ordered by libc++'s `std::sort` exactly like llama.cpp
  (same comparator, same input order); with this vocab no such overlaps exist.
- `encode()` is const and thread-safe (per-call scratch/cache).
- EOG = eos (id 1) only, same as llama.cpp for this vocab. `<|EOT|>` (128805) is a CONTROL token but not EOG.
