# Chat server + web UI

    tools/serve.sh                 # builds if needed, loads the model (~2-3 s warm shader cache), serves http://127.0.0.1:8080
    PORT=9000 HOST=0.0.0.0 tools/serve.sh --max-tokens 2048

- CLI flags (`macseek serve --help`): `-m`/`--model GGUF` (sets `MACSEEK_MODEL` unless `--echo`), `--mmproj GGUF`
  (vision projector, sets `MACSEEK_MMPROJ`), `--engram GGUF` (external standalone Engram table, sets `MACSEEK_ENGRAM`),
  `--spec K` (speculative decode max draft K, default 8, sets `MACSEEK_SPEC`), `--host H` (default `127.0.0.1`),
  `--port P` (default `8080`), `--max-tokens N` (default `1024`), `--ui PATH` (default `web/index.html`),
  `--model-id ID` (default `deepseek-v4.1-flash`), `--api-key KEY` (require `Authorization: Bearer KEY` on API routes;
  or `MACSEEK_API_KEY`), `--cors-origin ORIGIN` (repeatable/comma-separated CORS allowlist; or `MACSEEK_CORS_ORIGINS`),
  `--allowed-hosts HOST` (repeatable/comma-separated extra allowed `Host` values for reverse proxies; or
  `MACSEEK_ALLOWED_HOSTS`), `--echo` (run with `EchoBackend` without loading weights).
- Web UI: `http://127.0.0.1:8080/` (`web/index.html`, read per request, bounded by `max_ui_bytes`: edit + reload).
  Includes an **Engine** telemetry sidebar tab (live runtime phase/prefill/decode/context/KV prefix/vision, expert cache
  hit rate/evictions/prefetch, arena residency and SSD I/O, speculative decoding stats, Engram/memory/quantization
  diagnostics, and storage usage with transcript JSON export, Markdown export, and validated JSON transcript import with
  replace confirmation), an **API** panel with redacted cURL snippet copy (`$MACSEEK_API_KEY` placeholder when auth is
  active), automatic `/props` refresh on reconnect / tab visibility / stats drift, **Output Format** structured outputs
  (`TEXT`, `JSON` `json_object`, and `SCHEMA` `json_schema` with validation/formatting), a **Tools** JSON editor, an
  image and text/code file composer with a live `/v1/tokenize` context token budget bar, conversation tree branching,
  and IndexedDB transcript persistence (`macseek` / `transcripts`, with automatic in-memory fallback if unavailable or
  quota-exceeded).
- OpenAI-compatible & utility routes: `GET`/`HEAD` `/` (and `/index.html`), `GET`/`HEAD` `/health` (and `/v1/health`),
  `GET`/`HEAD` `/v1/models` (and `/models`), `GET`/`HEAD` `/props` (and `/v1/props`), `GET`/`HEAD` `/v1/stats` (and
  `/stats`), `POST /v1/tokenize` (and `/tokenize`), `POST /v1/chat/completions` (and `/chat/completions`; stream or
  non-stream, tools / `tool_calls`, `reasoning_content`, multimodal `image_url` / `image` blocks),
  `POST /v1/completions` (and `/completions`), and `OPTIONS` CORS preflight.
- Sampling params: temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty, repetition_penalty
  (alias repeat_penalty), repeat_last_n, seed, max_tokens / max_completion_tokens, stop, logit_bias, ignore_eos.
  Penalty-free greedy, full-vocabulary temperature (Gumbel-max on both prefill and decode), and top-k/top-p/min-p
  (k <= 64, falling back to unified-memory full logits when `top_k == 0` mass overflows 64 tokens) run on the GPU.
  Set `MACSEEK_GPU_SAMPLING=0` to force full CPU logit sampling for non-greedy requests.
  Template: reasoning_effort (none|minimal|low|medium|high|xhigh|max|1-100), chat_template_kwargs.thinking_mode (thinking|chat).
- Speculative decoding: penalty-free greedy requests (`temperature == 0`) automatically use 0-ULP bit-exact speculative
  decoding (`MACSEEK_SPEC=8` default; pre-warmed via `warmup_verify()` at startup; pass `MACSEEK_SPEC=0` or `--spec 0`
  to disable). Output is bit-identical to single-token decode.
- Responses carry llama.cpp-style `timings` (`prompt_n`, `cache_n`, `prompt_ms`, `predicted_n`, `predicted_ms`,
  `prompt_per_second`, `predicted_per_second`); `predicted_per_second` is computed only when
  `predicted_n >= 2 && predicted_ms >= 1.0` (otherwise `0.0`).
- Prefix reuse: a follow-up turn only prefills the new tokens, reusing either the live sequence state (`hist_`) or an
  O(1) `RollbackCheckpoint` (`ckpt_`, `ckpt_toks_`, `ckpt_imgs_`) taken at the previous prompt's cut point (after the
  last `<｜Assistant｜>`). For multimodal conversations, prefix/checkpoint reuse is image-aware (`hist_imgs_` /
  `ckpt_imgs_`): cached state is reused only when every image span in the prefix matches in start offset, token count,
  and content hash (and never splits an image span).
- Disk prefix snapshots (`MACSEEK_PREFIX_CACHE=1` default): text-only requests persist the cut-point `.state` and a
  checksummed `.ids` token file in a private `0700` cache directory (`$HOME/Library/Caches/MacSeek/prefix`, snapshot
  files `0600`) so restarts and conversation switches can skip prefill. Snapshots are bound to the model config, GGUF
  file set (path/size/mtime), and tokenizer fingerprint; files are written with `O_NOFOLLOW` via atomic temp + rename,
  serialized with an advisory `flock`, and pruned LRU by `MACSEEK_PREFIX_CACHE_MAX_ENTRIES` / `_MAX_MB`. Multimodal
  requests skip disk snapshots, and no shared `/tmp` fallback is used when `HOME` is unset.
- One model process at a time (tools/modellock.sh); stop it with Ctrl+C before running benchmarks.

## Token counting (`POST /v1/tokenize` and `POST /tokenize`)

Counts prompt tokens against the loaded tokenizer and backend context window without running inference (or pixel
decoding / GPU vision encoding).

- **Request body (JSON object):** provide **either** `messages` **or** `content` (mutually exclusive; supplying both or
  neither returns `400 Bad Request`).
  - `messages`: OpenAI-style chat request body (same formatting fields as `/v1/chat/completions`, formatted via
    `chat::format_request` and tokenized with `parse_special=true, add_special=false`). When `messages` includes
    multimodal `image_url` / `image` blocks, the server counts SigLIP2 vision tokens on CPU using explicit positive
    integer `width` and `height` metadata (on the image block, `image_url`, or `source` object) when supplied, or by
    inspecting the compressed image header of inline base64 / `data:` URL payloads.
  - `content` (string): raw text to tokenize, with optional booleans `parse_special` (default `true`) and
    `add_special` (default `false`).
  - `return_tokens` (boolean, default `false`): include the integer token ID array in the response. For multimodal
    `messages`, each `<｜deepseek_image｜>` placeholder token is expanded to its computed vision token count so
    `tokens.size() == count`.
- **Response (`200 OK`):**
  - `count` (int): total token count (including expanded vision tokens when images are present).
  - `context_max` (int): backend maximum context length (`0` if unbounded / `EchoBackend`).
  - `remaining` (int): `max(0, context_max - count)` when `context_max > 0`, otherwise `0`.
  - `image_tokens` (int, optional): total vision tokens across all image blocks, included only when `messages` contains
    images.
  - `tokens` (int[], optional): token IDs (with `<｜deepseek_image｜>` expanded for multimodal requests), included only
    when `return_tokens: true`.
- **Errors:** returns `400 Bad Request` on invalid JSON, missing/both `messages` and `content`, `mmproj` not loaded when
  images are present, invalid `width`/`height` metadata, invalid base64 or unsupported image URLs/local paths, image
  placeholder count mismatches, or image header errors; returns `413 Payload Too Large` when the formatted prompt
  exceeds the prompt byte limit or images exceed any `MACSEEK_VISION_MAX_*` pre-decode limit.

## Server capabilities (`GET /props` and `GET /v1/props`)

Returns a read-only JSON snapshot of server limits, supported parameters, modalities, and loaded model telemetry:

- **Core fields:**
  - `model` (string): configured model ID.
  - `n_ctx` (int): backend maximum context length.
  - `default_max_tokens` (int): default `max_tokens` when omitted from requests.
  - `max_body_bytes` (int): maximum HTTP request body size in bytes (default `67108864`, 64 MiB).
  - `tokenize` (bool): always `true` (indicates `POST /v1/tokenize` support).
  - `supported_params` (string[]): supported request parameters (`temperature`, `top_p`, `top_k`, `min_p`,
    `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `repeat_last_n`, `seed`, `max_tokens`,
    `max_completion_tokens`, `stop`, `logit_bias`, `ignore_eos`, `stream`, `stream_options.include_usage`,
    `reasoning_effort`, `thinking`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`).
  - `modalities`: `{ "vision": bool }` (matches `vision_loaded`).
  - `vision_loaded` (bool): `true` when an `mmproj` vision projector is loaded.
  - `vision_limits` (object, present only when `vision_loaded` is `true`): `max_images_per_request`, `max_image_edge`,
    `max_image_pixels`, `max_request_pixels`, `max_image_bytes`.
  - `speculation`: `{ "enabled": bool, "spec_k": int }` (`enabled` is `spec_k >= 2`).
- **Model telemetry (`props_extra()`, present on `ModelBackend`):**
  - `quant_profile`: `{ "routed_gate_up": string[], "routed_down": string[], "shared": string[], "token_embd": string, "engram": string }` — deduplicated quantization types across layers.
  - `engram` (present when Engram fetcher is active): `{ "external": bool, "filename": string, "type": string, "cache_bytes": int, "mode": string, "threads": int, "nocache": bool, "row_bytes": int, "n_rows": int }`.
  - `dense_weights` (present when dense weights are loaded): `{ "bytes": int, "arena_bytes": int, "locked": bool, "token_embd_resident": bool }`.

## Live engine telemetry (`GET /v1/stats` and `GET /stats`)

Returns live engine state as JSON (`{}` on backends without live telemetry, such as `EchoBackend`).

- **Top-level fields:** `model` (string), `phase` (`"idle" | "vision_encoding" | "prefill" | "decode"`), `prefill_done` (int),
  `prefill_total` (int), `generated` (int), `decode_tok_s` (number), `context_used` (int), `context_max` (int),
  `requests` (int).
- **`last`:** last request timings — `prompt_n`, `cache_n`, `prompt_ms`, `predicted_n`, `predicted_ms`.
- **`vision`:** multimodal vision projector state and encode counters — `loaded` (bool), `proj_dim`,
  `max_image_tokens`, `last_images`, `last_tokens`, `last_encode_ms`, `total_images`, `total_encode_ms`.
- **`cache`:** MoE expert cache counters — `hits`, `misses`, `hit_rate`, `inflight_hits`, `evictions`,
  `prefetch_issued`, `prefetch_used`.
- **`arena`:** expert arena state — `bytes`, `slots`, `pinned`, `resident` (bool).
- **`io`:** expert SSD I/O — `bytes_read`, `stream_bytes`, `stall_ms`.
- **`spec`:** speculative decoding — `enabled` (bool), `active` (bool), `k`, `steps`, `drafts_accepted`,
  `drafts_proposed`.
- **`engram`** (present when Engram fetcher is active): `requests`, `rows`, `unique`, `cache_hits`, `hit_rate`, `reads`,
  `bytes_read`, `fetch_ms`.
- **`memory`** (present when model is loaded; sampled at most once per second): `total`, `available`, `wired`,
  `compressed`, `swap_used`, `swap_total`, `self_rss`, `self_footprint`, `pressure` (bool), `pressure_reasons`
  (array of active triggers: `"swap"`, `"compressed"`, `"model"`), `swap_delta`, `compressed_delta`.

## HTTP hardening, auth, CORS, and error codes

- **Bearer authentication (`--api-key` / `MACSEEK_API_KEY`):** when configured, protected routes require
  `Authorization: Bearer <key>` (compared in constant time). Missing or invalid credentials return `401 Unauthorized`
  with `WWW-Authenticate: Bearer` and `{"error": {"message": ..., "type": "authentication_error"}}`.
  - **Exempt routes:** `OPTIONS` preflight requests, and `GET`/`HEAD` on `/health`, `/v1/health`, `/`, and
    `/index.html`.
- **Request framing, `HEAD`, and `Allow` headers:**
  - HTTP/1.1 requests must include exactly one `Host` header (missing or duplicate `Host` returns `400 Bad Request`).
    Absolute-form request targets (`http://authority/path` or `https://authority/path`, RFC 9112 §3.2.2) are normalized
    to path + query and their validated authority overrides `Host` (invalid authorities or `user@host` return `400`).
  - All `GET` routes (`/`, `/index.html`, `/health`, `/v1/health`, `/v1/models`, `/models`, `/props`, `/v1/props`,
    `/v1/stats`, `/stats`) also support `HEAD` (same status and headers, no response body) and reject other methods
    with `405 Method Not Allowed` and `Allow: GET, HEAD, OPTIONS`.
  - All `POST` routes (`/v1/tokenize`, `/tokenize`, `/v1/chat/completions`, `/chat/completions`, `/v1/completions`,
    `/completions`) reject non-`POST` methods with `405 Method Not Allowed` and `Allow: POST, OPTIONS`.
  - Sending a request body (`Content-Length > 0` or `Transfer-Encoding: chunked`) on `GET`, `HEAD`, or `OPTIONS`
    requests is rejected with `413 Payload Too Large` (`request body not allowed`).
- **Host & Origin hardening (`--allowed-hosts` / `MACSEEK_ALLOWED_HOSTS`):** `Host` validation runs on all loopback
  listeners (allowing `localhost`, `127.0.0.1`, `[::1]`, the bound host, plus any configured `--allowed-hosts` entries)
  and on non-loopback listeners whenever `--allowed-hosts` is configured (allowing the non-wildcard bound host plus
  `--allowed-hosts` entries, each as `host` or `host:port`). Disallowed `Host` headers are rejected with
  `403 Forbidden` before `OPTIONS`, route matching, auth, or body reads. JSON `POST` routes also require
  `Content-Type: application/json` (`415 Unsupported Media Type` otherwise) and block cross-origin browser `Origin`
  headers unless same-origin or allowlisted via `--cors-origin` (`403 Forbidden`).
- **CORS (`--cors-origin` / `MACSEEK_CORS_ORIGINS`):** same-origin by default (`Access-Control-Allow-Origin` is omitted
  when the allowlist is empty). Only exact allowlisted origins are echoed; wildcard `*` and CR/LF origins are always
  rejected. `Vary: Origin` is included whenever an allowlist is configured. Allowed `OPTIONS` preflight requests return
  `204 No Content` with `Access-Control-Allow-Methods: GET, POST, OPTIONS`,
  `Vary: Origin, Access-Control-Request-Headers`, and `Access-Control-Allow-Headers` echoing sanitized
  `Access-Control-Request-Headers` tokens (falling back to `Authorization, Content-Type` when absent or empty).
- **Security response headers:** all responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Cache-Control: no-store` (`Cache-Control: no-cache, no-store` on SSE), and a
  `Content-Security-Policy` header: API, error, `OPTIONS`, and SSE responses send
  `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'`, while `GET`/`HEAD` HTML UI responses send
  `Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'`.
- **Non-loopback bind warnings:** binding to any IPv4 address outside `127.0.0.0/8` prints a warning to `stderr` at
  startup (explicitly warning if `--api-key` / `MACSEEK_API_KEY` is unset, or noting that API key auth is enabled).
- **Concurrency, SSE transport, & backpressure:** connections are served by a fixed worker pool (`worker_threads = 64`,
  `max_connections = 64`); once active + queued connections reach `max_connections`, new connections are immediately
  rejected with `503 Service Unavailable`. Streamed responses use a bounded async SSE writer (`1024` chunks / `2 MiB`
  queue, `200 ms` backpressure wait, `5000 ms` write deadline) that emits `: keepalive\n\n` comment heartbeats every
  `10000 ms` (`sse_keepalive_ms`) during silent stretches. HTTP/1.1 clients receive chunked SSE
  (`Transfer-Encoding: chunked`), while HTTP/1.0 clients receive unchunked `HTTP/1.0 200 OK` SSE with
  `Connection: close`. If backend generation fails mid-stream after SSE headers are sent, the server emits a
  `data: {"error": ...}\n\n` SSE error frame followed by `data: [DONE]\n\n` before closing the stream.
- **HTTP status codes:**
  - `400 Bad Request` — malformed HTTP request line or headers, missing HTTP/1.1 `Host` or duplicate `Host`, invalid
    absolute-form target authority, duplicate `Content-Length` / `Transfer-Encoding` or both present, invalid
    `Content-Length`, `Transfer-Encoding` on HTTP/1.0, invalid JSON, invalid or out-of-range sampling/`stop`/`logit_bias`
    parameters (`temperature` in `[0, 2]`, `top_p` in `[0, 1]`, `min_p` in `[0, 1]`, `presence_penalty` and
    `frequency_penalty` in `[-2, 2]`, `repetition_penalty` in `[0.01, 100.0]`, `logit_bias` max 256 entries in
    `[-100, 100]`, `stop` max 16 strings of <= 256 bytes), empty prompt, `context_length_exceeded`, missing or both
    `messages` and `content` on `/v1/tokenize`, or vision format/decode errors.
  - `401 Unauthorized` — missing or invalid Bearer API key on a protected route (`WWW-Authenticate: Bearer`).
  - `403 Forbidden` — disallowed `Host` header (on loopback listeners or when `--allowed-hosts` is configured) or
    disallowed cross-origin `Origin` header on `POST` routes.
  - `404 Not Found` — unknown route or missing UI file on `GET`/`HEAD` `/` or `/index.html`.
  - `405 Method Not Allowed` — wrong HTTP method on any known route (includes `Allow: GET, HEAD, OPTIONS` on `GET`/`HEAD`
    routes and `Allow: POST, OPTIONS` on `POST` routes).
  - `408 Request Timeout` — request header read deadline (`10000 ms`) or body read deadline (`30000 ms`) exceeded.
  - `413 Payload Too Large` — request body on `GET`/`HEAD`/`OPTIONS`, request body exceeds `max_body_bytes` (64 MiB),
    formatted prompt exceeds `min(max_body_bytes, n_ctx * 32)` (or `max_prompt_bytes` 4 MiB when `n_ctx == 0`), UI file
    exceeds `max_ui_bytes` (4 MiB), or vision pre-decode limits exceeded.
  - `415 Unsupported Media Type` — missing or non-`application/json` `Content-Type` header on JSON `POST` routes
    (`/v1/tokenize`, `/v1/chat/completions`, `/v1/completions`, and non-`/v1` aliases).
  - `431 Request Header Fields Too Large` — header block exceeds `max_header_bytes` (64 KiB), request line exceeds
    `max_request_line_bytes` (8 KiB), header count exceeds `max_header_count` (128), or chunked trailer limits exceeded.
  - `500 Internal Server Error` — backend generation error or unreadable/non-regular UI file.
  - `501 Not Implemented` — unsupported `Transfer-Encoding` codings (HTTP/1.1 `Transfer-Encoding: chunked` request
    bodies are supported on `POST` endpoints, bounded by `max_body_bytes` and body read timeout; other codings such
    as `gzip` return `501`).
  - `503 Service Unavailable` — server busy (`max_connections` reached).

## Multimodal / vision

- **Loading / disabling `mmproj`:** `macseek serve --mmproj <path|none>` sets `MACSEEK_MMPROJ`. When unset, MacSeek
  auto-discovers `*mmproj*.gguf` in `MACSEEK_MODEL_DIR` or beside the model file (~1.1 GiB GPU memory allocated before
  expert arena sizing). Set `MACSEEK_MMPROJ=none` (or `0`, `off`, `false`) or pass `--mmproj none` to disable vision and
  keep text-only mode.
- **Request format:** `POST /v1/chat/completions` accepts `image_url` and `image` content blocks in message content arrays.
- **Inline-only restriction:** In HTTP server mode (`allow_local_file=false`), only inline base64 payloads and `data:`
  URLs are accepted; local file paths and remote URLs are rejected.
- **HTTP status codes:**
  - `400 Bad Request` — `mmproj` not loaded, invalid JSON or image payload, unsupported URL/source, projector dimension
    mismatch, or image placeholder count mismatch.
  - `413 Payload Too Large` — request exceeds any `MACSEEK_VISION_MAX_*` pre-decode limit (image count, compressed byte
    size, edge dimension, per-image pixels, or cumulative request pixels).
- **Pre-decode vision limits (`src/model/vision.hpp`):**

| Env var | Default | Meaning |
|---|---:|---|
| `MACSEEK_VISION_MAX_IMAGES` | `16` | Max image blocks per request |
| `MACSEEK_VISION_MAX_EDGE` | `16384` | Max width or height of a single image (pixels) |
| `MACSEEK_VISION_MAX_IMAGE_PIXELS` | `36000000` | Max decoded pixels per image |
| `MACSEEK_VISION_MAX_REQUEST_PIXELS` | `72000000` | Max cumulative decoded pixels across all images in a request |
| `MACSEEK_VISION_MAX_IMAGE_BYTES` | `33554432` | Max compressed bytes per image (32 MiB) |
