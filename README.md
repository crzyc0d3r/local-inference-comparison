# Local inference comparison

Measure Uzu, MLX LM, and llama.cpp through the same OpenAI-compatible streaming HTTP client. Each invocation discovers the running server's model IDs, sends identical requests for warmup and measured runs, and emits JSON containing visible-response latency, total request time, reported token usage, and summary statistics.

This makes complete local engine paths comparable without depending on one engine's Python binding. Run one server at a time on the same machine. Checkpoints can share a base model while using different quantization recipes, so these results do not isolate a kernel or prove the effect of a particular speculative decoder.

## Install and test

Python 3.10+ is sufficient for the client; it has no third-party dependencies. The inference servers have separate platform, model, and memory requirements. Uzu and MLX require a supported Apple environment; this client itself also runs on Windows and Linux.

```text
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B compare.py --help
```

The tests use synthetic response bytes and a controlled clock without opening network connections. They exercise real request construction, model discovery, streaming parsing, measurement aggregation, and CLI results. They do not establish model quality, native engine compatibility, Metal execution, throughput, or a speedup. No model weights are included.

## Start one server

Install a server using its upstream instructions, verify its installed version and supported flags, and download a model that fits the machine. The following commands are reference configurations for the same 9B base-model family; their files and quantization are different. Review current upstream requirements before starting a multi-gigabyte download.

Uzu / Mirai CLI:

```text
mirai server --model trymirai/Qwen3.5-9B-M --port 8000 --no-prefix-cache
```

MLX LM:

```text
mlx_lm.server --model mlx-community/Qwen3.5-9B-4bit --port 8001
```

llama.cpp:

```text
llama-server -hf unsloth/Qwen3.5-9B-MTP-GGUF:Q4_K_S --alias qwen3.5-9b-q4-k-s -ngl 99 -fa on -c 8192 -np 1 --port 8002
```

The llama.cpp example runs one slot with an explicit context budget; it does not enable MTP. If investigating MTP separately, check upstream support for `--spec-type draft-mtp --spec-draft-n-max 3`, keep the one-slot setting, and record the exact configuration. This client does not control speculation in any engine.

## Measure and compare

While the chosen server is ready, inspect its actual advertised model IDs:

```text
python -B compare.py uzu --list-models
python -B compare.py uzu --runs 3 --warmups 1 --output results/uzu.json
```

With exactly one advertised ID, the client selects it automatically. With multiple IDs, pass the exact one explicitly:

```text
python -B compare.py mlx --model mlx-community/Qwen3.5-9B-4bit --runs 3 --warmups 1 --output results/mlx.json
python -B compare.py llama --model qwen3.5-9b-q4-k-s --runs 3 --warmups 1 --output results/llama.json
```

Stop each server before starting the next. Keep the prompt, output-token limit, measured runs, warmups, context settings, power mode, and background activity consistent. Use `--prompt` and `--max-tokens` to select the workload, and use those same values for every engine. Default settings request 256 output tokens, temperature zero, streaming usage, and disabled thinking through `chat_template_kwargs`. Temperature zero does not guarantee identical output across implementations or runs.

For another local port, pass `--endpoint http://127.0.0.1:9000/v1`. Only HTTP loopback bases ending in `/v1` are accepted. Credentials, proxy routing, and HTTP redirects are disabled. A server must implement both `/models` and streaming `/chat/completions`; unsupported usage or template options produce an error, with no silent request modification. `--timeout` sets the socket-operation timeout in seconds, not a total benchmark deadline.

## Reading the measurements

| JSON field | Interpretation |
| --- | --- |
| `first_visible_content_seconds` | Host time from starting the POST to the first nonempty `delta.content`. Model discovery is outside the interval. Role-only, empty, and reasoning-only deltas do not start this clock. It measures the first visible response fragment, which may contain several tokens. |
| `last_visible_content_seconds` | Host time of the final nonempty visible text fragment. |
| `wall_seconds` | Entire streaming request, including connection, prefill, generation, trailing usage, and stream termination. |
| `completion_tokens`, `prompt_tokens` | Nonnegative integers reported by the endpoint. Absent counts remain `null`; characters and whitespace are never used as token estimates. |
| `wall_completion_tokens_per_second` | Native completion count divided by whole request time. This is an end-to-end rate, not isolated engine decode throughput. Native counts may include reasoning tokens; `reasoning_observed` identifies explicit reasoning deltas. |
| `native_tokens_per_verification_pass` | Completion count divided by the endpoint's `usage.spec_verify_ct` when both are available and the pass count is positive. The denominator's exact meaning belongs to the server implementation. |
| `native_usage` | The server's usage object, retained for inspection. No engine metrics are invented when absent. |

Streaming fragments can batch tokens, so the client deliberately does not derive exact decode tokens/second from the first/last fragment interval. Record native server metrics alongside the client JSON when studying prefill or decoder internals. Prefix-cache settings and warm cache state also affect comparisons; warmups are excluded from reported records but may warm server caches. Disable prefix reuse where supported and document remaining cache behavior.

The parser supports UTF-8 across byte boundaries, LF/CRLF/CR framing, multiline data, comments, usage-only events, and the final `[DONE]` marker. A normal `stop` or `length` finish plus `[DONE]` and visible text are required. Truncation, invalid numbers, tool-call completions, malformed payloads, and server-reported errors fail the run. A failed warmup also stops the benchmark. There is no automatic retry that could selectively remove slow or failed measurements.

Summaries include medians and their available sample counts. Aggregate throughput is total native completion tokens divided by total wall time, and remains `null` if any measured request lacks a completion count. JSON outputs include the prompt and generated text; `results/` is ignored by Git.

## CODE MAP

| File | Responsibility and connections |
| --- | --- |
| `compare.py` | Parses engine/endpoint/workload options, invokes discovery or benchmarking, prints and optionally saves JSON, and returns actionable failure exits. |
| `client.py` | Validates loopback endpoints, constructs proxy-free HTTP requests, discovers model IDs, consumes chat events, measures requests, excludes warmups, and aggregates metrics. |
| `sse.py` | Incrementally decodes UTF-8 and frames SSE data independently of network chunk boundaries. |
| `tests/test_client.py` | Offline response/clock fixtures and tests for framing, invalid streams, native counts, request settings, model selection, summaries, and CLI behavior. |
| `requirements.txt` | Documents the standard-library-only Python requirement. |
| `.gitignore` | Excludes Python caches, environments, generated results, datasets, and model weights. |

```mermaid
flowchart LR
    CLI[compare.py options] --> D[Discover local model IDs]
    D --> W[Excluded warmup requests]
    W --> H[Measured chat POST requests]
    H --> S[sse.py incremental event parser]
    S --> M[client.py visible latency and native usage]
    M --> R[Per-request JSON records]
    R --> A[Medians and aggregate wall throughput]
```

## Upstream references

- [Uzu runtime and Mirai server](https://github.com/trymirai/uzu)
- [MLX LM installation and server](https://github.com/ml-explore/mlx-lm)
- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
- [SSE framing standard](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation)

The original client implementation here is independent of these server projects. Server setup, real model downloads, live responses, native speculation, numerical quality, and hardware performance were not exercised during offline verification.
