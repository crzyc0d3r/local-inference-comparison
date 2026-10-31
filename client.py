"""Local OpenAI-compatible model discovery and measured chat streaming."""

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from statistics import median

from sse import StreamError, events


DEFAULTS = {
    "uzu": "http://127.0.0.1:8000/v1",
    "mlx": "http://127.0.0.1:8001/v1",
    "llama": "http://127.0.0.1:8002/v1",
}
DEFAULT_PROMPT = "Implement a Python function to merge two sorted lists."


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


def local_base(url):
    parsed = urllib.parse.urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("The endpoint has an invalid port.") from exc
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path.rstrip("/") != "/v1" or port == 0):
        raise ValueError("Use an HTTP loopback base URL ending in /v1, without credentials or query parameters.")
    return url.rstrip("/")


def open_local(request, timeout):
    # Do not inherit proxy configuration or follow redirects with prompt data.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    return opener.open(request, timeout=timeout)


def strict_json(raw):
    def invalid_constant(value):
        raise ValueError("Nonfinite JSON numbers are invalid.")
    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError("Nonfinite JSON numbers are invalid.")
        return parsed
    try:
        return json.loads(raw, parse_constant=invalid_constant, parse_float=finite_float)
    except (ValueError, UnicodeError) as exc:
        raise StreamError("The endpoint returned invalid JSON.") from exc


def models(base, timeout=60.0, opener=open_local):
    request = urllib.request.Request(local_base(base) + "/models", headers={"Accept": "application/json"})
    with opener(request, timeout) as response:
        payload = response.read(1_048_577)
    if len(payload) > 1_048_576:
        raise StreamError("The model list exceeded the response size limit.")
    parsed = strict_json(payload)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("data"), list):
        raise StreamError("The /models response must contain a data array.")
    result = []
    for item in parsed["data"]:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
            if item["id"] not in result:
                result.append(item["id"])
    if not result:
        raise StreamError("No model IDs were advertised by /models.")
    return result


def select_model(base, requested=None, timeout=60.0, opener=open_local):
    available = models(base, timeout, opener)
    if requested:
        if requested not in available:
            raise ValueError("The requested model is absent from /models. Use --list-models to inspect the running server.")
        return requested
    if len(available) != 1:
        raise ValueError("The endpoint advertises multiple models; specify --model explicitly.")
    return available[0]


def _count(value, field):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StreamError(f"Native usage.{field} must be a nonnegative integer.")
    return value


def measure(base, model, prompt=DEFAULT_PROMPT, max_tokens=256, timeout=600.0,
            opener=open_local, clock=time.perf_counter):
    base = local_base(base)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("A nonempty model ID is required.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty prompt is required.")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer.")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite.")
    body = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
    started = clock()
    first = None
    last = None
    usage = {}
    text = []
    characters = 0
    observed_reasoning = False
    finished = None
    done = False
    with opener(request, timeout) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise StreamError("Expected text/event-stream; inspect the local server's chat endpoint.")

        def chunks():
            while True:
                chunk = response.read1(4096)
                if not chunk:
                    break
                yield chunk

        for data in events(chunks()):
            if data == "[DONE]":
                done = True
                break
            event = strict_json(data)
            if not isinstance(event, dict):
                raise StreamError("A chat event must be a JSON object.")
            if event.get("error"):
                raise StreamError("The endpoint reported a streaming error; inspect its local server log.")
            native = event.get("usage")
            if native is not None:
                if not isinstance(native, dict):
                    raise StreamError("Native usage must be a JSON object.")
                usage.update(native)
            choices = event.get("choices", [])
            if not isinstance(choices, list):
                raise StreamError("Chat choices must be an array.")
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    raise StreamError("Only one completion, choice index zero, is supported.")
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    raise StreamError("Each chat delta must be an object.")
                if delta.get("tool_calls") or delta.get("function_call"):
                    raise StreamError("Tool-call completions cannot be compared as text generations.")
                observed_reasoning |= bool(delta.get("reasoning") or delta.get("reasoning_content"))
                content = delta.get("content")
                if content is not None and not isinstance(content, str):
                    raise StreamError("A content delta must be a string or null.")
                if content:
                    if finished is not None:
                        raise StreamError("Text arrived after the completion's finish event.")
                    last = clock()
                    first = last if first is None else first
                    text.append(content)
                    characters += len(content)
                    if characters > 4_194_304:
                        raise StreamError("Generated text exceeded the size limit.")
                reason = choice.get("finish_reason")
                if reason is not None:
                    if reason not in {"stop", "length"}:
                        raise StreamError("The completion ended without a normal stop or token-limit finish.")
                    if finished is not None:
                        raise StreamError("The endpoint sent duplicate finish events.")
                    finished = reason
    elapsed = clock() - started
    if not done or finished is None:
        raise StreamError("Incomplete stream: a normal finish event and [DONE] marker are required.")
    if first is None:
        raise StreamError("The completion contained no visible text.")
    if elapsed <= 0 or not math.isfinite(elapsed):
        raise StreamError("The measurement clock produced an invalid elapsed time.")
    completion = _count(usage.get("completion_tokens"), "completion_tokens")
    prompt_count = _count(usage.get("prompt_tokens"), "prompt_tokens")
    passes = _count(usage.get("spec_verify_ct"), "spec_verify_ct")
    return {
        "model": model, "finish_reason": finished, "text": "".join(text),
        "first_visible_content_seconds": first - started,
        "last_visible_content_seconds": last - started,
        "wall_seconds": elapsed, "completion_tokens": completion, "prompt_tokens": prompt_count,
        "wall_completion_tokens_per_second": completion / elapsed if completion is not None else None,
        "native_tokens_per_verification_pass": completion / passes if completion is not None and passes else None,
        "reasoning_observed": observed_reasoning, "native_usage": usage,
    }


def summarize(records):
    if not records:
        raise ValueError("At least one measured request is required.")
    result = {"measured_requests": len(records)}
    for name in ("first_visible_content_seconds", "wall_seconds", "wall_completion_tokens_per_second",
                 "native_tokens_per_verification_pass"):
        values = [record[name] for record in records if record[name] is not None]
        result[name + "_median"] = median(values) if values else None
        result[name + "_samples"] = len(values)
    if all(record["completion_tokens"] is not None for record in records):
        result["aggregate_wall_completion_tokens_per_second"] = sum(record["completion_tokens"] for record in records) / sum(record["wall_seconds"] for record in records)
    else:
        result["aggregate_wall_completion_tokens_per_second"] = None
    return result


def benchmark(base, model=None, prompt=DEFAULT_PROMPT, max_tokens=256, runs=3, warmups=1,
              timeout=600.0, opener=open_local, clock=time.perf_counter):
    for name, value, minimum in (("runs", runs, 1), ("warmups", warmups, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    base = local_base(base)
    selected = select_model(base, model, timeout, opener)
    records = []
    for index in range(warmups + runs):
        record = measure(base, selected, prompt, max_tokens, timeout, opener, clock)
        if index >= warmups:
            records.append(record)
    return {
        "kind": "local_http_measurement", "base_url": base,
        "settings": {"model": selected, "prompt": prompt, "max_tokens": max_tokens,
                     "temperature": 0, "enable_thinking": False, "warmups": warmups, "runs": runs},
        "records": records, "summary": summarize(records),
    }
