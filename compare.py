"""CLI for measuring one local server at a time."""

import argparse
import json
import sys
import urllib.error
from pathlib import Path

from client import DEFAULTS, DEFAULT_PROMPT, benchmark, local_base, models
from sse import StreamError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=DEFAULTS)
    parser.add_argument("--endpoint", help="Loopback base URL ending in /v1")
    parser.add_argument("--model", help="Exact ID from the running server's /models endpoint")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        base = local_base(args.endpoint or DEFAULTS[args.engine])
        result = {"models": models(base, args.timeout)} if args.list_models else benchmark(
            base, args.model, args.prompt, args.max_tokens, args.runs, args.warmups, args.timeout)
        result["engine_label"] = args.engine
        rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (StreamError, ValueError, OSError, urllib.error.URLError) as exc:
        # HTTPError bodies may contain prompt data; do not print their contents.
        if isinstance(exc, urllib.error.HTTPError):
            detail = f"HTTP {exc.code}. Check model selection and server support for streaming usage/template options."
        elif isinstance(exc, urllib.error.URLError):
            detail = "Cannot reach the local endpoint. Start the selected server and verify its port."
        else:
            detail = str(exc)
        print(f"Benchmark failed: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
