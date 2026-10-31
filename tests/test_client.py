import io
import json
import unittest
from email.message import Message
from unittest.mock import patch

import client
import compare
from sse import StreamError, events


def frame(payload):
    return ("data: " + (payload if isinstance(payload, str) else json.dumps(payload)) + "\n\n").encode()


def completion(usage=True):
    chunks = [
        frame({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}),
        frame({"choices": [{"index": 0, "delta": {"content": "hello "}}]}),
        frame({"choices": [{"index": 0, "delta": {"content": "world"}}]}),
        frame({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    ]
    if usage:
        chunks.append(frame({"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 4, "spec_verify_ct": 2}}))
    chunks.append(frame("[DONE]"))
    return chunks


class Response:
    def __init__(self, chunks, kind="text/event-stream"):
        self.chunks = iter(chunks)
        self.headers = Message()
        self.headers["Content-Type"] = kind
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def read1(self, size):
        return next(self.chunks, b"")

    def read(self, size):
        return b"".join(self.chunks)[:size]


class Clock:
    def __init__(self):
        self.value = -1

    def __call__(self):
        self.value += 1
        return self.value


class SSETests(unittest.TestCase):
    def test_arbitrary_utf8_and_crlf_boundaries(self):
        wire = "\ufeff: heartbeat\r\ndata: café\r\n\r\ndata: next\r\r".encode()
        self.assertEqual(list(events(bytes([b]) for b in wire)), ["café", "next"])

    def test_multiline_data_joins_with_newline(self):
        self.assertEqual(list(events([b'event: message\ndata: {\ndata: "x": 1}\n\n'])), ['{\n"x": 1}'])

    def test_empty_data_and_comments(self):
        self.assertEqual(list(events([b': ping\n\ndata:\n\n'])), [""])

    def test_partial_event_fails(self):
        for wire in (b"data: partial", b"data: partial\n"):
            with self.subTest(wire=wire), self.assertRaises(StreamError):
                list(events([wire]))

    def test_invalid_utf8_fails(self):
        with self.assertRaises(StreamError):
            list(events([b"data: \xff\n\n"]))

    def test_event_size_bound(self):
        with self.assertRaises(StreamError):
            list(events([b"data: abc\n\n"], limit=8))


class ClientTests(unittest.TestCase):
    base = "http://127.0.0.1:8000/v1"

    def run_stream(self, chunks, **kwargs):
        return client.measure(self.base, "tiny", opener=lambda *_: Response(chunks), clock=Clock(), **kwargs)

    def test_native_usage_and_first_visible_content(self):
        result = self.run_stream(completion())
        self.assertEqual(result["text"], "hello world")
        self.assertEqual(result["first_visible_content_seconds"], 1)
        self.assertEqual(result["last_visible_content_seconds"], 2)
        self.assertEqual(result["wall_seconds"], 3)
        self.assertEqual(result["wall_completion_tokens_per_second"], 4 / 3)
        self.assertEqual(result["native_tokens_per_verification_pass"], 2)

    def test_missing_usage_is_null(self):
        result = self.run_stream(completion(False))
        self.assertIsNone(result["completion_tokens"])
        self.assertIsNone(result["wall_completion_tokens_per_second"])
        self.assertIsNone(result["native_tokens_per_verification_pass"])

    def test_reasoning_is_recorded_without_starting_visible_timer(self):
        wire = [frame({"choices": [{"delta": {"reasoning_content": "private chain"}}]})] + completion()
        result = self.run_stream(wire)
        self.assertTrue(result["reasoning_observed"])
        self.assertEqual(result["first_visible_content_seconds"], 1)
        self.assertNotIn("private chain", result["text"])

    def test_done_and_finish_both_required(self):
        for wire in (completion()[:-1], [completion()[1], frame("[DONE]")]):
            with self.subTest(wire=wire), self.assertRaises(StreamError):
                self.run_stream(wire)

    def test_error_and_invalid_json_fail(self):
        for wire in ([frame({"error": {"message": "failed"}})], [frame("{")], [frame([])]):
            with self.subTest(wire=wire), self.assertRaises(StreamError):
                self.run_stream(wire)

    def test_nonfinite_and_invalid_native_counts_fail(self):
        for count in (True, -1, 1.5, "4"):
            wire = completion(False)[:-1] + [frame({"usage": {"completion_tokens": count}}), frame("[DONE]")]
            with self.subTest(count=count), self.assertRaises(StreamError):
                self.run_stream(wire)
        for raw in ('{"usage":{"x":NaN}}', '{"usage":{"x":1e999}}'):
            with self.subTest(raw=raw), self.assertRaises(StreamError):
                self.run_stream([frame(raw)])

    def test_abnormal_finish_tool_calls_and_extra_choice_fail(self):
        for choice in ({"delta": {}, "finish_reason": "content_filter"},
                       {"delta": {"tool_calls": [{"id": "x"}]}},
                       {"index": 1, "delta": {"content": "other"}}):
            with self.subTest(choice=choice), self.assertRaises(StreamError):
                self.run_stream([frame({"choices": [choice]})])

    def test_no_visible_text_fails(self):
        with self.assertRaises(StreamError):
            self.run_stream([completion()[3], frame("[DONE]")])

    def test_non_event_stream_rejected_and_response_closed(self):
        response = Response(completion(), "application/json")
        with self.assertRaises(StreamError):
            client.measure(self.base, "tiny", opener=lambda *_: response)
        self.assertTrue(response.closed)

    def test_local_endpoint_validation(self):
        for invalid in ("https://127.0.0.1:8000/v1", "http://example.com/v1",
                        "http://user:pass@localhost/v1", self.base + "?x=1", self.base + "/chat/completions",
                        "http://localhost:0/v1", "http://localhost:invalid/v1"):
            with self.subTest(url=invalid), self.assertRaises(ValueError):
                client.local_base(invalid)
        self.assertEqual(client.local_base("http://[::1]:8000/v1/"), "http://[::1]:8000/v1")

    def test_model_discovery_and_ambiguity(self):
        def opener(*_):
            return Response([b'{"data":[{"id":"a"},{"id":"b"},{"id":"a"}]}'], "application/json")
        self.assertEqual(client.models(self.base, opener=opener), ["a", "b"])
        self.assertEqual(client.select_model(self.base, "b", opener=opener), "b")
        with self.assertRaises(ValueError):
            client.select_model(self.base, opener=opener)
        with self.assertRaises(ValueError):
            client.select_model(self.base, "missing", opener=opener)

    def test_request_contract_and_warmup_exclusion(self):
        requests = []
        def opener(request, timeout):
            requests.append(request)
            if request.full_url.endswith("/models"):
                return Response([b'{"data":[{"id":"tiny"}]}'], "application/json")
            return Response(completion())
        result = client.benchmark(self.base, runs=2, warmups=1, opener=opener, clock=Clock())
        self.assertEqual(len(requests), 4)
        self.assertEqual(len(result["records"]), 2)
        self.assertEqual(result["summary"]["measured_requests"], 2)
        bodies = [json.loads(request.data) for request in requests[1:]]
        self.assertTrue(all(body == bodies[0] for body in bodies))
        self.assertEqual(bodies[0]["stream_options"], {"include_usage": True})
        self.assertEqual(bodies[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(result["summary"]["aggregate_wall_completion_tokens_per_second"], 4 / 3)

    def test_summary_keeps_missing_counts_missing(self):
        a = self.run_stream(completion())
        b = self.run_stream(completion(False))
        result = client.summarize([a, b])
        self.assertEqual(result["wall_completion_tokens_per_second_samples"], 1)
        self.assertIsNone(result["aggregate_wall_completion_tokens_per_second"])

    def test_invalid_parameters_fail(self):
        for kwargs in ({"max_tokens": 0}, {"timeout": float("inf")}, {"timeout": -1}, {"prompt": " "}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_stream(completion(), **kwargs)
        for kwargs in ({"runs": 0}, {"warmups": -1}, {"runs": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                client.benchmark(self.base, **kwargs)

    def test_redirects_are_not_followed(self):
        self.assertIsNone(client.NoRedirect().redirect_request(None, None, 302, "", {}, "http://example.com"))

    def test_cli_json_and_error_exit(self):
        with patch("compare.models", return_value=["tiny"]), patch("sys.stdout", new_callable=io.StringIO) as stdout:
            self.assertEqual(compare.main(["uzu", "--list-models"]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["models"], ["tiny"])
        with patch("compare.benchmark", side_effect=StreamError("incomplete")), patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(compare.main(["mlx"]), 1)
            self.assertIn("incomplete", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
