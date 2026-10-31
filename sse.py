"""Incremental UTF-8 event framing for a streaming chat response."""

import codecs


class StreamError(ValueError):
    """The endpoint did not return a complete, valid chat stream."""


def events(chunks, limit=1_048_576):
    """Yield SSE data fields, handling arbitrary byte boundaries and CR/LF."""
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    line = []
    fields = []
    size = 0
    after_cr = False

    def consume():
        nonlocal fields, size
        text = "".join(line)
        line.clear()
        if not text:
            value = "\n".join(fields) if fields else None
            fields = []
            size = 0
            return value
        key, separator, value = text.partition(":")
        if key == "data":
            value = value[1:] if value.startswith(" ") else value
            fields.append(value if separator else "")
        return None

    try:
        for chunk in chunks:
            if not isinstance(chunk, bytes):
                raise StreamError("Stream chunks must be bytes.")
            for character in decoder.decode(chunk):
                if after_cr:
                    after_cr = False
                    if character == "\n":
                        continue
                if character in "\r\n":
                    value = consume()
                    after_cr = character == "\r"
                    if value is not None:
                        yield value
                else:
                    line.append(character)
                    size += 1
                    if size > limit:
                        raise StreamError("An SSE event exceeded the size limit.")
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise StreamError("The event stream contains invalid UTF-8.") from exc
    if line or fields:
        raise StreamError("The endpoint closed in the middle of an SSE event.")
