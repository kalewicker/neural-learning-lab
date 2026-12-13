"""Closed, bounded JSON lines for the reference agent."""
import json
from .dsl import vector

LIMIT = 1024


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate field")
    return obj


def validate(kind, value):
    if kind == "vector":
        return vector(value)
    if kind == "command":
        if value not in ("query", "stop"):
            raise ValueError("invalid command")
    elif kind == "snapshot":
        if type(value) is not dict or set(value) != {"reads", "prediction", "sizes"}:
            raise ValueError("invalid fields")
        if type(value["reads"]) is not int or value["reads"] < 0:
            raise ValueError("invalid work")
        for field, low in (("prediction", 0), ("sizes", 1)):
            xs = value[field]
            if type(xs) is not list or len(xs) != 3 or any(
                type(x) is not int or not low <= x < low+86 for x in xs
            ):
                raise ValueError(field)
    else:
        raise ValueError(kind)
    return value


def send(stream, kind, value):
    data = json.dumps(validate(kind, value)) + "\n"
    if len(data) > LIMIT:
        raise ValueError("oversized message")
    stream.write(data)
    stream.flush()


def receive(stream, kind):
    line = stream.readline(LIMIT+1)
    if not line.isascii() or len(line) > LIMIT or not line.endswith("\n"):
        raise ValueError("invalid message framing")
    return validate(kind, json.loads(line, object_pairs_hook=unique))
