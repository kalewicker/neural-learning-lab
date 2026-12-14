"""Select from a three-response prefix. No family metadata in the worker."""
import json
import sys
from functools import lru_cache

from e07_worker import additions, solve
from e07e_worker import ordered


@lru_cache(16)
def candidates(body):
    return list(additions(body, 1))


def screen(library, prefix):
    if len(prefix) != 3:
        raise ValueError("expected three observations")
    counts = []
    visits = 0
    for body in library:
        count = 0
        for _, cost, _, fn, _ in candidates(body):
            for x, y in prefix:
                visits += cost
                if fn(x) != y[0]:
                    break
            else:
                count += 1
        counts.append(count)
    best = max(counts, default=0)
    return dict(counts=counts, visits=visits,
                selected=library[counts.index(best)] if best else None)


@lru_cache(17)
def entries(body):
    return ordered([body] if body else [], "original")


def adapt(tape, selected, visits):
    lib = [selected] if selected else []
    if selected and len(selected) != 6:
        raise ValueError("expected six-token core")
    return solve(entries(selected), lib, 1_000_000 - visits, tape)


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        action = {"screen": screen, "adapt": adapt}[request.pop("action")]
        print(json.dumps(action(**request)), flush=True)
