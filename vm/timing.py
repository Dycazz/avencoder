"""Stage timings. Every command reports how long each stage took."""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager


class Stages:
    def __init__(self, quiet: bool = False):
        self.seconds: dict[str, float] = {}
        self.quiet = quiet

    @contextmanager
    def __call__(self, name: str):
        if not self.quiet:
            print(f"  {name}...", file=sys.stderr, flush=True)
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = round(time.perf_counter() - start, 3)

    def table(self) -> str:
        width = max((len(n) for n in self.seconds), default=0)
        lines = [f"  {n:<{width}}  {s:8.2f} s" for n, s in self.seconds.items()]
        lines.append(f"  {'total':<{width}}  {sum(self.seconds.values()):8.2f} s")
        return "\n".join(lines)
