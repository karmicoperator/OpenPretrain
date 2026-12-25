"""Online work selection for v23. Only scores previously observed independent training repairs.

A training repair is a data-efficiency proxy. Keep it separate from promotion
and sealed evaluation. One policy instance owns one stream of observations.
"""
from __future__ import annotations
import json
import math
import os
import tempfile
from pathlib import Path


class DepthPolicy:
    """Bounded depth selection with warmup, time-normalized reward and forced exploration."""

    def __init__(self, context: str):
        if not isinstance(context, str) or not context:
            raise ValueError("a model/recipe and workload identity is required")
        self.context = context
        self.counts = [0, 0, 0]
        self.seconds = [0.0, 0.0, 0.0]
        self.gains = [0, 0, 0]
        self.seen = set()
        self.events = set()

    def choose(self, allowed=(1, 2, 3)) -> int:
        # Use each action once, then explore the least-used action every tenth round.
        t = sum(self.counts)
        if not allowed or any(type(d) is not int or d not in (1, 2, 3) for d in allowed):
            raise ValueError("invalid action set")
        arms = sorted({d - 1 for d in allowed})
        least = min(arms, key=lambda i: self.counts[i])
        if self.counts[least] == 0 or (t + 1) % 10 == 0:
            return least + 1
        # Only use the selected arm's past yield. The bonus is in units of
        # independent repairs per wave. Both terms are divided by actual cost.
        def score(i):
            n = self.counts[i]
            return (self.gains[i] + math.sqrt(2 * n * math.log(t))) / self.seconds[i]
        return 1 + max(arms, key=score)

    def observe(self, event_id: str, depth: int, gpu_seconds: float, eligible: list[str]) -> int:
        """Consume one completed wave. Count a family once, including across restarts."""
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("missing event identity")
        if event_id in self.events:
            raise ValueError("duplicate observation")
        if type(depth) is not int or depth not in (1, 2, 3):
            raise ValueError("unknown action")
        if type(gpu_seconds) not in (int, float) or not math.isfinite(gpu_seconds) or gpu_seconds <= 0:
            raise ValueError("invalid duration")
        if not isinstance(eligible, list) or any(not isinstance(x, str) or not x for x in eligible):
            raise ValueError("invalid repair identities")
        new = set(eligible).difference(self.seen)
        self.counts[depth-1] += 1
        self.seconds[depth-1] += gpu_seconds
        self.gains[depth-1] += len(new)
        self.seen.update(new)
        self.events.add(event_id)
        return len(new)

    def save(self, path: Path):
        data = dict(vars(self), seen=sorted(self.seen), events=sorted(self.events), schema=1)
        path = Path(path)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                json.dump(data, f, sort_keys=True, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, context: str):
        d = json.loads(Path(path).read_text())
        if d.get("schema") != 1 or d.get("context") != context:
            raise ValueError("incompatible policy state")
        obj = cls(context)
        for name in ("counts", "gains", "seconds"):
            vals = d[name]
            if not isinstance(vals, list) or len(vals) != 3 or any(
                type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in vals
            ):
                raise ValueError("invalid statistics")
            if name != "seconds" and any(type(v) is not int for v in vals):
                raise ValueError("expected counts")
            setattr(obj, name, vals)
        for key in ("seen", "events"):
            if (not isinstance(d[key], list) or any(not isinstance(x, str) or not x for x in d[key])
                    or len(set(d[key])) != len(d[key])):
                raise ValueError("invalid identities")
        obj.seen = set(d["seen"])
        obj.events = set(d["events"])
        if (len(obj.seen) != sum(obj.gains) or len(obj.events) != sum(obj.counts)
                or any(n == 0 and g > 0 for n, g in zip(obj.counts, obj.gains))
                or any((n == 0) != (s == 0) for n,s in zip(obj.counts, obj.seconds))):
            raise ValueError("inconsistent policy state")
        return obj
