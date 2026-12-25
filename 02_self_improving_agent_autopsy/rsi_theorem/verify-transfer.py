"""Verify the test of transfer by a self-editing teacher after a complete student reset."""

from __future__ import annotations

import math
import random
from fractions import Fraction as Q
from itertools import pairwise
from statistics import mean

from rsi_receipts import Records, paired, require

PLAN = "32ffbd7cdfd0454a606597915bf5c4ab1e90b3c1bbf881b7e17e4ea2245564fc"
SEAL = "319caa430374bfd06af046278f25ba8db68bd3430b009f9809a7f453ec04b96b"
MODES = ("self", "fixed", "single")
BASE = "00" * 10


def check(f):
    rng = random.Random(f.p["seed"])
    history = []
    align = 0
    for i, t in enumerate(f.train["rows"]):
        require(t["id"] == i and t["seed"] == rng.getrandbits(128), "parent seed")
        h = t["histories"]
        for key in MODES:
            a = h[key]
            require(a["states"][0] == BASE and len(a["states"]) == 49, "initial")
            for (x, y), e in zip(pairwise(a["states"]), a["steps"], strict=True):
                require(
                    e["before"] == x
                    and e["writer"] == (BASE if key == "fixed" else x)
                    and e["calls"] == 4860,
                    "writer",
                )
                require(
                    e["after"]
                    == y
                    == (e["challenger"] if e["new_score"] > e["old_score"] else x),
                    "confirmation",
                )
                if key != "single":
                    align += int(e["direct_match"])
        history.append(h)
    require(len(history) == 36, "starts")
    rng = random.Random(f.d["seed"])
    jobs = (
        (i, k, j)
        for i in range(36)
        for k in f.p["domains"]
        for j in range(48 if k == "unknown" else 16)
    )
    for (i, k, j), r in zip(jobs, f.audit["rows"], strict=True):
        require(
            r["id"] == i
            and r["domain"] == k
            and r["job"] == j
            and r["seed"] == rng.getrandbits(128),
            "blind draw",
        )
        probe = random.Random(r["seed"])
        probe.getrandbits(128)
        require(
            probe.getrandbits(128) == r["run"] and len(set(r["sources"])) == 3,
            "student",
        )
        required = {history[i][a]["states"][t] for a in MODES for t in f.p["times"]} | {
            f.p["control"],
            f.p["review"],
        }
        require(set(r["outcomes"]) == required, "audit")
        for o in r["outcomes"].values():
            require(
                o["calls"] == 14
                and 14 <= o["work"] <= 14 * 4096
                and o["estimate"] >= o["baseline"]
                and 0 <= r["scores"][o["winner"]][0] <= 1,
                "live",
            )
    return history, align


def summarize(f, h, rows, name):
    def get(r, m, t):
        if m in MODES:
            code = h[r["id"]][m]["states"][t]
        else:
            code = BASE if m == "greedy" else f.p[m]
        z = r["outcomes"][code]
        return r["scores"][z["winner"]][0], z["work"]

    table = []
    results = {}
    finals = {}
    for m in (*MODES, "greedy", "control", "review"):
        scores = []
        for t in f.p["times"] if m in MODES else [48]:
            v, w = zip(*(get(r, m, t) for r in rows), strict=True)
            b = [x > r["blank"] for x, r in zip(v, rows, strict=True)]
            worse = sum(x < r["blank"] for x, r in zip(v, rows, strict=True))
            exact = sum(map(Q, v)) / len(v)
            scores.append(exact)
            table.append(
                {
                    "tasks": name,
                    "arm": m,
                    "round": t,
                    "value": float(exact),
                    "wins": sum(b),
                    "losses": worse,
                    "n": len(rows),
                    "work": mean(w),
                }
            )
        gains = [y - x for x, y in pairwise(scores[:17])]
        prefix = 0
        for j, d in enumerate(gains):
            if d <= 0 or j and 20 * d < 21 * gains[j - 1]:
                break
            prefix += 1
        results[m] = {**table[-1], "prefix": prefix if gains else None}
        finals[m] = (v, b)
    comparisons = {}
    v, b = finals["self"]
    stride = len(rows) // 36
    for m, (a, c) in finals.items():
        if m == "self":
            continue
        deltas = [x - y for x, y in zip(v, a, strict=True)]
        values = [mean(deltas[i : i + stride]) for i in range(0, len(rows), stride)]
        rng = random.Random(53003)
        draws = sorted(math.fsum(rng.choices(values, k=36)) / 36 for _ in range(40000))
        comparisons[m] = {
            "lift": mean(values),
            "followers": sum(x > 0 for x in values),
            "bootstrap95": [draws[999], draws[38999]],
            "blocks": [mean(values[i : i + 12]) for i in (0, 12, 24)],
            "above_blank": paired(c, b),
        }
    return {"arms": results, "paired": comparisons}, table


def main():
    f = Records(__file__, "transfer", "v53/teach_01", PLAN, SEAL)
    h, align = check(f)
    out = {"same_as_direct": align, "tested": 36 * 48 * 2}
    table = []
    for name in ("earlier", "unknown"):
        rows = [
            r
            for r in f.audit["rows"]
            if (r["domain"] == "unknown") == (name == "unknown")
        ]
        out[name], t = summarize(f, h, rows, name)
        table.extend(t)
    f.save(out, table)


if __name__ == "__main__":
    main()
