"""Reconstruct all program selection distributions and exact expected scores."""

from __future__ import annotations

import math
import random
import struct
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import accumulate, pairwise
from statistics import mean

from rsi_receipts import Records, paired, require, sha

PLAN = "19ae4dde8230e7331a6427a7a1871f0cb780d940d484bad1e5757ffe076b6df3"
SEAL = "d8537f7f9cbad670ce49294bba6c3c003c6d125da32c453c4eb25fd6bd131ce6"
MASS = 1 << 48
DOMAINS = {"text": 8, "numbers": 16, "packing": 6, "order": 1, "routes": 5, "table": 24}


def law(x):
    data = bytes.fromhex(x)
    require(
        len(data) == 47
        and data.startswith(b"HMGROW\x01")
        and sha(data[:-32]) == data[-32:].hex(),
        "record",
    )
    q = struct.unpack("<d", data[7:-32])[0]
    require(-64 <= q <= 64, "range")
    return q


def allocate(marks, losses, q):
    if q is None:
        i = marks.index(max(marks))
        return tuple(MASS * int(j == i) for j in range(8))
    z = [q * math.log(x) for x in losses]
    u = max(z)
    v = [math.exp(x - u) for x in z]
    total = math.fsum(v)
    quotas = [MASS * w / total for w in v]
    output = list(map(math.floor, quotas))
    n = MASS - sum(output)
    require(0 <= n <= 8, "rounding")
    for j in sorted(range(8), key=lambda i: quotas[i] - output[i], reverse=True)[:n]:
        output[j] += 1
    require(sum(output) == MASS and min(output) >= 0, "mass")
    return tuple(output)


def interval(x):
    gains = [b - a for a, b in pairwise(x)]
    if gains[0] <= 0:
        return {"count": 0, "minimum": None}
    quotients = []
    for prev, nex in pairwise(gains):
        if nex * 20 < 21 * prev:
            break
        quotients.append(nex / prev)
    return {
        "count": 1 + len(quotients),
        "minimum": round(float(min(quotients)), 9) if quotients else None,
    }


def load(h, p):
    rng = random.Random(p["seed"])
    states = []
    for i, r in enumerate(h):
        require(r["id"] == i and rng.getrandbits(128) == r["seed"], "train seed")
        g = r["histories"]
        data = {k: [law(x) for x in a["states"]] for k, a in g.items()}
        require(
            all(len(data[k]) == 25 for k in ("robust", "least_squares")), "transfer"
        )
        for mode, parent in (("self", "robust"), ("fast", "least_squares")):
            seq = data[mode]
            require(len(seq) == 37 and seq[0] == data[parent][0], "start")
            for (x, y), ev in zip(pairwise(seq), g[mode]["events"], strict=True):
                require(ev["previous"] == x and ev["calls"] == 1560, "teacher cost")
                if ev["accepted"]:
                    require(
                        ev["new"] > ev["old"]
                        and ev["proposal"] == y
                        and ev["expression"] == "(g(x)*g(x))"
                        and y == 2 * x,
                        "rewrite",
                    )
                else:
                    require(y == x, "refuse")
        states.append({**data, "greedy": [None], "inverse": [-1.0], "uniform": [0.0]})
    return states


def assess(r, laws, den):
    n = DOMAINS[r["domain"]]
    marks = r["marks"]
    losses = [1.0 - x + 0.5 / n for x in marks]
    require(
        losses == r["losses"]
        and r["calls"] == 65
        and len(set(r["codes"])) == 8
        and len(set(r["sources"])) == 3,
        "shape",
    )
    require(
        0 <= r["draw"] < MASS
        and 0 <= r["blank"] <= 1
        and len(r["outcomes"]) == 8
        and min(r["outcomes"]) >= 0
        and max(r["outcomes"]) <= 1,
        "outcomes",
    )
    pay = [a * (den // b) for a, b in (x.as_integer_ratio() for x in r["outcomes"])]
    values = {}
    for seq in laws.values():
        for q in seq:
            if q in values:
                continue
            alloc = allocate(marks, losses, q)
            index = next(j for j, s in enumerate(accumulate(alloc)) if s > r["draw"])
            exact = sum(w * z for w, z in zip(alloc, pay, strict=True))
            x = r["outcomes"][index]
            values[q] = (exact, index, x, x > r["blank"], r["work"][index])
    for k, run in r["live"].items():
        _, j, _, _, work = values[laws[k][-1]]
        require(
            j == run["parent"]
            and run["code"] == r["selected"][j]
            and run["draw"] == r["draw"]
            and run["calls"] == 14
            and run["work"] == work,
            "live",
        )
    return values


def summarize(entries, states, den):
    stats = {}
    table = []
    for name, seq in states[0].items():
        rows = []
        exact = []
        actual = []
        for t in range(len(seq)):
            results = [z[states[r["id"]][name][t]] for r, z in entries]
            x = Q(sum(z[0] for z in results), den * MASS * len(entries))
            y = Q(
                sum(
                    a * (den // b)
                    for a, b in (z[2].as_integer_ratio() for z in results)
                ),
                den * len(entries),
            )
            exact.append(x)
            actual.append(y)
            rows.append(
                {
                    "name": name,
                    "revision": t,
                    "expected": float(x),
                    "realized": float(y),
                    "gains": sum(z[3] for z in results),
                    "losses": sum(
                        z[2] < r["blank"]
                        for z, (r, _) in zip(results, entries, strict=True)
                    ),
                    "public_work": mean(z[4] for z in results),
                }
            )
        stats[name] = {
            "expected": interval(exact) if len(seq) > 1 else None,
            "realized": interval(actual) if len(seq) > 1 else None,
            "first": rows[0],
            "end": rows[-1],
            "expected_lift": float(exact[-1] - exact[0]),
            "score_at_12": rows[12] if len(seq) > 12 else None,
        }
        table.extend(rows)

    def win(k, t=-1):
        return [z[states[r["id"]][k][t]][3] for r, z in entries]

    pairs = {}
    for k in ("self", "robust", "fast"):
        pairs[k] = {m: paired(win(m), win(k)) for m in states[0] if m != k}
        for t in (0, 12):
            pairs[k][str(t)] = paired(win(k, t), win(k))
    audit = Counter()
    for r, z in entries:
        _, j, x, hit, _ = z[states[r["id"]]["self"][-1]]
        audit[
            "better"
            if hit
            else "worse"
            if x < r["blank"]
            else "blank"
            if r["codes"][0] == r["selected"][j]
            else "tie"
        ] += 1
    return {
        "n": len(entries),
        "blank": mean(r["blank"] for r, z in entries),
        "metrics": stats,
        "paired": pairs,
        "failure": dict(audit),
    }, table


def main():
    f = Records(__file__, "workshop", "v51/search_01", PLAN, SEAL)
    require(
        f.p["domains"] == list(DOMAINS)
        and len(f.train["rows"]) == f.p["starts"] == 18
        and f.p["repeats"] == 32,
        "plan",
    )
    h = f.train["rows"]
    states = load(h, f.p)
    records = f.audit["rows"]
    rng = random.Random(f.d["seed"])
    den = max(x.as_integer_ratio()[1] for r in records for x in r["outcomes"])
    groups = defaultdict(list)
    indices = ((i, d, j) for i in range(18) for d in DOMAINS for j in range(32))
    for (i, d, j), r in zip(indices, records, strict=True):
        require(
            r["id"] == i
            and r["domain"] == d
            and r["job"] == j
            and r["seed"] == rng.getrandbits(128),
            "task",
        )
        check = random.Random(r["seed"])
        check.getrandbits(128)
        require(check.getrandbits(128) == r["run"], "draw")
        vals = assess(r, states[i], den)
        for g in ("all", d, "block-" + str(i // 6 + 1), f"{d}-{i // 6 + 1}"):
            groups[g].append((r, vals))
    stats = {}
    table = []
    for g, items in groups.items():
        stats[g], rows = summarize(items, states, den)
        table.extend({"group": g, **r} for r in rows)
    decisions = {
        m: [sum(x["accepted"] for x in t["histories"][m]["events"]) for t in h]
        for m in ("self", "fast")
    }
    f.save(
        {
            "groups": stats,
            "changes": decisions,
            "live_confirmations": sum(len(r["live"]) for r in records),
            "meta_calls_per_teacher": 36 * 1560,
        },
        table,
    )


if __name__ == "__main__":
    main()
