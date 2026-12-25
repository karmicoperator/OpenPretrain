"""A sharp lower bound on accelerating gains, with one initial advantage.

Use no optimization package. Solve the finite robust problem by a weighted
median, then verify primal and dual witnesses in exact rational arithmetic.
Run without arguments to check the supplied certificate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import struct
import zipfile
import zlib
from fractions import Fraction as Q
from itertools import accumulate, pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = 2**48
P = 21
B = 20
RATE = Q(P, B)
N = 18 * 6 * 32
TIMES = 37
PLAN = "19ae4dde8230e7331a6427a7a1871f0cb780d940d484bad1e5757ffe076b6df3"
SEAL = "d8537f7f9cbad670ce49294bba6c3c003c6d125da32c453c4eb25fd6bd131ce6"
PACK = struct.Struct("<8Q")


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def witness(h, d, A):
    """Minimize d.q for a box 0<=q<=1 subject to h.q>=A.

    Inputs are zero-sum lists of integers with an arbitrary common scale.
    Find a dual optimum lambda >= 0. Construct a feasible worst payoff
    attaining the exact same value, which proves sharpness.
    """
    need(len(h) == len(d) and sum(h) == sum(d) == 0, "zero mass")
    limit = sum(max(0, x) for x in h)
    need(A <= limit, "impossible starting bound")
    # Start below all breakpoints with q_i=1 when h_i is negative.
    # Crossing d_i/h_i increases h.q by |h_i|.
    pivots = [(x, y) for x, y in zip(h, d, strict=True) if x]
    if not pivots or A <= -limit:
        lam = Q(0)
    else:

        def pivot(key):
            total = -limit
            for x, y in sorted(pivots, key=key):
                total += abs(x)
                if total >= A:
                    return max(Q(0), Q(y, x))
            raise ValueError("no pivot")

        lam = pivot(lambda pair: pair[1] / pair[0])

    def certify(lam):
        u, v = lam.numerator, lam.denominator
        loss = 0
        hh = 0
        dd = 0
        room = 0
        # Reserve tie mass so that a fractional choice can reach A exactly.
        for x, y in zip(h, d, strict=True):
            z = v * y - u * x
            if z == 0:
                room += abs(x)
            if z < 0 or (z == 0 and x < 0):
                loss += z
                hh += x
                dd += y
        use = max(0, A - hh)
        if use > room or (lam > 0 and hh > A):
            return None
        primal = dd + lam * use
        dual = lam * A + Q(loss, v)
        need(primal == dual and hh + use >= A, "witness equality")
        return dual, lam

    out = certify(lam)
    if out is None:
        out = certify(pivot(lambda pair: Q(pair[1], pair[0])))
    need(out is not None, "no exact optimum")
    return out


def allocation(losses, slope):
    z = [slope * math.log(x) for x in losses]
    w = [math.exp(x - max(z)) for x in z]
    mass = math.fsum(w)
    quota = [M * x / mass for x in w]
    v = [math.floor(x) for x in quota]
    need(0 <= M - sum(v) <= len(v), "rounding")
    for j in sorted(range(len(v)), key=lambda i: v[i] - quota[i])[: M - sum(v)]:
        v[j] += 1
    return tuple(v)


def get():
    with zipfile.ZipFile(HERE / "workshop-records.zip") as z:
        ids = ("plan", "draw", "training", "audit", "sealed")
        raw = {k: z.read(k + ".json") for k in ids}
    h = {k: checksum(x) for k, x in raw.items()}
    p, f, t, a, e = (json.loads(raw[k]) for k in ids)
    need(
        h["plan"] == PLAN == f["plan"]
        and h["training"] == f["training"]
        and h["draw"] == e["draw"]
        and h["audit"] == e["audit"]
        and h["sealed"] == SEAL,
        "record chain",
    )
    need(
        p["at"] < f["at"] < e["at"]
        and len(a["rows"]) == N
        and t["zero_core_drift_100pct"]
        and a["zero_core_drift_100pct"],
        "draw",
    )
    slopes = []
    for j, r in enumerate(t["rows"]):
        need(r["id"] == j, "order")
        g = r["histories"]["self"]
        seq = []
        for saved in g["states"]:
            v = bytes.fromhex(saved)
            need(
                v.startswith(b"HMGROW\x01")
                and len(v) == 47
                and checksum(v[:-32]) == v[-32:].hex(),
                "record",
            )
            seq.append(struct.unpack("<d", v[7:-32])[0])
        need(len(seq) == TIMES and len(g["events"]) == TIMES - 1, "depth")
        for (x, y), row in zip(pairwise(seq), g["events"], strict=True):
            need(x == row["previous"] and row["calls"] == 1560, "cost")
            if row["accepted"]:
                need(
                    y == 2 * x
                    and y == row["proposal"]
                    and row["new"] > row["old"]
                    and row["expression"] == "(g(x)*g(x))",
                    "edit",
                )
            else:
                need(y == x, "reject")
        slopes.append(seq)
    return slopes, a["rows"]


def replay(slopes, rows):
    for i, r in enumerate(rows):
        need(i // 192 == r["id"], "position")
        values = {}
        for beta in slopes[r["id"]]:
            if beta not in values:
                values[beta] = allocation(r["losses"], beta)
            yield values[beta]


def load(slopes, rows):
    raw = zlib.decompress((HERE / "tickets.z").read_bytes())
    need(len(raw) == N * TIMES * PACK.size, "mass count")
    distributions = [[] for _ in range(TIMES)]
    mismatch = 0
    for j, (saved, calc) in enumerate(
        zip(PACK.iter_unpack(raw), replay(slopes, rows), strict=True)
    ):
        idx, t = divmod(j, TIMES)
        eps = max(abs(x - y) for x, y in zip(saved, calc, strict=True))
        need(sum(saved) == M and eps <= 2, "replay")
        mismatch = max(mismatch, eps)
        distributions[t].extend(saved)
        if t == TIMES - 1:
            r = rows[idx]
            win = next(
                k for k, total in enumerate(accumulate(saved)) if total > r["draw"]
            )
            need(
                r["live"]["self"]["parent"] == win and r["live"]["self"]["calls"] == 14,
                "live decision",
            )
    return distributions, checksum(raw), mismatch


def number(x):
    return str(x.numerator) + "/" + str(x.denominator)


def growth(distributions, rows):
    pay = [q.as_integer_ratio() for r in rows for q in r["outcomes"]]
    den = max(d for n, d in pay)
    q = [n * (den // d) for n, d in pay]
    need(min(q) >= 0 and max(q) <= den, "utility bounds")
    scale = M * N
    scores = [
        Q(sum(x * y for x, y in zip(pi, q, strict=True)), scale * den)
        for pi in distributions
    ]
    gains = [b - a for a, b in pairwise(scores)]
    h = [b - a for a, b in zip(*distributions[:2], strict=True)]
    groups = 18
    count = len(h) // groups
    cuts = [slice(i * count, (i + 1) * count) for i in range(groups)]
    A = [Q(sum(x * y for x, y in zip(h[c], q[c], strict=True)), den) for c in cuts]
    need(sum(A) == scale * gains[0] and min(A) > 0, "initial")
    rows_out = []
    # No subsequent payoff enters the robust calculations.
    for t in range(2, TIMES):
        d = [
            B * z - (P + B) * y + P * x
            for x, y, z in zip(*distributions[t - 2 : t + 1], strict=True)
        ]
        worst, lam = witness(h, d, sum(A))
        block = [witness(h[c], d[c], a) for c, a in zip(cuts, A, strict=True)]
        by_origin = sum(z[0] for z in block)
        measured = B * scale * (gains[t - 1] - RATE * gains[t - 2])
        need(worst <= by_origin <= measured, "bound")

        def val(x):
            return float(x / (B * scale))

        rows_out.append(
            {
                "t": t,
                "utility": float(scores[t]),
                "gain": float(gains[t - 1]),
                "ratio": float(gains[t - 1] / gains[t - 2])
                if gains[t - 2] > 0
                else None,
                "one": val(worst),
                "by_origin": val(by_origin),
                "observed": val(measured),
                "dual": number(lam / B),
                "one_exact": number(worst / (B * scale)),
                "by_origin_exact": number(by_origin / (B * scale)),
                "measured_exact": number(measured / (B * scale)),
            }
        )

    def prefix(k):
        return next((r["t"] - 1 for r in rows_out if Q(r[k]) < 0), TIMES - 1)

    return {
        "start": float(scores[0]),
        "first": float(scores[1]),
        "first_gain": number(gains[0]),
        "initial_by_origin": [number(a * groups / scale) for a in A],
        "rate": number(RATE),
        "one": prefix("one_exact"),
        "by_origin": prefix("by_origin_exact"),
        "realized_expectation": prefix("measured_exact"),
    }, rows_out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--recover",
        action="store_true",
        help="Recover integer policy tables on the original platform",
    )
    cli.add_argument("--build", action="store_true")
    opts = cli.parse_args()
    slopes, rows = get()
    if opts.recover:
        x = b"".join(PACK.pack(*v) for v in replay(slopes, rows))
        with (HERE / "tickets.z").open("xb") as f:
            f.write(zlib.compress(x, 7))
        print("table", checksum(x))
        return
    distributions, key, eps = load(slopes, rows)
    need(
        key == "86e69c855db5d61bcfc5aa52cffd44187f488637efaa90fb7e07b46abaa5e1b6",
        "PC policy table",
    )
    result, curves = growth(distributions, rows)
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(curves[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(curves)
    data = {
        "table_hash": key,
        "plan": PLAN,
        "sealed": SEAL,
        "zero_core_drift_100pct": True,
        **result,
    }
    for name, s in (
        ("certificate.json", json.dumps(data, sort_keys=True, indent=2) + "\n"),
        ("certificate.csv", f.getvalue()),
    ):
        file = HERE / name
        if opts.build:
            file.write_bytes(s.encode())
        else:
            need(file.read_bytes() == s.encode(), name)
    print("Verified", N, "jobs,", key, "replay discrepancy", eps, "tickets")
    print(
        "Prefixes", result["one"], result["by_origin"], result["realized_expectation"]
    )


if __name__ == "__main__":
    main()
