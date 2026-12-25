"""Enumerate all paired outcomes consistent with the archived v23 aggregate counts.

The hypothetical route keeps the incumbent on repair requests and uses the new
policy for generation. No model is run. The arithmetic assumes exact replay of
both arms, including the planned route's classification and batching behavior.
Optional --repo verifies every possibility against the project's real dev gate.
"""
from __future__ import annotations
import argparse
from itertools import product
import json
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DOMAINS = ("compiled_polyglot", "python_algo", "swe_debug")
SIZES = dict.fromkeys(DOMAINS, 40)


def tail(w, l):
    return sum(comb(w+l,k) for k in range(w,w+l+1)) / 2**(w+l)


def feasible(row):
    """For each domain, gains = losses + the observed net change."""
    options = []
    for d in DOMAINS:
        delta, parent = row["delta"][d], row["parent"][d]
        cap = min(parent, SIZES[d]-parent-delta, row["losses"])
        options.append(range(max(0,-delta), cap+1))
    for losses in product(*options):
        if sum(losses) != row["losses"]:
            continue
        pairs = [(l+row["delta"][d],l) for l,d in zip(losses,DOMAINS)]
        if sum(w for w,_ in pairs) == row["gains"]:
            yield pairs


def dev_gate_counts(w, l, deltas):
    return (w-l >= 2 and round(100*(w-l)/120,3) >= 1.5
            and round(tail(w,l),6) <= .1 and min(deltas) >= -1)


def crosscheck(gate, row, pairs):
    # Canonical Boolean vectors for *counts*, never represented as observed item IDs.
    b, c, labels = [], [], []
    for d,(w,l) in zip(DOMAINS,pairs):
        parent = row["parent"][d]
        both = parent-l
        neither = SIZES[d]-parent-w
        assert min(both,neither,w,l) >= 0
        b.extend([True]*(both+l)+[False]*(w+neither))
        c.extend([True]*both+[False]*l+[True]*w+[False]*neither)
        labels.extend([d]*SIZES[d])
    g = gate(b,c,strata=labels)
    w,l = map(sum,zip(*pairs))
    assert (g.n_wins,g.n_losses)==(w,l)
    assert abs(g.mcnemar_p-tail(w,l))<1e-6
    assert g.promoted==dev_gate_counts(w,l,[a-b for a,b in pairs])


def estimate(row,gate=None):
    possibilities=set()
    skipped = 0
    for observed in feasible(row):
        routed = observed[:2]+[(0,0)]
        w,l=map(sum,zip(*routed))
        if gate:
            crosscheck(gate,row,observed)
            crosscheck(gate,row,routed)
        possibilities.add((w,l))
        skipped += 1
    if not possibilities:
        raise ValueError("inconsistent stratum counts")
    if abs(row["p"]-tail(row["gains"],row["losses"])) >= 1e-6:
        raise ValueError("recorded p-value inconsistent with counts")
    deltas=[row["delta"][d] if d!="swe_debug" else 0 for d in DOMAINS]
    checks=[dev_gate_counts(w,l,deltas) for w,l in possibilities]
    return {
        "job":row["job"], "cycle":row["cycle"], "k":row["k"],
        "parent":row["baseline"], "global":row["candidate"],
        "generation_only_projection":row["baseline"]+sum(deltas),
        "possible_gains_losses":sorted(possibilities),
        "p_range":[round(fn(tail(w,l) for w,l in possibilities),6) for fn in (min,max)],
        "dev_gate_projection":"all" if all(checks) else "some" if any(checks) else "none",
        "feasible_domain_allocations":skipped,
    }


def run(gate=None):
    rows=json.loads((HERE/"cycles.json").read_text())
    results=[estimate(t,gate) for t in rows if t.get("delta")]
    return dict(method="Retrospective conditional projection. No candidate approved or run.",results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path)
    args=parser.parse_args()
    verifier=None
    if args.repo:
        sys.path.insert(0,str(args.repo/"src"))
        from hivemind.v23.stratified_dev_gate import evaluate_paired_promotion_gate as verifier
    print(json.dumps(run(verifier),indent=2))
