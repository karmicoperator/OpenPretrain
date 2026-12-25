"""Replay the recorded worker schedule with one depth decision per complete three-wave block.

Run with Python 3.10+. No network, model, raw prompts, generated code or sealed outcomes.
Data contain only hashed pipeline IDs, wave indices, and worker timing.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import json
from depth_policy import DepthPolicy

DATA = Path(__file__).resolve().parent / "waves.jsonl"
CONTEXT = "K112-default-prompt-v0"


def blocks_from(trace):
    groups = defaultdict(dict)
    for t in trace:
        key = (t["worker"], (t["wave"]-1)//3)
        if t["depth"] in groups[key]:
            raise ValueError("duplicate observation")
        groups[key][t["depth"]] = t
    return {k:b for k,b in groups.items() if set(b)=={1,2,3}}


def replay(blocks, mode, field="eligible", budget=None, restart_at=None, start_at=None):
    # Select before any of the three outcomes in a block are seen.
    # Even a fast observation is withheld until its entire block has finished.
    events = []
    for key, b in blocks.items():
        events.append((min(x['ts']-x['seconds'] for x in b.values()),0,key))
        events.append((max(x['ts'] for x in b.values()),1,key))
    events.sort()
    learner = DepthPolicy(CONTEXT)
    actions = {}
    observed = []
    for ts, phase, key in events:
        if phase == 0:
            if mode == "adaptive":
                depth = learner.choose()
            elif mode == "adaptive23":
                depth = learner.choose(allowed=(2, 3))
            elif mode.startswith("rotate"):
                depth = (len(actions) + int(mode[-1])) % 3 + 1
            else:
                depth = int(mode[-1])
            actions[key] = depth
        else:
            d = actions[key]
            t = blocks[key][d]
            # Truncate only at complete observations. Do not substitute cheaper blocks.
            if budget is not None and sum(learner.seconds)+t["seconds"]>budget:
                break
            gain = learner.observe(f"{key[0]}-{key[1]}", d, t["seconds"], t[field])
            if start_at is not None and min(r["ts"]-r["seconds"] for r in blocks[key].values()) < start_at:
                continue
            observed.append((d, gain, t['seconds']))
            if restart_at and len(observed)==restart_at[0]:
                learner.save(restart_at[1])
                learner = DepthPolicy.load(restart_at[1], CONTEXT)
    def summary(rows):
        gain = sum(r[1] for r in rows)
        sec = sum(r[2] for r in rows)
        return {"count":len(rows), "seconds":round(sec,2), "new_chains":gain,
                "per_gpu_hour":round(gain*3600/sec,3) if sec else None,
                "depth_counts":[sum(r[0]==d for r in rows) for d in (1,2,3)]}
    return {**summary(observed), "first_24":summary(observed[:24]),
            "after_first_24":summary(observed[24:])}


def evaluate(trace):
    blocks=blocks_from(trace)
    out={"n_waves":len(trace),"n_blocks":len(blocks),"discarded_waves":len(trace)-len(blocks)*3}
    for field in ("eligible","strict","all_recoveries"):
        report={}
        for key,budget in (("equal_decisions",None),("two_worker_hours",7200)):
            stats={mode:replay(blocks, mode, field, budget) for mode in
                   ["rotate0","rotate1","rotate2","fixed1","fixed2","fixed3","adaptive","adaptive23"]}
            rates=[stats[f"rotate{i}"]["per_gpu_hour"] for i in range(3)]
            mean=sum(rates)/3
            stats["mean_rotating_rate"]=round(mean,3)
            stats["adaptive_vs_mean_rotation"]=round(stats["adaptive"]["per_gpu_hour"]/mean,3) if mean else None
            report[key]=stats
        out[field]=report
    return out

def later_results(trace, start_at=1797813120):
    # Warm each method on its earlier selections. Count only blocks which started
    # after 00:32 UTC. The later window is a sensitivity check, not a randomized trial.
    blocks = blocks_from(trace)
    modes = ["rotate0","rotate1","rotate2","fixed1","fixed2","fixed3","adaptive","adaptive23"]
    stats = {mode: replay(blocks, mode, start_at=start_at) for mode in modes}
    stats["mean_rotating_rate"] = round(sum(stats[f"rotate{i}"]["per_gpu_hour"] for i in range(3))/3, 3)
    return {"start_utc": "2026-12-21T00:32:00Z", "waves_including_warmup": len(trace), "metrics": stats}


def all_results():
    trace = [json.loads(l) for l in DATA.read_text().splitlines()]
    later = [json.loads(l) for l in DATA.with_name("later_waves.jsonl").read_text().splitlines()]
    return {**evaluate(trace), "later_check":later_results(trace + later)}


if __name__=="__main__":
    print(json.dumps(all_results(),indent=2))
