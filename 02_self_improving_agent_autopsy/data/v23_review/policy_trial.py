"""One predeclared speed-only comparison for a training policy.

Run python3 policy_trial.py trial.json. Never publishes weights or reads a benchmark.
Inputs are per-task booleans on fresh, internal, non-training transfer families.
All costs must include scheduling, model startup, rejected updates and the retention check.
See REVIEW.md for the protocol and test_policy.py for a synthetic input builder.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys

# Proposed pilot protocol. Freeze before collecting any measurements.
PAIRS = 5
MIN_RETAINED_NEW = 4
MAX_TIME_RATIO = 0.85
MAX_KL = 0.08


def _positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("missing or invalid cost")
    return value


def _results(rows, check=None):
    if (not isinstance(rows, dict) or not rows
            or any(not isinstance(k, str) or not k or type(v) is not bool for k, v in rows.items())):
        raise ValueError("each transfer family needs one Boolean result")
    if check is not None and rows.keys() != check.keys():
        raise ValueError("unpaired task IDs or missing follow-up")
    return {key for key, solved in rows.items() if solved}


def _assess_arm(arm, initial, start):
    now = _results(arm["immediate"], initial)
    later = _results(arm["delayed"], initial)
    kept = now & later
    wall = _positive(arm["wall_s"])
    gpu = _positive(arm["gpu_s"])
    kl = arm["max_kl"]
    if type(kl) not in (float, int) or not math.isfinite(kl) or kl < 0:
        raise ValueError("invalid KL divergence")
    problems = []
    for key in ("firewall_ok", "core_exact", "paired_gate_ok", "restart_ok", "complete_costs"):
        if arm[key] is not True:
            problems.append(key)
    if kl > MAX_KL:
        problems.append("KL bound")
    if start - kept:
        problems.append("prior solve lost")
    if len(kept - start) < MIN_RETAINED_NEW:
        problems.append("target not reached")
    return {
        "gained": len(kept - start),
        "lost": len(start - kept),
        "retained_net_per_gpu_hour": round((len(kept) - len(start)) * 3600 / gpu, 4),
        "issues": problems,
        "wall_s": wall, "gpu_s": gpu,
    }, now, later


def assess(trial):
    if trial.get("scope") != "internal_transfer" or trial.get("reserved_families_excluded") is not True:
        raise ValueError("use fresh internal transfer families only")
    if len(trial["pairs"]) != PAIRS:
        raise ValueError("this fixed pilot needs five independent paired runs")
    reports, seeds, used = [], set(), set()
    identities = set()
    for pair in trial["pairs"]:
        seed = pair["seed"]
        if type(seed) is not int or seed in seeds:
            raise ValueError("each pair needs its own seed")
        seeds.add(seed)
        old, new = pair["incumbent"], pair["challenger"]
        if not old["policy"] or not new["policy"] or old["policy"] == new["policy"]:
            raise ValueError("specify two different frozen policy IDs")
        keys = ("spine", "recipe", "checkpoint", "hardware", "protocol")
        for key in keys:
            if not old[key] or old[key] != new[key]:
                raise ValueError("arm mismatch for " + key)
        identities.add((old["policy"],new["policy"],*(old[k] for k in keys)))
        initial = pair["initial"]
        start = _results(initial)
        if used.intersection(initial):
            raise ValueError("families repeated across evaluation pairs")
        used.update(initial)
        a, a0, a1 = _assess_arm(old, initial, start)
        b, b0, b1 = _assess_arm(new, initial, start)
        reasons = []
        if a["issues"] or b["issues"]:
            reasons.append("invalid run or missed target")
        if a0 - b0 or a1 - b1:
            reasons.append("challenger dropped an incumbent solve")
        if b["wall_s"] > MAX_TIME_RATIO*a["wall_s"]:
            reasons.append("insufficient elapsed time reduction")
        if b["gpu_s"] > a["gpu_s"]:
            reasons.append("higher GPU cost")
        reports.append({"seed":seed, "incumbent":a, "challenger":b, "reasons":reasons})
    if len(identities) != 1:
        raise ValueError("comparison changed during the trial")
    return {
        "qualifies_for_policy_canary": all(not r["reasons"] for r in reports),
        "model_publication_authorized": False,
        "reports":reports,
    }


if __name__ == "__main__":
    print(json.dumps(assess(json.loads(Path(sys.argv[1]).read_text())), indent=2))
