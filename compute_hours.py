"""Report the timed subset of the founding pretraining archive. Standard library only."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    runs = json.loads((ROOT / "01_pretraining_mirages/data/w2_runs.json").read_text())
    durations = [r["wall_s"] for r in runs]
    keys = {(r["arm"], int(r["seed"]), r["steps"]) for r in runs}
    track = []
    for path in sorted((ROOT / "04_pretraining_dead_ends/data").glob("track1_*.json")):
        data = json.loads(path.read_text())
        for seed, record in data.get("seeds", {}).items():
            arms = record.get("arms")
            if path.name == "track1_phase0_3seed.json":
                arms = {k: v["meta"] for k, v in record.items() if "meta" in v}
            for arm, result in arms.items():
                key = (arm, int(seed), data["config"]["steps"])
                if key in keys:
                    raise ValueError(f"Possible duplicate across timed cohorts: {key}")
                keys.add(key)
                track.append(result["train_time_s"])
    if (len(durations), len(track)) != (161, 102):
        raise ValueError("Timed cohort changed. Review coverage before reporting hours.")
    if not all(math.isfinite(t) and t > 0 for t in durations + track):
        raise ValueError("Invalid timing record")
    for name, values in [("FineWeb wall_s", durations), ("Track 1 train_time_s", track),
                         ("Total", durations + track)]:
        print(f"{name:22} {len(values):3} records   {sum(values)/3600:8.2f} h")
    print("GPU-hour estimate assumes one GPU per run. No cluster allocation data included.")


if __name__ == "__main__":
    main()
