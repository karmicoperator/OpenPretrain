"""Build the human and machine views of the founding experiments from verified metrics."""
import argparse
import csv
import io
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METRICS = ROOT / "04_pretraining_dead_ends/verified_metrics.json"


def results():
    records = json.loads((HERE / "records.json").read_text())
    metrics = json.loads(METRICS.read_text())
    loss = metrics["graveyard_bars"]
    if len(loss) != 20 or len(records) != 23:
        raise ValueError("Expected 20 loss comparisons and 3 diagnostic checks")
    weight = metrics["weight_tying_shrinkage"]
    trials = metrics["fe_distill"]
    vocab = metrics["vocab_toy_mirage"]
    checks = {
        "OP-21": ("Weight sharing", f"Loss advantage fell from {-weight['dL_98M_mN']:.1f} to "
                  f"{-weight['dL_295M_mN']:.1f} millinats. Runtime was {weight['wall_x']:.2f}× the control."),
        "OP-22": ("Distillation", f"Mean accuracy was {trials['mean_acc_pct']:.2f}% across "
                  f"{trials['n']} trials. Best accuracy was {trials['max_acc_pct']:.2f}%."),
        "OP-23": ("Scale", f"Vocabulary parameters accounted for {vocab['vocab_share_pct']:.1f}% of the gain."),
    }
    for i, row in enumerate(records, 1):
        key = row["id"]
        if key != f"OP-{i:02d}" or not row["records"]:
            raise ValueError(f"Check the ID and evidence for {key}")
        for path in row["records"]:
            if not (ROOT / path).exists():
                raise FileNotFoundError(path)
        if key in checks:
            category, observation = checks[key]
            delta = ""
        else:
            result = loss[i - 1]
            if result["name"] != row["name"]:
                raise ValueError(f"Verifier and index disagree for {key}")
            category = result["cat"]
            delta = f"{result['dL_mN']:.2f}"
            observation = f"+{delta} mN"
        yield dict(**row, category=category, observation=observation, delta=delta)


def render(rows):
    csv_text = io.StringIO()
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerow(["id", "category", "experiment", "control", "delta_nll_millinats", "other_result", "evidence"])
    sections = {}
    for r in rows:
        writer.writerow([r["id"], r["category"], r["name"], r["control"], r["delta"],
                         "" if r["delta"] else r["observation"], " | ".join(r["records"])])
        group = r["category"] if r["delta"] else "Scale and diagnostic checks"
        links = " · ".join(f"[{i}](../{path})" for i, path in enumerate(r["records"], 1))
        line = f'| {r["id"]} | {r["name"]} | {r["control"]} | {r["observation"]} | {links} |'
        sections.setdefault(group, []).append(line)
    tables = []
    for title, lines in sections.items():
        heading = title.replace(" / ", " and ").replace("Aux", "auxiliary losses").replace("Halting", "halting")
        tables.append(f"## {heading}\n\n| ID | Experiment | Control | Result | Logs |\n"
                      "| --- | --- | --- | --- | --- |\n" + "\n".join(lines))
    return csv_text.getvalue(), "\n\n".join(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report stale files without writing")
    args = parser.parse_args()
    csv_text, tables = render(list(results()))
    index = HERE / "README.md"
    start, end = "<!-- begin catalog -->", "<!-- end catalog -->"
    before, remainder = index.read_text().split(start)
    _, after = remainder.split(end)
    content = before + start + "\n\n" + tables + "\n\n" + end + after
    for path, expected in [(index, content), (HERE / "results.csv", csv_text)]:
        if args.check:
            if not path.exists() or path.read_text() != expected:
                raise SystemExit(f"Stale {path.name}. Run python3 experiments/catalog.py")
        else:
            path.write_text(expected)
    for doc in [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *HERE.rglob("README.md")]:
        for url in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if not url.startswith(("https://", "http://", "#")):
                if not (doc.parent / url.split("#")[0]).exists():
                    raise SystemExit(f"Broken link in {doc.name}: {url}")
    print("Checked 23 experiment IDs, evidence paths, CSV, tables and local documentation links.")


if __name__ == "__main__":
    main()
