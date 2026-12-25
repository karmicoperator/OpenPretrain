"""Portable reading, hashing, paired statistics and report generation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import zipfile
from pathlib import Path


def require(ok, description):
    if not ok:
        raise ValueError(description)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def paired(a, b):
    rows = list(zip(a, b, strict=True))
    plus = sum(int(bool(y) and not x) for x, y in rows)
    minus = sum(int(bool(x) and not y) for x, y in rows)
    k = plus + minus
    p = min(
        1.0, 2 * sum(math.comb(k, i) for i in range(min(plus, minus) + 1)) / (1 << k)
    )
    return {
        "n": len(rows),
        "baseline": sum(int(bool(x)) for x, _ in rows),
        "result": sum(int(bool(y)) for _, y in rows),
        "gained": plus,
        "lost": minus,
        "p": p,
    }


class Records:
    """Portable scripts have no dependency on the project checkout or GPU."""

    def __init__(
        self,
        script,
        name,
        study,
        plan,
        seal,
        *,
        extras=(),
        dependencies=(),
        single=False,
    ):
        cli = argparse.ArgumentParser()
        cli.add_argument(
            "--build",
            type=Path,
            help="Build from the corresponding checkout and records",
        )
        cli.add_argument("--full", action="store_true")
        cli.add_argument("--workers", type=int, default=4)
        args = cli.parse_args()
        self.name = name
        self.full = args.full
        self.workers = max(1, args.workers)
        self.build = args.build is not None
        here = Path(script).resolve()
        self.dir = args.build if self.build else here.parent
        archive = self.path("records.zip")
        self.output = self.path("results.json")
        members = (
            ("plan.json", "sealed.json", "rows.json")
            if single
            else (
                "plan.json",
                "sealed.json",
                "training.json",
                "draw.json",
                "audit.json",
            )
        )
        if self.build:
            folder = here.parents[1] / "state" / study
            self.dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as f:
                for k in (*members, *extras):
                    f.writestr(k, (folder / k).read_bytes())
            shutil.copyfile(here, self.dir / ("verify-" + name + ".py"))
            for dep in ("rsi_receipts.py", *dependencies):
                shutil.copyfile(here.parent / dep, self.dir / dep)
        with zipfile.ZipFile(archive) as f:
            require(sorted(f.namelist()) == sorted((*members, *extras)), "archive list")
            self.raw = {k: f.read(k) for k in f.namelist()}
        require(
            self.digest("plan") == plan and self.digest("sealed") == seal, "outer seals"
        )
        self.p = self.get("plan")
        self.seal = self.get("sealed")
        require(not self.p.get("mini"), "smoke")
        if single:
            require(
                self.seal["plan"] == plan
                and self.seal["rows"] == self.digest("rows")
                and self.seal["zero_core_drift_100pct"] is True,
                "table",
            )
        else:
            self.d = self.get("draw")
            self.train = self.get("training")
            self.audit = self.get("audit")
            require(self.p["at"] < self.d["at"] < self.seal["at"], "chronology")
            require(
                self.d["plan"] == plan
                and self.d["training"] == self.digest("training"),
                "freeze",
            )
            require(
                self.seal["draw"] == self.digest("draw")
                and self.seal["audit"] == self.digest("audit"),
                "score record",
            )
            require(
                self.train["zero_core_drift_100pct"] is True
                and self.audit["zero_core_drift_100pct"] is True,
                "spine flags",
            )
        self.root = {"plan": plan, "sealed": seal, "zero_core_drift_100pct": True}
        if "spec" in self.p:
            self.file("plan.md", self.p["spec"])

    def path(self, tail):
        return self.dir / (self.name + "-" + tail)

    def file(self, tail, text):
        if self.build:
            self.path(tail).write_bytes(text.encode())
        else:
            require(self.path(tail).read_bytes() == text.encode(), tail)

    def digest(self, key):
        return sha(self.raw[key + ".json"])

    def get(self, key):
        return json.loads(self.raw[key + ".json"])

    def save(self, result, table=None):
        result = {**self.root, **result}
        if table:
            f = io.StringIO()
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
            self.file("curves.csv", f.getvalue())
        text = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
        self.file("results.json", text)
        print("Verified", self.name, len(table or []), "rows", sha(text.encode())[:16])
