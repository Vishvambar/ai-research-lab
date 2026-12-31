"""Verify archived development outputs without retrievers or ML dependencies."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "v6-development"


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch: {path}")


def main():
    manifest = json.loads((OUT / "manifest.json").read_text())
    check(ROOT.parent / "V6_PROTOCOL.md", manifest["protocol"])
    check(ROOT.parent / "V6_ADDENDUM.md", manifest["addendum"])
    for base, field in ((ROOT, "source"), (OUT, "outputs")):
        for name, expected in manifest[field].items():
            check(base / name, expected)
    report = json.loads((OUT / "diagnostics.json").read_text())
    for name in ("scifact", "nfcorpus", "arguana"):
        data = json.loads((OUT / (name + ".json")).read_text())
        if set(data["support"]) & set(data["evaluation"]):
            raise ValueError("partition overlap")
        if len(data["draws"]) != 100:
            raise ValueError("draw count")
        for i, draw in enumerate(data["draws"]):
            expected = sorted(data["support"], key=lambda q: hashlib.sha256(
                f"v6.1|{name}|{i}|{q}".encode()).digest())[:10]
            if expected != draw:
                raise ValueError("draw mismatch")
        with (OUT / (name + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        pairs = {row["pair"] for row in rows}
        if len(rows) != 1500 or len(pairs) != 15:
            raise ValueError("row count")
        if {(r["pair"], int(r["draw"])) for r in rows} != {
                (p, i) for p in pairs for i in range(100)}:
            raise ValueError("incomplete pair draws")
        fold = report["folds"][name]
        for key, model in fold["models"].items():
            fit = model["fit"]
            votes = []
            for row in rows:
                pred = fit["raw_intercept"] + math.fsum(
                    float(row[k])*b for k, b in zip(fit["features"], fit["raw_coefficients"]))
                votes.append(float(row["R" if pred > 0 else "E"]))
            if abs(math.fsum(votes)/len(rows) - model["utility"]) > 1e-12:
                raise ValueError(f"decision mismatch: {name} {key}")
        print(name, len(rows), "rows and all three held-out utilities verified")


if __name__ == "__main__":
    main()
