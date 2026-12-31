"""Seal the full panel before allowing the custodian to open any evaluation grades."""
import json
import math
from pathlib import Path
import subprocess
import sys

from .lock import (PANEL, HERE, MODELS, PROTOCOL, SELECTORS, digest, dump, read,
                   allocation, frozen, require)


def isolated(payload):
    # Only a read-only interpreter, stdlib, minimal devices and the pure worker.
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
               "--clearenv", "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
               "--ro-bind-try", "/lib64", "/lib64", "--dev", "/dev", "--chdir", "/",
               "--ro-bind", str(HERE/"fit.py"), "/fit.py", "/usr/bin/python3", "-IS", "/fit.py"]
    data = json.dumps(payload, sort_keys=True, allow_nan=False)
    return json.loads(subprocess.check_output(command, text=True, input=data))


def validate(rows, ids, documents):
    require(rows.keys() == ids, "retrieval coverage")
    for q, row in rows.items():
        require(len(row) == len({d for d, _ in row}) == 100, "duplicate or missing hit")
        require(all(d != q and d in documents and math.isfinite(s) for d, s in row),
                "invalid hit or self-match")
        require(row == sorted(row, key=lambda x: (-x[1], x[0])), "retrieval order")


def hardware_check(runs):
    hardware = read(runs/"hardware.json")
    passed = read(runs/"passed.json")
    require(passed["hardware"] == digest(runs/"hardware.json") and
            set(passed["smoke"]) == set("BC"), "missing successful preflight")
    gpu = hardware["gpu"]
    require(gpu["deterministic"] and not gpu["tf32"] and not gpu["benchmark"]
            and gpu["dtype"] == "float32" and gpu["workspace"] == ":4096:8"
            and all(gpu[k] for k in ("device","driver","cuda","cudnn","torch","transformers")),
            "invalid GPU record")
    require(all(hardware["runtime"][k] == digest(HERE/(module+".py"))
                for k,module in (("source","retrieve"),("lock","lock"),("pins","pins"))),
            "preflight source mismatch")
    for letter, (repo, rev, weight, sha) in MODELS.items():
        m = hardware["models"][letter]
        require(m["model_revision"] == m["tokenizer_revision"] == rev and m["repo"] == repo
                and m["files"][weight] == sha and "tokenizer.json" in m["files"], "model drift")
    return hardware, passed


def snapshot(base):
    # This coordinator never opens a raw archive or any evaluation judgments.
    models = frozen()
    runs = base/"runs"
    hardware, passed = hardware_check(runs)
    parts = read(base/"partitions.json")
    require(set(parts) == set(PANEL), "incomplete partitions")
    inputs, records = {}, {}
    for name in PANEL:
        public = base/"public"/name
        part = parts[name]
        labels = base/"support"/name/"labels.json"
        require(digest(labels) == part["labels"] and digest(public/"queries.json") == part["queries"]
                and digest(public/"corpus.jsonl") == part["corpus"], "changed inputs")
        queries, support = read(public/"queries.json"), read(labels)
        ids = allocation(name, queries)
        require(ids == part["support"] and set(ids) == set(support), "wrong support allocation")
        inputs[name] = [{"rel": support[q]} for q in ids]
        with (public/"corpus.jsonl").open() as f:
            docs = {obj["_id"] for obj in map(json.loads, f)}
        records[name] = {}
        for letter in "ABC":
            file = runs/name/(letter+".json")
            meta = read(file.with_suffix(".meta.json"))
            require(meta["letter"] == letter and meta["name"] == name and
                    all(meta[k] == part[k] for k in ("queries", "corpus")) and
                    meta["rankings"] == digest(file) and
                    meta["runtime"]["source"] == digest(HERE/"retrieve.py") and
                    meta["runtime"]["lock"] == digest(HERE/"lock.py") and
                    meta["runtime"]["pins"] == digest(HERE/"pins.py"), "run metadata drift")
            if letter != "A":
                require(meta["hardware"] == passed["hardware"], "different GPU preflight")
            rows = read(file)
            validate(rows, queries.keys(), docs)
            for case, q in zip(inputs[name], ids):
                case[letter] = rows[q]
            records[name][letter] = meta
            del rows
        del docs
    decisions = isolated(dict(inputs=inputs, models=models))
    for name in PANEL:
        require(set(decisions[name]) == {"AB","AC","BC"}, "missing pair")
        for d in decisions[name].values():
            require(set(d["choices"]) == {"E","R","best_single","standard","tuned","joint",
                    "full","reliability","score","fixed_E","fixed_R"} and
                    set(d["predictions"]) == set(models), "incomplete decisions")
    return dict(protocol=PROTOCOL, selectors=SELECTORS, models=models, hardware=hardware,
                passed=passed, partitions=parts, records=records, decisions=decisions,
                source={p.name: digest(p) for p in HERE.glob("*.py")},
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                                 text=True).strip(), python=sys.version)


def seal(base):
    record = snapshot(base)
    path = base/"decisions.json"
    dump(path, record)
    dump(base/"seal.json", {"decisions": digest(path)})
    print("Archive SHA-256", digest(path))


def gate(base):
    path = base/"decisions.json"
    require(digest(path) == read(base/"seal.json")["decisions"], "decision archive changed")
    record = read(path)
    require(record == snapshot(base), "frozen inputs or decisions changed")
    return record


if __name__ == "__main__":
    seal(Path(sys.argv[1]))
