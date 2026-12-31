"""Custodian stage. No qrels in the retrieval export. No hidden grades in support."""
import csv
import io
import hashlib
import json
import shutil
import unicodedata
import zipfile
from pathlib import Path
import sys
from .lock import PANEL, DEV, ROOT, allocation, digest, dump, frozen, read, require


def canonical(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def archive(base, name):
    path = base/"private"/(name.split("/")[0]+".zip")
    require(digest(path, "md5") == PANEL[name], f"{name} archive mismatch")
    return path


def judgments(z, name):
    with z.open(name+"/qrels/test.tsv") as f:
        rows = csv.reader(io.TextIOWrapper(f, encoding="utf8"), delimiter="\t")
        require(next(rows) == ["query-id", "corpus-id", "score"], "invalid qrels header")
        yield from rows


def development_texts():
    seen = set()
    for name in ("scifact", "nfcorpus", "arguana"):
        info = read(DEV/(name+".json"))
        path = ROOT/"data"/name/"queries.jsonl"
        require(digest(path) == info["inputs"][name+"/queries.jsonl"], "development drift")
        used = set(info["support"]+info["evaluation"])
        with path.open() as f:
            for obj in map(json.loads, f):
                if obj["_id"] in used:
                    seen.add(canonical(obj["text"]))
    return seen


def partition(name, texts, ids, seen):
    kept, dropped = {}, []
    for q in sorted(ids):
        key = canonical(texts[q])
        if key in seen:
            dropped.append(q)
        else:
            kept[q] = texts[q]
            seen.add(key)
    return kept, dropped, allocation(name, kept)


def prepare(base):
    frozen()
    seen = development_texts()
    report = {}
    for name in PANEL:
        path = archive(base, name)
        out = base/"public"/name
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            corpus = out/"corpus.jsonl"
            if not corpus.exists():
                tmp = corpus.with_suffix(".part")
                with z.open(name+"/corpus.jsonl") as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp.replace(corpus)
            with z.open(name+"/corpus.jsonl") as src:
                require(digest(corpus) == hashlib.file_digest(src,"sha256").hexdigest(),
                        "corpus integrity")
            with corpus.open() as f:
                ids = set()
                for obj in map(json.loads, f):
                    d = obj["_id"]
                    require(isinstance(d, str) and d not in ids, "invalid corpus ID")
                    ids.add(d)
            with z.open(name+"/queries.jsonl") as src:
                texts = {r["_id"]: r["text"].strip() for r in map(json.loads, src)}
            pool = {q for q, _, _ in judgments(z, name)}
            kept, dropped, support = partition(name, texts, pool, seen)
            labels = {q: {} for q in support}
            removed = []
            for q, d, value in judgments(z, name):
                if q == d:
                    removed.append(q)
                elif q in labels:
                    labels[q][d] = int(value)
            require(len(ids) >= 101, "insufficient corpus")
            for file, obj in [(out/"queries.json", kept), (base/"support"/name/"labels.json", labels)]:
                if file.exists():
                    require(read(file) == obj, "stale split")
                else:
                    dump(file, obj)
            report[name] = dict(archive=digest(path), corpus=digest(corpus),
                                queries=digest(out/"queries.json"), support=support,
                                labels=digest(base/"support"/name/"labels.json"),
                                excluded=dropped, self_qrels=removed,
                                documents=len(ids), eligible=len(kept))
            print(name, len(ids), len(kept), flush=True)
    dump(base/"partitions.json", report)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
