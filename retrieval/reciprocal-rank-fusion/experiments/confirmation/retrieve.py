"""Run on the text-only export. No support or private directory needed."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
from collections import Counter
from itertools import islice
import json
import math
from pathlib import Path
import platform
import random
import re
import subprocess
import sys

import numpy as np
import scipy
from scipy.sparse import csr_matrix, vstack
from threadpoolctl import threadpool_info, threadpool_limits
from .lock import PANEL, HERE, digest, read, dump, require
from .pins import provision


def gpu():
    import torch
    require(torch.cuda.is_available(), "CUDA GPU unavailable; neural retrieval disabled")
    import transformers
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(torch.are_deterministic_algorithms_enabled() and
            not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
            and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark,
            "determinism unavailable")
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    require(driver and torch.version.cuda and torch.backends.cudnn.version(), "GPU metadata missing")
    return dict(device=torch.cuda.get_device_name(0), driver=driver, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), torch=torch.__version__,
                transformers=transformers.__version__, deterministic=True, tf32=False,
                benchmark=False, seed=42, dtype="float32", workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"])


def encoder(folder, letter):
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    tok.truncation_side = "right"
    cls = AutoModel if letter == "B" else AutoModelForMaskedLM
    model, details = cls.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                        weights_only=True, attn_implementation="eager",
                                        output_loading_info=True)
    require(not details["missing_keys"] and not details["mismatched_keys"], "incomplete weights")
    model.float().eval().cuda()

    @torch.inference_mode()
    def encode(texts):
        inputs = tok(texts, padding=True, truncation=True, max_length=256,
                     return_tensors="pt").to("cuda")
        mask = inputs["attention_mask"].unsqueeze(-1)
        output = model(**inputs)
        if letter == "B":
            vectors = (output.last_hidden_state*mask).sum(1)/mask.sum(1)
            vectors = torch.nn.functional.normalize(vectors, dim=1)
        else:
            vectors = (torch.log1p(torch.relu(output.logits))*mask).amax(1)
        require(vectors.dtype == torch.float32 and torch.isfinite(vectors).all(), "invalid embedding")
        return vectors.cpu().numpy()
    return encode


def preflight(models, output):
    try:
        settings = gpu()
    except Exception as exc:
        dump(output/"blocked.json", dict(reason=str(exc), runtime=runtime()))
        raise
    records = provision(models)
    # Both immutable revisions and file hashes are persisted before the first forward pass.
    dump(output/"hardware.json", dict(gpu=settings, models=records, runtime=runtime()))
    smoke = {}
    for letter in "BC":
        fn = encoder(models/letter, letter)
        sample = ["rank fusion", "complementary retrieval evidence", "token " * 300]
        a, b = fn(sample), fn(sample)
        require(np.array_equal(a, b) and (a != 0).any(axis=1).all(), "GPU repeat failed")
        smoke[letter] = list(a.shape)
        del fn
    dump(output/"passed.json", dict(smoke=smoke, hardware=digest(output/"hardware.json")))


def runtime():
    return dict(python=sys.version, system=platform.platform(), numpy=np.__version__,
                scipy=scipy.__version__, libraries=threadpool_info(), source=digest(Path(__file__)),
                lock=digest(HERE/"lock.py"), pins=digest(HERE/"pins.py"))


def documents(path):
    with path.open() as f:
        for obj in map(json.loads, f):
            yield obj["_id"], " ".join((obj.get(k) or "").strip() for k in ("title", "text")).strip()


def tokens(text):
    return re.findall("[a-z0-9]+", text.lower())


def lexical(path, queries):
    # Two passes avoid retaining tokenized documents. V5 Okapi including negative-IDF floor.
    freq, total, count = Counter(), 0, 0
    for _, text in documents(path):
        words = tokens(text)
        total += len(words)
        count += 1
        freq.update(dict.fromkeys(words, 1))
    idf = {t: math.log(count-n+.5)-math.log(n+.5) for t, n in freq.items()}
    floor = .25*sum(idf.values())/len(idf)
    vocab = {t: i for i, t in enumerate(sorted(set(tokens(" ".join(queries))) & freq.keys()))}
    def matrix(texts, query=False):
        rows, cols, values = [], [], []
        for i, text in enumerate(texts):
            terms = tokens(text)
            norm = 1.5*(.25+.75*len(terms)/(total/count))
            for t, tf in Counter(terms).items():
                if t in vocab:
                    rows.append(i)
                    cols.append(vocab[t])
                    values.append(tf if query else (floor if idf[t]<0 else idf[t])*(tf*2.5/(tf+norm)))
        return csr_matrix((values, (rows, cols)), shape=(len(texts), len(vocab)), dtype=np.float64)
    return matrix(queries, True), matrix


def neural(fn, letter, texts):
    blocks = (fn(texts[i:i+8]) for i in range(0, len(texts), 8))
    if letter == "C":
        return vstack([csr_matrix(b) for b in blocks], format="csr")
    return np.concatenate(list(blocks))


def search(path, queries, qvec, embed):
    # Blockwise exact search. Keep all scores tied at the boundary until ID sorting.
    top = {q: [] for q in queries}
    source = documents(path)
    while block := list(islice(source, 4096)):
        ids, texts = zip(*block)
        vectors = embed(list(texts))
        for start in range(0, len(queries), 256):
            scores = qvec[start:start+256] @ vectors.T
            if not isinstance(scores, np.ndarray):
                scores = scores.toarray()
            require(np.isfinite(scores).all(), "nonfinite retrieval score")
            for q, row in zip(queries[start:start+256], scores):
                k = min(len(row), 101)
                cutoff = np.partition(row, -k)[-k]
                idx = np.flatnonzero(row >= cutoff)
                candidates = [(ids[j], float(row[j])) for j in idx if ids[j] != q]
                top[q] = sorted(top[q]+candidates, key=lambda x: (-x[1], x[0]))[:100]
    return top


def retrieve(public, output, name, letter, models):
    folder = public/name
    path = folder/"corpus.jsonl"
    queries = read(folder/"queries.json")
    meta = dict(runtime=runtime(), corpus=digest(path), queries=digest(folder/"queries.json"),
                name=name, letter=letter)
    texts = list(queries.values())
    if letter == "A":
        qvec, embed = lexical(path, texts)
    else:
        passed = read(output/"passed.json")
        hardware = read(output/"hardware.json")
        require(passed["hardware"] == digest(output/"hardware.json") and
                set(passed["smoke"]) == set("BC") and hardware["gpu"] == gpu() and
                hardware["models"] == provision(models) and
                all(hardware["runtime"][k] == meta["runtime"][k] for k in ("source","pins","lock","numpy","scipy","python")), "GPU preflight drift")
        meta["hardware"] = passed["hardware"]
        fn = encoder(models/letter, letter)
        def embed(batch):
            return neural(fn, letter, batch)
        parts = [embed(texts[i:i+256]) for i in range(0, len(texts), 256)]
        qvec = vstack(parts, format="csr") if letter == "C" else np.concatenate(parts)
    target = output/name/(letter+".json")
    dump(target, search(path, list(queries), qvec, embed))
    dump(target.with_suffix(".meta.json"), dict(meta, rankings=digest(target)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "A", "B", "C"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--collection", choices=PANEL)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "preflight":
            preflight(args.models, args.output)
        else:
            require(args.collection and args.public, "missing retrieval inputs")
            retrieve(args.public, args.output, args.collection, args.stage, args.models)
