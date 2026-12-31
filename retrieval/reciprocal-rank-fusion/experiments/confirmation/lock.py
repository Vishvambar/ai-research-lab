"""Immutable upstream inputs and shared integrity helpers."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEV = ROOT / "results/v6-development"
PROTOCOL = "8d6ea957cc8561d75c37d0ffdce4269f4db31bf95c35b015e5d31f6926aedf3f"
SELECTORS = "27a1af1ff81d3b75a1afcc922f99a130445fe673605356c9791c9e722b5ba111"
PANEL = {
    "fiqa": "17918ed23cd04fb15047f73e6c3bd9d9",
    "scidocs": "38121350fc3a4d2f48850f6aff52e4a9",
    "quora": "18fb154900ba42a600f84b839c173167",
    "cqadupstack/android": "4e41456d7df8ee7760a7f866133bda78",
    "trec-covid": "ce62140cb23feb9becf6270d0d1fe6d1",
    "webis-touche2020": "46f650ba5a527fc69e0a6521c5a23563",
}
PAIRS = ("AB", "AC", "BC")
MODELS = {
    "B": ("sentence-transformers/msmarco-MiniLM-L6-cos-v5",
          "14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3", "model.safetensors",
          "e7a1183a824b1550ff3d650aa6661f45af5d8ce3056bc1b379d22ca4026b73e1"),
    "C": ("naver/splade-cocondenser-ensembledistil",
          "49cf4c7b0db5b870a401ddf5e2669993ef3699c7", "pytorch_model.bin",
          "c16fced81589f81555499208ff7626ee28870c6dc7d4d053c552ff20f3363b0c"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)
    with path.open("x", encoding="utf8") as f:
        f.write(payload + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def allocation(name, ids, draw=0):
    def key(q):
        return hashlib.sha256(f"v6.1|{name}|{draw}|{q}".encode()).digest(), q
    ordered = sorted(ids, key=key)
    require(len(ordered) >= 35 and len(set(ids)) == len(ordered), "invalid query pool")
    return ordered[:10]


def frozen():
    require(digest(ROOT.parent/"V6_PROTOCOL.md") == PROTOCOL, "changed protocol")
    require(digest(DEV/"selectors.json") == SELECTORS, "changed selectors")
    return read(DEV/"selectors.json")
