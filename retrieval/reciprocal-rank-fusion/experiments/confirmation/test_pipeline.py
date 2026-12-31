"""Artificial fixture only. Never opens target archives or uses a GPU."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import json
import numpy as np
from rank_bm25 import BM25Okapi

from .archive import gate, seal, validate, isolated
from .evaluate import primary, sensitivity
from .fit import Case, fit
from .lock import HERE, PANEL, PAIRS, allocation, digest, dump, frozen, read
from .prepare import partition
from .retrieve import lexical, tokens, search, preflight


def row(i):
    return [[str((j+i)%120), float(100-j)] for j in range(100)]


class Pipeline(unittest.TestCase):
    def test_partition(self):
        texts = {str(i): str(i) for i in range(40)}
        texts.update({"X":" Ａ ", "Y":"a"})
        kept, dropped, support = partition("fiqa", texts, texts.keys(), {"0"})
        self.assertEqual(dropped, ["0", "Y"])
        self.assertEqual(support, allocation("fiqa", kept))
        self.assertEqual(len(set(support)), 10)
        with self.assertRaises(ValueError):
            allocation("fiqa", list(texts)[:34])

    def test_bm25(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"corpus"
            texts = ["x common", "z common a", "a a", "a"]*30
            path.write_text("".join(json.dumps(dict(_id=str(i),text=t))+"\n" for i,t in enumerate(texts)))
            qs = ["a a x", "z", "absent"]
            q, embed = lexical(path, qs)
            ref = BM25Okapi([tokens(t) for t in texts])
            np.testing.assert_allclose((q@embed(texts).T).toarray(),
                                       [ref.get_scores(tokens(t)) for t in qs], atol=1e-13)
            results = search(path, ["0","1","2"], q, embed)
            validate(results, {"0","1","2"}, set(map(str,range(120))))
            self.assertEqual([d for d,_ in results["2"]], sorted(set(map(str,range(120)))-{"2"})[:100])

    def test_ties_endpoints_and_frozen_models(self):
        c = Case(row(0), row(17), {})
        result = fit([c]*10, frozen())
        self.assertEqual(result["choices"]["E"]["ties"], 25)
        self.assertEqual(result["choices"]["R"]["config"], ("peak",1,1,5,10))
        self.assertEqual(result["choices"]["full"]["grid"], 275)
        for mode in ("raw","score","peak"):
            for i in (0,10):
                self.assertEqual(c.rank((mode,1,60,i,10)), c.lists[int(i==0)][:10])
        for k in (1,5,10,20,60):
            self.assertEqual(c.rank(("peak",k,k,5,10)), c.rank(("raw",k,k,5,10)))

    def test_no_gpu_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch("confirmation.retrieve.gpu", side_effect=ValueError("no CUDA")), \
                 patch("confirmation.retrieve.encoder") as model:
                with self.assertRaises(ValueError):
                    preflight(out, out)
                model.assert_not_called()
                self.assertFalse((out/"passed.json").exists())
                self.assertTrue((out/"blocked.json").exists())

    def test_support_only_under_grade_permutation(self):
        # Mutate the hidden judgments on disk between two isolated fits.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"private.json"
            cases = [dict(A=row(0), B=row(3), C=row(9), rel={str(j):1}) for j in range(10)]
            payload = dict(inputs={"fixture":cases}, models=frozen())
            path.write_text('[0,2,1]')
            before = isolated(payload)
            path.write_text('[2,1,0]')
            self.assertEqual(before, isolated(payload))

    def test_incomplete_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                gate(Path(tmp))
        with self.assertRaises(ValueError):
            validate({"0":row(0)}, {"0"}, set(map(str,range(120))))

    def test_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parts = {}
            ids = ["q"+str(i) for i in range(35)]
            for name in PANEL:
                public = base/"public"/name
                public.mkdir(parents=True)
                corpus = public/"corpus.jsonl"
                corpus.write_text("".join(json.dumps({"_id":str(i)})+"\n" for i in range(120)))
                dump(public/"queries.json", dict.fromkeys(ids, "fixture"))
                support = allocation(name,ids)
                labels = base/"support"/name/"labels.json"
                dump(labels,{q:{str(ids.index(q)):1} for q in support})
                zpath = base/(name.split("/")[0]+".zip")
                with zipfile.ZipFile(zpath,"w") as z:
                    z.writestr(name+"/qrels/test.tsv", "query-id\tcorpus-id\tscore\n"+
                               "".join(f"{q}\t{i}\t1\n" for i,q in enumerate(ids)))
                parts[name] = dict(corpus=digest(corpus),queries=digest(public/"queries.json"),
                                   labels=digest(labels),support=support,archive=digest(zpath))
                for i,m in enumerate("ABC"):
                    file = base/"runs"/name/(m+".json")
                    dump(file, {q:row(i*7) for q in ids})
                    dump(file.with_suffix(".meta.json"),dict(letter=m,name=name,hardware="fixture",
                         runtime={k:digest(HERE/(k+".py")) for k in ("lock","pins")} |
                                 {"source":digest(HERE/"retrieve.py")},
                         corpus=digest(corpus),queries=digest(public/"queries.json"),rankings=digest(file)))
            dump(base/"partitions.json",parts)
            with patch("confirmation.archive.hardware_check",return_value=({},{"hardware":"fixture"})), \
                 patch("confirmation.evaluate.archive",side_effect=lambda b,n:b/(n.split("/")[0]+".zip")):
                seal(base)
                record = gate(base)
                self.assertEqual(sum(len(v) for v in record["decisions"].values()),18)
                with self.assertRaises(FileNotFoundError):
                    sensitivity(base,record)
                primary(base,record)
                self.assertEqual(set(read(base/"primary/report.json")["family_delta"]),set(PAIRS))
                with patch("confirmation.evaluate.range", lambda n: range(min(n,3)), create=True):
                    sensitivity(base,record)
                self.assertEqual(len(read(base/"sensitivity.json")["D"]),3)
                (base/"decisions.json").write_text("{}")
                with self.assertRaises(ValueError):
                    gate(base)
