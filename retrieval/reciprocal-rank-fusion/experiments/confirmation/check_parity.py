"""Check confirmation fitting on development support only, one draw for each of 45 pairs."""
import csv
import numpy as np
from .lock import DEV, ROOT, read, digest, require, frozen
from .fit import Case, fit


def check():
    models = frozen()
    for name in ("scifact","nfcorpus","arguana"):
        info = read(DEV/(name+".json"))
        cache, expected = info["cache"]
        path = ROOT/"data/v6-cache"/cache
        require(digest(path) == expected, "wrong development retrieval cache")
        labels = {q:{} for q in info["draws"][0]}
        part = {"scifact":"train","nfcorpus":"dev","arguana":"test"}[name]
        with (ROOT/"data"/name/"qrels"/(part+".tsv")).open() as f:
            for q,d,g in list(csv.reader(f, delimiter="\t"))[1:]:
                if q in labels and d != q:
                    labels[q][d] = int(g)
        with (ROOT/"data"/name/"corpus.jsonl").open() as f:
            import json
            ids = [doc["_id"] for doc in map(json.loads,f)]
        with (DEV/(name+".csv")).open() as f, np.load(path) as data:
            rows = [r for r in csv.DictReader(f) if r["draw"] == "0"]
            require(len(rows)==15, "missing first draw")
            for row in rows:
                cases = []
                for q, rel in labels.items():
                    j = info["support"].index(q)
                    cases.append(Case(*[[(ids[i],float(s)) for i,s in
                       zip(data[m][j],data[m+"_scores"][j])] for m in row["pair"].split("+")],rel))
                result = fit(cases,models,False)
                e,r = [result["choices"][m] for m in ("E","R")]
                require(tuple(map(int,(row["k1"],row["k2"],row["p_index"]))) == r["config"][1:4]
                        and e["ties"]==int(row["offset_ties"]) and r["ties"]==int(row["weight_ties"]),
                        (name,row["pair"],"action mismatch"))
                for k,v in result["features"].items():
                    require(abs(v-float(row[k]))<1e-12, (name,row["pair"],k))
        print(name,"15 support fits verified",flush=True)


if __name__ == "__main__":
    check()
