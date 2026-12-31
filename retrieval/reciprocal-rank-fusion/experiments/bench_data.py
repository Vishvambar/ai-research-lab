"""
Two complementary benchmarks for rigorous RRF experimentation:
1. Realistic multi-domain text corpus (N=400 docs, Q=80 queries across 4 query regimes)
   with 5 genuinely diverse text retrievers.
2. Controlled parametric ranking simulator (Plackett-Luce / Gaussian utility) allowing
   exact control over retriever strength, error correlation, count M, top-heaviness,
   and truncation cutoff C.
"""

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# ---------------------------------------------------------------------------
# Benchmark 1: Multi-Domain Text Corpus (400 docs, 80 queries, 4 regimes)
# ---------------------------------------------------------------------------

DOMAINS = {
    "handicrafts": {
        "core": [
            ("wooden toy", ["timber plaything", "carved playset", "kids figurine"]),
            ("cotton saree", ["woven drape", "loom textile", "traditional garment"]),
            ("clay pot", ["earthen vessel", "terracotta jar", "ceramic pitcher"]),
            ("silver jewellery", ["sterling ornament", "metal pendant", "artisan ring"]),
            ("bamboo basket", ["woven hamper", "cane container", "natural bin"]),
        ],
        "attrs": ["handmade", "traditional", "artisan", "eco-friendly", "vintage", "colorful", "rustic", "heritage"],
        "uses": ["children play", "festival wear", "water storage", "home decor", "gift giving", "garden planting", "daily use"],
    },
    "electronics": {
        "core": [
            ("wireless headphones", ["bluetooth headset", "cordless earphones", "audio cans"]),
            ("mechanical keyboard", ["tactile keypad", "gaming board", "switch deck"]),
            ("laptop charger", ["power adapter", "usb brick", "notebook cable"]),
            ("smartwatch tracker", ["fitness band", "wearable monitor", "wrist device"]),
            ("solid state drive", ["flash storage", "nvme disk", "fast memory"]),
        ],
        "attrs": ["compact", "portable", "rechargeable", "durable", "high-speed", "noise-cancelling", "ergonomic", "lightweight"],
        "uses": ["office work", "commuting", "gaming sessions", "video calls", "data backup", "running workouts", "traveling"],
    },
    "cooking": {
        "core": [
            ("cast iron skillet", ["heavy frying pan", "seasoned griddle", "metal cookware"]),
            ("sourdough bread", ["fermented loaf", "crusty bake", "artisan boule"]),
            ("olive oil", ["pressed lipid", "mediterranean dressing", "cooking extract"]),
            ("spice blend", ["seasoning mix", "aromatic masala", "herb rub"]),
            ("chef knife", ["cleaver blade", "kitchen cutter", "steel slicer"]),
        ],
        "attrs": ["fresh", "organic", "roasted", "sharp", "homemade", "smoky", "tangy", "gourmet"],
        "uses": ["evening dinner", "baking dough", "stir frying", "salad tossing", "soup simmering", "grilling meats", "meal prep"],
    },
    "astronomy": {
        "core": [
            ("black hole", ["event horizon", "singular mass", "collapsed star"]),
            ("solar flare", ["coronal burst", "magnetic eruption", "sun plasma"]),
            ("exoplanet transit", ["orbital dimming", "alien world", "distant globe"]),
            ("spiral galaxy", ["rotating nebula", "star disk", "cosmic cluster"]),
            ("radio telescope", ["dish receiver", "signal antenna", "sky array"]),
        ],
        "attrs": ["distant", "massive", "luminous", "ancient", "gravitational", "infrared", "deep-space", "observed"],
        "uses": ["cosmic mapping", "orbit modeling", "spectrum analysis", "redshift measurement", "signal detection", "timekeeping"],
    },
    "medicine": {
        "core": [
            ("blood pressure", ["vascular tension", "arterial reading", "cardiac force"]),
            ("vaccine immunity", ["shot protection", "antibody defense", "dose resistance"]),
            ("migraine headache", ["cranial pain", "throbbing ache", "aura episode"]),
            ("insulin therapy", ["glucose treatment", "hormone injection", "sugar control"]),
            ("physical rehabilitation", ["recovery exercise", "mobility training", "joint therapy"]),
        ],
        "attrs": ["clinical", "chronic", "acute", "preventive", "diagnostic", "prescribed", "gentle", "monitored"],
        "uses": ["patient care", "symptom relief", "hospital triage", "outpatient followup", "daily monitoring", "pain reduction"],
    },
    "finance": {
        "core": [
            ("index fund", ["passive basket", "market tracker", "pooled equity"]),
            ("mortgage loan", ["housing debt", "property credit", "home financing"]),
            ("compound interest", ["snowball yield", "reinvested return", "accrued growth"]),
            ("tax deduction", ["fiscal writeoff", "income exemption", "filing credit"]),
            ("emergency reserve", ["rainy savings", "liquid cushion", "cash buffer"]),
        ],
        "attrs": ["annual", "diversified", "low-fee", "fixed-rate", "liquid", "tax-advantaged", "balanced", "conservative"],
        "uses": ["retirement planning", "wealth building", "debt payoff", "budget control", "risk hedging", "college savings"],
    },
    "gardening": {
        "core": [
            ("compost soil", ["organic mulch", "humus dirt", "decaying loam"]),
            ("tomato seedling", ["young sprout", "nursery vine", "green shoot"]),
            ("drip irrigation", ["trickle watering", "tube hydration", "slow sprinkler"]),
            ("pruning shears", ["branch clippers", "hedge trimmer", "stem scissors"]),
            ("pollinator flower", ["nectar blossom", "bee petal", "meadow bloom"]),
        ],
        "attrs": ["sunny", "shaded", "perennial", "native", "drought-tolerant", "fragrant", "seasonal", "mulched"],
        "uses": ["raised beds", "balcony pots", "backyard lawns", "greenhouse care", "pest prevention", "autumn harvest"],
    },
    "software": {
        "core": [
            ("database index", ["lookup table", "btree pointer", "query accelerator"]),
            ("memory leak", ["unfreed buffer", "heap bloat", "retention bug"]),
            ("unit testing", ["automated check", "module assertion", "spec suite"]),
            ("load balancer", ["traffic router", "request distributor", "proxy gateway"]),
            ("encryption key", ["cipher secret", "crypto token", "security pass"]),
        ],
        "attrs": ["distributed", "concurrent", "idempotent", "stateless", "latency-sensitive", "fault-tolerant", "scalable", "modular"],
        "uses": ["cloud deployment", "api serving", "batch processing", "ci pipelines", "access control", "error recovery"],
    },
}


def _plural_or_morph(phrase: str, rng: np.random.Generator) -> str:
    words = phrase.split()
    out = []
    for w in words:
        if len(w) > 4 and rng.random() < 0.7:
            if w.endswith("e"):
                out.append(w + "s")
            elif w.endswith("y"):
                out.append(w[:-1] + "ies")
            elif w.endswith(("s", "x", "ch", "sh")):
                out.append(w + "es")
            else:
                out.append(w + "s")
        else:
            out.append(w)
    return " ".join(out)


def build_text_benchmark(seed: int = 42):
    rng = np.random.default_rng(seed)
    documents = {}
    doc_meta = {}
    doc_idx = 1

    # 8 domains * 5 concepts * 10 docs = 400 docs
    for domain, spec in DOMAINS.items():
        for concept_idx, (canon, syns) in enumerate(spec["core"]):
            for variant in range(10):
                attr = spec["attrs"][(concept_idx + variant) % len(spec["attrs"])]
                attr2 = spec["attrs"][int(rng.integers(0, len(spec["attrs"])))]
                use = spec["uses"][(concept_idx * 2 + variant) % len(spec["uses"])]
                # Half use canonical phrase, half use synonym / paraphrase
                if variant < 5:
                    label = canon
                    extra_syn = syns[variant % len(syns)] if variant >= 2 else ""
                else:
                    label = syns[variant % len(syns)]
                    extra_syn = ""
                # Add mild cross-domain filler word to create realistic hard negatives
                other_domain = list(DOMAINS.keys())[(list(DOMAINS.keys()).index(domain) + 1 + (variant % 3)) % len(DOMAINS)]
                shared_word = DOMAINS[other_domain]["attrs"][variant % len(DOMAINS[other_domain]["attrs"])]

                parts = [attr, label, "designed for", use]
                if extra_syn:
                    parts.extend(["also known as", extra_syn])
                if variant % 3 == 0:
                    parts.extend(["with", attr2, "and", shared_word, "style"])
                # Slight domain-context token so SVD/LSA can learn co-occurrence
                if variant % 2 == 0:
                    parts.append(domain)
                else:
                    peer_canon, peer_syns = spec["core"][(concept_idx + 1) % len(spec["core"])]
                    parts.append(peer_syns[0])

                doc_id = f"D{doc_idx:03d}"
                documents[doc_id] = " ".join(parts)
                doc_meta[doc_id] = {
                    "domain": domain,
                    "concept": canon,
                    "is_synonym_only": variant >= 5,
                    "variant": variant,
                }
                doc_idx += 1

    # 80 queries: 2 per domain-regime (actually 10 queries per domain = 80)
    # 4 regimes: exact, morph, synonym, hard_neg (20 each)
    queries = {}
    ground_truth = {}
    query_regime = {}
    q_idx = 1

    for domain, spec in DOMAINS.items():
        all_concepts = spec["core"]
        for i in range(5):
            canon, syns = all_concepts[i]
            rel_all = {
                did for did, m in doc_meta.items()
                if m["domain"] == domain and m["concept"] == canon
            }
            use = spec["uses"][i % len(spec["uses"])]

            # 1) exact (first 2 or 3 concepts)
            if i < 3:
                qid = f"Q{q_idx:03d}"
                queries[qid] = f"{canon} {use}"
                ground_truth[qid] = rel_all
                query_regime[qid] = "exact"
                q_idx += 1

            # 2) morph
            if i in (0, 2, 4):
                qid = f"Q{q_idx:03d}"
                queries[qid] = f"{_plural_or_morph(canon, rng)} for {_plural_or_morph(use, rng)}"
                ground_truth[qid] = rel_all
                query_regime[qid] = "morph"
                q_idx += 1

            # 3) synonym (zero exact overlap with canonical phrase)
            if i in (1, 3):
                qid = f"Q{q_idx:03d}"
                syn_pick = syns[i % len(syns)]
                queries[qid] = f"{syn_pick} {domain}"
                ground_truth[qid] = rel_all
                query_regime[qid] = "synonym"
                q_idx += 1

            # 4) hard_neg (includes overlapping attr from neighboring domain)
            if i in (1, 4):
                qid = f"Q{q_idx:03d}"
                attr = spec["attrs"][i % len(spec["attrs"])]
                other_domain = list(DOMAINS.keys())[(list(DOMAINS.keys()).index(domain) + 1) % len(DOMAINS)]
                distractor = DOMAINS[other_domain]["attrs"][0]
                queries[qid] = f"{attr} {distractor} {syns[0]}"
                ground_truth[qid] = rel_all
                query_regime[qid] = "hard_neg"
                q_idx += 1

    return documents, queries, ground_truth, query_regime, doc_meta


def compute_text_retriever_outputs(documents, queries):
    """
    Returns dict[retriever_name] -> dict[qid] -> list[(doc_id, score)] sorted desc.
    Retrievers:
      - tfidf_word:   standard word TF-IDF (lexical)
      - bm25:         BM25Okapi k1=1.5, b=0.75 (lexical, correlated with tfidf_word)
      - tfidf_bigram: sublinear word (1,2)-gram TF-IDF (lexical, correlated with tfidf_word)
      - tfidf_char:   char_wb (3,5)-gram TF-IDF (morphological)
      - lsa_semantic: TruncatedSVD(n_components=48) over word TF-IDF (latent semantic)
    """
    doc_ids = list(documents.keys())
    doc_texts = list(documents.values())
    q_ids = list(queries.keys())
    q_texts = [queries[q] for q in q_ids]

    outputs = {}

    # 1. Word TF-IDF
    vec_w = TfidfVectorizer(sublinear_tf=False)
    X_w = vec_w.fit_transform(doc_texts)
    Q_w = vec_w.transform(q_texts)
    S_w = (Q_w @ X_w.T).toarray()
    outputs["tfidf_word"] = _scores_to_rankings(q_ids, doc_ids, S_w)

    # 2. BM25
    tok_docs = [t.lower().split() for t in doc_texts]
    bm25 = BM25Okapi(tok_docs, k1=1.5, b=0.75)
    S_bm25 = np.vstack([bm25.get_scores(q.lower().split()) for q in q_texts])
    outputs["bm25"] = _scores_to_rankings(q_ids, doc_ids, S_bm25)

    # 3. Sublinear Bigram TF-IDF (lexical family member)
    vec_bg = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_bg = vec_bg.fit_transform(doc_texts)
    Q_bg = vec_bg.transform(q_texts)
    S_bg = (Q_bg @ X_bg.T).toarray()
    outputs["tfidf_bigram"] = _scores_to_rankings(q_ids, doc_ids, S_bg)

    # 4. Char n-gram TF-IDF (morphological)
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X_c = vec_c.fit_transform(doc_texts)
    Q_c = vec_c.transform(q_texts)
    S_c = (Q_c @ X_c.T).toarray()
    outputs["tfidf_char"] = _scores_to_rankings(q_ids, doc_ids, S_c)

    # 5. LSA / SVD Semantic
    svd = TruncatedSVD(n_components=48, random_state=42)
    X_lsa = normalize(svd.fit_transform(X_w))
    Q_lsa = normalize(svd.transform(Q_w))
    S_lsa = Q_lsa @ X_lsa.T
    outputs["lsa_semantic"] = _scores_to_rankings(q_ids, doc_ids, S_lsa)

    return outputs


def _scores_to_rankings(q_ids, doc_ids, score_matrix):
    res = {}
    for i, qid in enumerate(q_ids):
        scores = score_matrix[i]
        idx = np.argsort(-scores, kind="stable")
        res[qid] = [(doc_ids[j], float(scores[j])) for j in idx]
    return res


# ---------------------------------------------------------------------------
# Benchmark 2: Controlled Parametric Ranking Simulator
# ---------------------------------------------------------------------------

def simulate_rankings(
    n_queries: int = 500,
    n_docs: int = 100,
    n_rel: int = 5,
    signal_strengths=(1.5, 1.5),
    noise_corr: float = 0.0,
    corr_matrix=None,
    top_heavy_boost=None,
    seed: int = 0,
):
    """
    Generates latent relevance scores y ~ N(0, 1) + signal for the first n_rel docs.
    Each retriever r observes:
        s_r = signal_strengths[r] * I(rel) + eps_r
    where eps ~ MVN(0, Sigma) with Sigma determined by noise_corr or corr_matrix.

    Optional `top_heavy_boost`: array of length M. If > 0, retriever r gets an extra
    spike on a random subset of relevant docs (mimicking a high-precision specialist
    that nails #1-#2 when it hits, but misses other relevant docs).
    """
    rng = np.random.default_rng(seed)
    M = len(signal_strengths)
    signal_strengths = np.asarray(signal_strengths, dtype=float)

    if corr_matrix is None:
        Sigma = np.full((M, M), noise_corr, dtype=float)
        np.fill_diagonal(Sigma, 1.0)
    else:
        Sigma = np.asarray(corr_matrix, dtype=float)

    # Ensure PSD for Cholesky
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.maximum(eigvals, 1e-8)
    Sigma = (eigvecs * eigvals) @ eigvecs.T
    L = np.linalg.cholesky(Sigma)

    doc_ids = [f"D{j:03d}" for j in range(n_docs)]

    retrievers = {f"R{r}": {} for r in range(M)}
    ground_truth = {}

    for q in range(n_queries):
        qid = f"Q{q:04d}"
        # Randomize relevant document IDs per query to eliminate lexicographic tie bias
        rel_idx = rng.choice(n_docs, size=n_rel, replace=False)
        ground_truth[qid] = {doc_ids[j] for j in rel_idx}

        z = rng.standard_normal((n_docs, M))
        eps = z @ L.T  # shape (n_docs, M)

        for r in range(M):
            scores = eps[:, r].copy()
            scores[rel_idx] += signal_strengths[r]
            if top_heavy_boost is not None and top_heavy_boost[r] > 0:
                # Specialist: huge boost on 1 relevant doc, weaker on others
                hit = rel_idx[int(rng.integers(0, n_rel))]
                scores[hit] += top_heavy_boost[r]
            idx = np.argsort(-scores, kind="stable")
            retrievers[f"R{r}"][qid] = [(doc_ids[j], float(scores[j])) for j in idx]

    return retrievers, ground_truth

