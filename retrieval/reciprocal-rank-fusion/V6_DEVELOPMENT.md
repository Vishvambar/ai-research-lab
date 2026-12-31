# V6 development run

This phase covers [protocol sections 2–4](V6_PROTOCOL.md) and the [development addendum](V6_ADDENDUM.md). It uses six V5 retrievers on three previously explored collections. No confirmation outcomes, neural retrieval or H1 decision enter this phase.

## Development results

**The maximum gain over QO was 0.001222 nDCG@10 averaged across held-out collections.** Even an oracle choosing E or R after seeing evaluation scores could not reach the protocol’s 0.002 threshold in any development fold. The oracle makes one choice per collection, retriever pair and support draw between E and R with offsets and weights already fitted on ten support queries. That choice applies to every evaluation query in the draw. The bound does not extend to per-query decisions, a larger fusion family or the unseen neural panel.

Always choosing R captured **87.62%** of the available improvement over E, computed as (R − E) / (Oracle − E) from unrounded macro means. This policy requires no selector training. It still uses ten labeled queries to tune offsets and peak weights.

| Held out | E | R | Q | QO | QO+ | Oracle | Oracle − QO | QO+ − QO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SciFact | .615585 | .621686 | .621693 | .621692 | .621614 | .623079 | .001387 | −.000078 |
| NFCorpus | .292178 | .294149 | .294153 | .294149 | .294150 | .295711 | .001562 | +.000001 |
| ArguAna | .480380 | .497435 | .497315 | .497314 | .497376 | .498031 | .000718 | +.000062 |
| **Equal-weight mean** | **.462715** | **.471090** | **.471054** | **.471052** | **.471047** | **.472274** | **.001222** | **−.000005** |

Differences use unrounded values. R exceeded E in each collection mean. Always choosing R had a small mean advantage over all three selectors. QO+ reduced mean absolute prediction error relative to QO in every fold, yet those improvements barely affected the utility of decisions at the zero threshold. There is no development evidence here for deploying QO+ over always relaxing the peaks. Stronger external baselines and H1 remain unevaluated.

| Held out | Support pool / evaluation queries | QO chooses R | QO+ chooses R | QO+ rows outside training range | QO / QO+ mean absolute error |
|---|---:|---:|---:|---:|---:|
| SciFact | 805 / 300 | 77.53% | 73.80% | 227 / 1,500 | .012613 / .011822 |
| NFCorpus | 322 / 323 | 100% | 96.47% | 163 / 1,500 | .010693 / .007878 |
| ArguAna | 614 / 680 | 90.73% | 93.27% | 0 / 1,500 | .015463 / .015307 |

Ten queries are sampled from each support pool per draw. Pool sizes reflect the frozen splits and text grouping, including five missing ArguAna documents documented in the addendum. The outside-range counts use at least one feature beyond its training minimum or maximum. No values were clipped.

**Coefficient stability.** All three QO+ fits had full rank including the intercept. The raw P@3 gap coefficient ranged from −0.02112 to +0.00812 and crossover from −0.01804 to +0.00227. Both changed sign when SciFact was held out relative to the other folds. Exclusive coverage stayed positive (+0.00879 to +0.03071), as did quality gap and Jaccard overlap. Mean quality stayed negative. These are conditional associations from only three related folds. The diagnostics did not change the final features, scaling rule or decision threshold.

## How to reproduce

From the project directory containing this document, use Python 3.14 with the extracted V5 BEIR archives in `experiments/data/{scifact,nfcorpus,arguana}`. The run used CPython 3.14.10 on an Intel Core i5-4300M CPU with one numerical worker per process. No GPU or remote account is required. The run writes new development results over the local copies in `experiments/results/v6-development`. Copy those files first to retain a separate historical run.

```bash
sha256sum -c V6_PROTOCOL.sha256
cd experiments
python verify_v6.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-v6.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_v6_development
python v6_development.py
python verify_v6.py
```

The first verification uses only the standard library. It checks recorded file hashes, reconstructs support draws and replays fold decisions from raw coefficients. It does not retrain models. The second verification checks the regenerated run. The input and cache hashes are recorded for provenance. Local archives and retrieval arrays are excluded from Git.

## Audit trail

- [Retrieval](experiments/v6_retrieval.py) streams scores in bounded batches and stores top-100 indices and scores under `experiments/data/v6-cache`. Indices refer to the original corpus order. Support rows precede evaluation rows in the order recorded in each collection JSON. A cache miss rebuilds retrieval. A change to fusion or selectors alone reuses it.
- [Actions](experiments/v6_actions.py) evaluate the 25 ordered offset pairs and the nine interior weight indices. The optimization keeps every shared document. An unshared hit below tenth place has at least ten strictly higher votes from its own retriever at all allowed weights, so it cannot enter the top ten. Tests check the reduced scores against exhaustive fusion. The run checks pytrec_eval on every individual list and on a full-union reconstruction for the first evaluation query at each selected configuration per pair.
- [Development](experiments/v6_development.py) fits standardization and regression inside each fold. Each holdout comprises all 1,500 rows of one collection. Each fitted fold sees 3,000 rows from the other two collections. The three final selectors use all 4,500 rows. Shared support queries, lists and evaluation labels make the rows dependent.
- [Diagnostics](experiments/results/v6-development/diagnostics.json) contain fold fits, out-of-range counts, predictions summarized by mean, mean absolute error, R selection rate, regret and coefficient ranges. [Final selectors](experiments/results/v6-development/selectors.json) include feature order, scales and ranges. [Manifest](experiments/results/v6-development/manifest.json) records library details and hashes.
- Each [output directory](experiments/results/v6-development) collection CSV records actions, tuning ties, features and evaluation responses. Matching JSON files record IDs, exclusions, query-level judgment counts, all draws and data hashes. The E and R values are evaluation means for a single pair and support draw. The oracle takes their maximum before averaging.
