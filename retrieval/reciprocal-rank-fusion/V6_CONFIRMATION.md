# V6 confirmation engineering

The [protocol](V6_PROTOCOL.md), [addendum](V6_ADDENDUM.md) and [development selectors](experiments/results/v6-development/selectors.json) remain frozen. No target scores are reported here. Passing the software tests does not certify a GPU or establish H1.

## Boundaries

| Stage | Inputs | Output |
|---|---|---|
| Local custodian | [Official BEIR archives](https://github.com/beir-cellar/beir#-available-datasets), development text and split records | Text-only public directory, ten-query support files, partition manifest |
| Retrieval | Public directory and locked model files for neural runs | Top-100 document IDs and scores, runtime and input hashes |
| Isolated fitting | Ten support rows per collection with labels and ABC rankings, frozen OLS coefficients | E, R, every baseline, tie counts, extrapolation flags, predictions and actions |
| Seal | All six collections, all three pairs, GPU and data integrity records | Exclusive-create decision archive and digest |
| Evaluation custodian | Verified archive, retrieval caches and private BEIR ZIPs | Per-query utilities, mechanism audit, paired bootstrap, decision and primary lock |
| Sensitivity | Completed primary archive and all its verified output hashes | H3 and D by draw |

The fitting process runs under Linux Bubblewrap with a read-only system interpreter, isolated namespaces, no network or project mount and just the worker source. It reads the support payload from stdin. No unsafe fallback runs if isolation fails. The custodian retains the original private ZIPs. This is process separation, not protection from a person with unrestricted filesystem access. Keep the source checkout and the decision digest independently for audit. Evaluation verifies all inputs and reruns the isolated fitting step before opening evaluation qrels. The digest is a consistency check, not an external timestamp.

## Local checks and preparation

Run from `retrieval/reciprocal-rank-fusion/experiments` with the [development dependencies](experiments/requirements-v6.txt), Python 3.11+, curl, Git, Bubblewrap and a system Python at `/usr/bin/python3`. Keep generated files in the ignored data directory. Use a dedicated empty base for each run. The fetch command resumes partial transfers and verifies the six official ZIPs. Do not start a second fetch against an active download.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=data/v6-confirm
python verify_v6.py
python -m unittest -v test_v6_development confirmation.test_pipeline
python -m confirmation.check_parity
python -m confirmation.fetch "$base"
python -m confirmation.prepare "$base"
```

The optional parity check needs the three development retrieval caches. It compares draw zero across 45 pairs for action parameters, ties and features. The synthetic test uses fixture archives and simulated GPU provenance, the actual isolated worker and all 10,000 bootstrap replicates. It shortens sensitivity to three draws. No real target grades are needed for either test.

The custodian reads only test qrels for the target panel. Allocate primary support after normalized text filtering in protocol order. The Android subset uses the full CQADupStack archive for its published integrity check. Preparation writes only eligible query texts and corpus records to `public/`. Never transfer `private/`, `support/`, `partitions.json`, or raw dataset ZIPs to a retrieval machine. Keep the original public and private files unchanged until the final audit.

## GPU preflight and retrieval

The [model lock](experiments/confirmation/lock.py) pins both tokenizers to the corresponding model commits. The [file manifest](experiments/confirmation/blobs.json) checks Git blob IDs for tokenizer and configuration files. Weight files have separate SHA-256 checks. Use the GPU bundle on a CUDA host with cuDNN and nvidia-smi. No target texts are needed for preflight.

| Retriever | Hugging Face revision | Computation |
|---|---|---|
| B | [MiniLM 14ca9be](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L6-cos-v5/tree/14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3) | Masked mean pooling, unit normalization and exhaustive dot products |
| C | [SPLADE 49cf4c7](https://huggingface.co/naver/splade-cocondenser-ensembledistil/tree/49cf4c7b0db5b870a401ddf5e2669993ef3699c7) | Masked max of log1p of positive logits and exhaustive sparse dot products |

Build the code-only package locally with `python -m confirmation.bundle "$base/gpu-code.zip"`. Extract it on the GPU host and run the following from its root. The model command can use a prepopulated, verified models directory. It requires network access only for missing files.

```bash
python -m pip install -r confirmation/gpu-requirements.txt
python -m confirmation.pins models
python -m confirmation.gpu_job models runs
```

Preflight archives the device, driver, numerical versions, precision flags and both immutable revisions before synthetic inference. It runs the same batch twice for each model and requires bitwise equality, finite nonzero outputs and float32. A failure blocks inference. Preserve failed logs and use a fresh output directory when correcting an environment. Keep a single verified environment for the panel. GPU encoders process eight texts per batch with right truncation at 256 tokens. Search runs on the CPU in bounded blocks. An ID tie at the block cutoff is resolved before truncation.

After successful preflight, use only the text export on the GPU host. Run `python -m confirmation.gpu_job models runs --public public`. A single collection can be chosen with `--collection`. Return the entire runs directory to the local base. The coordinator checks every returned ranking and manifest. Run BM25 locally against the same public files.

```bash
for name in fiqa scidocs quora cqadupstack/android trec-covid webis-touche2020
do
  python -m confirmation.retrieve A "$base/runs" --public "$base/public" --collection "$name" || break
done
python -m confirmation.archive "$base"
```

The seal records source file hashes, Git HEAD, 18 sets of actions and all fitted configurations. A dirty checkout requires retaining those exact source files in addition to the Git revision. Archive both `decisions.json` and `seal.json` before releasing evaluation. Do not edit the checkout between sealing and evaluation.

## Evaluation and interpretation

The evaluation custodian runs `python -m confirmation.evaluate primary "$base"` only after the seal exists. A partial run cannot initiate sensitivity. Retain failed outputs, diagnose the problem and apply the protocol stopping rules. Once the primary report and six query-level arrays are locked, `python -m confirmation.evaluate sensitivity "$base"` performs the remaining 99 draws. It uses the recorded primary choices for draw zero.

Read `primary/report.json` starting with the two-action oracle headroom over QO. Each oracle choice applies to all evaluation queries for one pair and support draw, with fitted offsets and weights held fixed. H1 and the practical recommendation are separate fields. Mechanism entries sum per-query normalized contributions, so divide them by that collection’s evaluation query count to recover a mean. Distinct ranking counts refer to distinct joint top-ten orders across the ten support cases. The primary interval conditions on these collections, support queries and fitted rules.

The supplied independent development audit reported 271 QO/QO+ disagreements in 4,500 rows, of which only 74 changed utility. R selected equal weights in 1,932 rows. Those development observations motivated descriptive counts only. They do not alter the six features, support budget, 0.002 threshold or interpretation of the primary contrast.
