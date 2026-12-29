# AI Research Lab

A collection of paper reproductions, controlled experiments, and technical notes by Vishvambar Udavant.

The goal is to understand **why an approach works, where it fails, and whether a proposed improvement actually helps**.

## Research index

| Area | Paper / experiment | Status |
|---|---|---|
| Information retrieval | [Reciprocal Rank Fusion (SIGIR 2009)](retrieval/reciprocal-rank-fusion/) | Reading completed; reproduction pending |

## Research areas

- [Information retrieval](retrieval/) — ranking, retrieval, fusion, and evaluation.
- [Agentic AI](agentic-ai/) — tool use, orchestration, verification, and reliability.
- [Computer vision](computer-vision/) — perception, preprocessing, and evaluation.

## How experiments are documented

Each experiment records the original paper, the research question, assumptions, implementation, dataset and split, baselines, measured results, failure analysis, and reproducible commands.

1. Understand the underlying problem and method.
2. Implement the smallest meaningful experiment.
3. Compare with a baseline under the same conditions.
4. Examine failures and report limitations, including negative results.
5. Record setup, seeds, metrics, and commands.

Clearly distinguish a small reproduction or adaptation from an exact replication of the authors' experiments. No unmeasured claims or private datasets.

## Start a reproduction

Copy [the experiment template](templates/experiment/README.md) into the relevant research area. Keep dependencies and execution instructions specific to that experiment.
