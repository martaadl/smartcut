# SmartCut

**Adaptive search result filtering for multilingual fashion search**

ETH Zürich · Data Science Lab · Team 5 · Autumn 2026 · In collaboration with Inditex

A search for *trousers* can have hundreds of good matches. A search for *black pleated trousers* may have only a few. SmartCut ranks the products and chooses how many to return for each query. It uses cached embeddings and runs on a CPU.

[How it works](docs/methods.md) · [Benchmark tables](docs/results.md) · [Reproduce the experiments](docs/reproduction.md)

## Try it locally

Use Python 3.12. The quick demo needs only NumPy and works without the course data, a GPU or API credentials.

```bash
git clone https://github.com/martaadl/smartcut.git
cd smartcut
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m smartcut demo
```

Both synthetic queries have five candidates. The same cutoff rule produces two different list lengths.

```text
trousers | 5 candidates | K=3 | returned rows [0, 1, 3]
black pleated trousers | 5 candidates | K=1 | returned rows [0]
```

To run the complete pipeline on a small synthetic catalogue, install the evaluation tools. This also lets you try the local viewer and run all the tests.

```bash
python -m pip install -e '.[evaluation,baselines]'
python -m unittest discover -s tests -v
python -m evaluation.example --out results/example
python -m smartcut.server --data results/example/processed
```

Open the local link printed by the server. Choose a query and run the search. The viewer lets you look below the cutoff. Changing the preview length leaves SmartCut's selection unchanged. The example uses invented grades and vectors and has no product photos.

## How does SmartCut choose the results?

1. **Score each product twice.** Compare the full query with its photo embedding and with a joint embedding of its photo and catalogue text.
2. **Decide the order.** Rank each set of cosine scores from highest to lowest. Use a 60/40 blend of the two one-based ranks. The score is `0.60 / (30 + photo_rank) + 0.40 / (30 + joint_rank)`. Higher scores come first.
3. **Choose the length.** Count how many photo scores fall within 0.07730 of the best photo score. Call that count *K*. Return the first *K* products in the combined ranking.

```python
from smartcut import rank

photo = [0.51, 0.49, 0.46, 0.42, 0.21]
joint = [0.44, 0.39, 0.22, 0.55, 0.20]
result = rank(photo, joint)
print(result.k, result.selected.tolist())  # 3 [0, 1, 3]
```

In this example, rows 0, 1 and 2 fall within the photo margin. Row 3 has the strongest joint score, so it takes the third spot in the final list. The [retrieval code](smartcut/retrieval.py) implements both decisions.

## What did the cutoff change?

We tested every fixed length from 1 to 3,000 on the same ranking. The closest fixed alternative in total volume returned 36 more products across 100 queries and found **9,020 fewer matches**.

| Cutoff on the SmartCut ranking | Returned | Matches | Precision | Recall | F1 | Queries above both 50% targets |
|:---|---:|---:|---:|---:|---:|---:|
| Fixed at 186, the median SmartCut length | 18,310 | 9,077 | 54.81% | 23.65% | 33.04% | 13 |
| Fixed at 421, closest total volume | 40,870 | 15,740 | 42.20% | 41.00% | 41.59% | 16 |
| Fixed at 649, best fixed F1 in hindsight | 62,137 | 20,477 | 35.81% | 53.34% | 42.85% | 15 |
| **SmartCut** | **40,834** | **24,760** | **67.85%** | **64.50%** | **66.13%** | **34** |

<img src="docs/fixed-depths.png" alt="The orange curve shows pooled precision versus recall for all fixed cutoffs. Only the purple SmartCut point is above 50 percent on both axes." width="640">

The benchmark contains 244,272 query–product pairs from 100 prefiltered candidate pools. Gemini graded the photos offline. The scores measure agreement with those judgements within the pools. We fitted the margin on 50 separate queries and inspected the 100-query results when comparing settings. Performance on new queries and recall across the entire catalogue remain open questions.

**Runtime.** With all 43,248 product variants in memory, a cached query took 88.95 ms at the median and 89.67 ms at the 95th percentile on one Intel Xeon E5-2699 v4 CPU core. This measures both similarity searches, ranking and cutoff. Query encoding, loading data and network time are outside the measurement.

## Repository guide

| Path | Contents |
|:---|:---|
| [smartcut/](smartcut/) | Ranking, cutoff, CSV import, command-line search and local viewer |
| [baselines/](baselines/) | Clustering, catalogue classifiers and attribute filters |
| [evaluation/](evaluation/) | Margin fitting, prediction export, team evaluator, ablations and timing |
| [tests/](tests/) | Synthetic tests for retrieval, evaluation, baselines and the viewer API |
| [docs/](docs/) | Method details, aggregate results and reproduction instructions |

The original catalogue, images, query logs, embeddings, reference judgements and private replay bundle are excluded from Git. The [reproduction guide](docs/reproduction.md) describes the input formats and the commands for people with authorised access.

## Team

Marta Adarve De León, Rachita Agrawal, Neil De La Fuente and Klaudia Honkisz

Inditex collaborators Laura Rodriguez Barreiro and Ignacio Arévalo Evans · Academic supervisor Valentina Boeva

The project code is available under the [MIT License](LICENSE). The licence does not grant rights to Inditex data or product imagery.
