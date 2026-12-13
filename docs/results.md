# Benchmark results

The tables use the same 100 candidate pools. Precision, recall and F1 pool counts across queries. Pass counts the queries where both precision and recall exceeded 50%. Length includes ungraded products. Precision and recall exclude them.

## Result selection

| Method | Median K | Precision | Recall | F1 | Pass |
|:---|---:|---:|---:|---:|---:|
| SmartCut (60/40) | 186 | 67.85% | 64.50% | 66.13% | 34 |
| Joint clusters | 259 | 49.41% | 25.98% | 34.05% | 10 |
| Joint clusters + colour | 160 | 57.87% | 21.81% | 31.68% | 9 |
| Photo clusters | 236 | 47.32% | 21.83% | 29.88% | 13 |
| Photo clusters + colour | 156 | 52.76% | 18.40% | 27.29% | 12 |
| Family clusters | 693 | 23.64% | 55.86% | 33.22% | 4 |
| Joint attributes, loose | 2,228 | 19.67% | 83.10% | 31.80% | 7 |
| Joint attributes, strict | 24.5 | 31.98% | 23.97% | 27.40% | 7 |
| Photo attributes, loose | 2,126 | 19.88% | 82.17% | 32.02% | 6 |
| Photo attributes, strict | 48 | 39.53% | 29.28% | 33.64% | 5 |
| Category clusters | 1,442.5 | 21.69% | 71.10% | 33.23% | 7 |

The colour and attribute filters can skip products in the ranking. SmartCut always returns a contiguous prefix. See [the methods](methods.md) for the selection rules.

## Ablations

All rows use the same length per query except the last, which changes only the margin.

| Method | Median K | Precision | Recall | F1 | Pass |
|:---|---:|---:|---:|---:|---:|
| SmartCut (60/40) | 186 | 67.85% | 64.50% | 66.13% | 34 |
| Photo ranking | 186 | 66.48% | 63.18% | 64.79% | 31 |
| Joint ranking | 186 | 66.70% | 63.51% | 65.07% | 31 |
| 70/30 weighting | 186 | 67.71% | 64.36% | 65.99% | 32 |
| 60/40 with spaCy components | 186 | 66.29% | 63.08% | 64.65% | 29 |
| 60/40 with the narrower F1 margin | 69 | 83.85% | 36.89% | 51.23% | 10 |

## Top ten before applying any cutoff

Each query carries equal weight. P@10 counts matches in the first ten positions. nDCG@10 gives more weight to high grades near the top. Both give ungraded items zero credit.

| Ranking | P@10 | nDCG@10 |
|:---|---:|---:|
| SmartCut (60/40) | 77.70% | 79.73% |
| Joint clusters | 74.30% | 76.50% |
| Photo clusters | 75.50% | 78.15% |
| Family clusters | 73.00% | 76.22% |
| Joint attributes | 71.40% | 74.85% |
| Photo attributes | 72.70% | 76.11% |
| Category clusters | 71.30% | 74.76% |
| Joint cosine | 75.00% | 77.34% |
| Photo cosine | 76.10% | 78.55% |
| Sum of standardised cosines | 77.70% | 80.03% |

## Fixed lengths on the SmartCut ranking

Each fixed length is capped at the number of candidates. The three rows use the median SmartCut length, the closest total number returned and the best fixed F1 in hindsight, respectively.

| K | Returned | Matches | Precision | Recall | F1 | Pass |
|---:|---:|---:|---:|---:|---:|---:|
| 186 | 18,310 | 9,077 | 54.81% | 23.65% | 33.04% | 13 |
| 421 | 40,870 | 15,740 | 42.20% | 41.00% | 41.59% | 16 |
| 649 | 62,137 | 20,477 | 35.81% | 53.34% | 42.85% | 15 |

[Reproduce these tables](reproduction.md) with the private benchmark bundle. The benchmark informed model selection, so these results describe this sample.
