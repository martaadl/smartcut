# Methods and evaluation

[Overview](../README.md) · [Results](results.md) · [Reproduction](reproduction.md)

## One query, two rankings

The catalogue has 43,248 product variants. A variant identifies a product and its colour. Each variant has two normalised vectors, one from its photograph and one from the photograph together with catalogue text. The supplied query vectors share their 3,072-dimensional space.

For each query, compute the two dot products per candidate. With unit-length vectors these are cosine similarities. Sort each list from high to low to get photo rank $r_I$ and joint rank $r_J$, starting at 1. Sort candidates by decreasing fusion score

$$
S(i) = \frac{0.60}{30+r_I(i)} + \frac{0.40}{30+r_J(i)}.
$$

A product near the top of both rankings gets a high score. The offset of 30 limits the influence of a single first-place rank. An exact tie in photo score follows catalogue order. Ties in joint score or in the final score follow photo rank. The ranking score has no probability interpretation.

## One margin, a different length for each query

Write $s_I(i)$ for the raw photo similarity. The cutoff is

$$
K(q) = \sum_{i\in C_q} \mathbf{1}\left[\max_{j\in C_q}s_I(j)-s_I(i) \leq 0.07730356355254125\right].
$$

Here $C_q$ is the set of available candidates. The cutoff counts products close to the best photo match. SmartCut shows the first $K$ products by $S$. It can include products outside the photo margin because the joint ranking can move them up.

When a single product stands out, the rule can return just that one. Many similar scores can produce a long list. Even a weak top score qualifies, so a non-empty pool always returns at least one product. An empty pool returns zero. The rule does not detect searches with no valid match.

### How we fitted the margin

We started with 15 queries that could be judged visually and added five from each of seven language groups. We excluded queries with cosine similarity of 0.80 or higher to any benchmark query. This reduces the risk of repeated intents, though paraphrases can still slip through.

For each query we shortlisted up to 2,904 variants by catalogue metadata and sampled up to 96 from outside that set. The 50 pools contained 135,172 pairs. We used the earlier 70/30 ranking to sample 36 photographs per query without replacement. For a full pool the eight rank bands ended at 10, 30, 80, 200, 450, 900, 1,600 and 3,000. We drew 4, 4, 4, 5, 5, 5, 5 and 4 examples respectively and adjusted for shorter pools.

OpenAI Codex reviewed shuffled photos against the requested attributes without seeing scores, ranks or Gemini grades. There were 434 matches, 1,174 non-matches, 180 unclear cases and 12 missing photos. These are model judgements. We used the 1,608 clear cases.

[Margin fitting](../evaluation/calibrate.py) tests every observed gap from the best photo score in the **entire candidate pool**. During this fit, a reviewed item qualifies by its own photo gap. We pool the reviewed decisions without sampling weights, require precision and recall both strictly above 50%, and maximise

$$
F_\beta = \frac{(1+\beta^2)TP}{(1+\beta^2)TP+FP+\beta^2 FN}.
$$

| Calibration queries | Clear reviews | F1 margin | F2 margin |
|---:|---:|---:|---:|
| 15 | 488 | 0.06712 | 0.08981 |
| 50 | 1,608 | 0.05594 | 0.07730 |

We used the wider F2 margin from all 50 queries to give recall more weight. These sample scores are useful for choosing a threshold. The sampling design and the switch to a fused prefix at retrieval time make them unsuitable as performance estimates for the catalogue.

## What we compared

The [team baselines](../baselines/) use classifiers trained on labels derived from catalogue metadata. We project vectors onto 256 principal components and split the catalogue into two halves. Each product receives predictions from a model fitted on the other half. Query predictions average the two models.

| Evaluation name | Procedure |
|:---|:---|
| `cos_image`, `cos_mixed`, `cos_fused` | Order by photo cosine, joint cosine or the sum of the two robustly standardised scores. These baselines only rank products. |
| `A`, `A_image` | Cluster the top 300 joint or photo results after removing learned colour directions. When the query indicates a colour confidently, boost likely matches. A second selection rule also filters by colour. |
| `C` | Predict product families, cluster within likely families and boost confident attribute matches. Fall back to A if more than five families are needed to cover 80% of predicted probability. |
| `D_mixed`, `D_image` | Parse category, cut or fit, material or details, and colour. Rank by the fraction of requests met at each priority level. Loose selection uses the first level. Strict selection also requires the remaining available levels, falling back to loose if empty. |
| `E` | Use the joint attribute method's category filter, cluster photo vectors, then order retained items by the remaining attribute priorities. |

[Clustering](../baselines/clustering.py) uses average linkage and cuts at the median pairwise cosine distance after colour removal. Each cluster receives the mean of its three highest robustly standardised query scores, or all members if smaller. We keep clusters scoring at least 4.5 and within 2 units of the best. Standardisation uses the catalogue median and 1.4826 times the median absolute deviation.

The [ablations](../evaluation/predict.py) hold the list length fixed while changing the ordering to photo only, joint only, 70/30 fusion or 60/40 with spaCy phrases. For 40 queries, the [phrase scorer](../evaluation/components.py) combines cached whole-query and phrase similarities after scaling each column by its median and interquartile range. The other 60 use the whole query. The final ablation keeps the 60/40 ranking fixed and uses the narrower F1 margin.

## What the benchmark measures

We used the 80 most frequent searches and a random sample of 20 others occurring at least twice. The 100 pools contain 94 to 3,000 products each. Gemini 3.5 Flash-Lite judged photos in batches of up to eight. Grades 2 and 3 count as matches. Grades 0 and 1 count as non-matches. Of 244,272 pairs, 38,388 were matches and 10,344 had no clear grade.

For pooled precision we divide the number of returned matches by the number of returned products with clear grades. For recall we divide by all known matches in the pools. SmartCut returned 40,834 products, including 24,760 matches, 11,734 non-matches and 4,340 without a clear grade. It missed 13,628 known matches.

The [prefix audit](../evaluation/audit.py) also asks whether *any* list length would have worked for each query. For a prefix with $T$ matches and $J$ judged products and a pool with $G$ matches, both targets hold exactly when $2T>J$ and $2T>G$.

| Outcome | Queries |
|:---|---:|
| SmartCut exceeded both targets | 34 |
| The list ended before the first qualifying prefix | 18 |
| The list ended after the last qualifying prefix | 10 |
| No prefix could meet both targets | 34 |
| No known matches, so recall was undefined | 4 |

A cutoff cannot skip a partial match above a true match. For example, a plain green shirt can rank above a green-and-white shirt even when both colours were requested. The 34 infeasible queries need a better ordering or a filter that can reject individual products.

The benchmark is a proxy for relevance within these pools. Gemini can misjudge individual attributes and relevant products may lie outside the pools. We inspected the benchmark while comparing margins and fusion weights. A new set of queries would be needed for an independent estimate of generalisation.
