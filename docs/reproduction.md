# Running SmartCut

[Overview](../README.md) · [Methods](methods.md) · [Benchmark tables](results.md)

All commands below run from the repository root. We tested Python 3.12 on a CPU. The core package needs NumPy. The evaluation extra adds pandas, PyArrow and threadpoolctl. The baseline extra adds scikit-learn.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[evaluation,baselines]'
python -m unittest discover -s tests -v
```

| Goal | Inputs | Starting command |
|:---|:---|:---|
| Try the ranking and cutoff | None | `python -m smartcut demo` |
| Try preparation, retrieval, scoring and the viewer | None | `python -m evaluation.example --out results/example` |
| Recreate the report tables | Private replay ZIP | `python -m evaluation.reproduce --inputs private --out results/report` |
| Search the full catalogue | Prepared vectors and query ID | `python -m smartcut search --data data/processed --query-id "$QID"` |
| Recompute benchmark scores | Prepared vectors and reference pools | `python -m evaluation.predict --data data/processed --reference "$REF" --out results/fresh` |

Use a fresh output directory for each experiment. Keep private inputs and generated predictions outside version control. The evaluation commands in this guide use existing embeddings and grades. They make no Gemini calls.

## 1. Run a complete synthetic example

```bash
python -m evaluation.example --out results/example
python -m smartcut.server --data results/example/processed
```

This example builds a 12-product catalogue with two queries. It returns four items for the broad query and one for the narrow query. Against its invented reference labels this gives four true positives, one false positive and one false negative. The pooled F1 in `results/example/metrics/team_cutoff.csv` should be 0.80. These values test the pipeline only.

The server listens on the loopback interface. Open the URL printed in the terminal and keep the access token private. Press Ctrl+C to stop. This viewer uses supplied query vectors. For free-text search with the Inditex catalogue, see the [local web app instructions](../README.md#search-with-your-own-query).

## 2. Reproduce the report from the archived inputs

This route needs authorised access to `SmartCut-private-replay.zip`. The ZIP is kept separately from the repository. Extract it into an empty folder. Keep the inner reference ZIP intact.

```bash
python -m zipfile -e /path/to/SmartCut-private-replay.zip private
python -m evaluation.reproduce --inputs private --out results/report
diff -u docs/results.md results/report/results.md
```

An empty diff means that all published tables match. To check the input files independently on macOS or Linux, run `(cd private && shasum -a 256 -c SHA256SUMS)`.

| File inside the bundle | Contents |
|:---|:---|
| `calibration.parquet` | 1,800 reviews. `dev` is the calibration query number from 1 to 50, `gap` is the distance from the best photo score and `label` is yes, no, unclear or missing. |
| `scores.parquet` | One row per candidate with `query_id`, `variant_id`, catalogue `row`, raw `image` cosine, one-based `joint_rank`, cached phrase cosines in `phrases` and a zero-based `head_index` or −1. This file contains no benchmark grades. |
| `team/ranking_*.csv.gz` | Nine original team rankings. Each has query and variant IDs, a one-based rank, and zero or more binary `shown_*` columns for selection rules. |
| `gemini-reference-100-queries.zip` | The team's offline reference with `gemini_judgments.parquet`, `queries.parquet` and `reference-summary.json`. |

The [archive builder](../evaluation/archive.py) documents how the input table was assembled from the original experiment files. Two missing rows were scored from the source vectors. The builder checks pair alignment, query separation and the mapping of cached phrase scores to catalogue rows.

The [replay command](../evaluation/reproduce.py) refits the four calibration margins and checks the two used in the benchmark. It computes SmartCut and the five ablations, records SHA-256 digests of the predictions, and then loads the reference judgements through the team's evaluator. It reuses the archived team rankings and spaCy phrase similarities. No query parsing, embedding generation, classifier training or photo grading is required in this route.

### Reading the outputs

- `calibration.json` contains the fitted margins. `predictions.json` identifies the six prediction files.
- `comparison/team_cutoff.csv` and `ablations/team_cutoff.csv` give the **pooled** precision, recall and F1 used in the report. Precision excludes unclear or missing labels. The `perfect_*` columns use grades to choose a prefix in hindsight and are upper bounds.
- `comparison/comparison.csv` contains **means over queries**, including ranking metrics. Its legacy F1 column uses every returned item in the denominator. Use `team_cutoff.csv` for the report's pooled F1.
- `comparison/comparison_vs_baseline.csv` contains paired differences. The evaluator also writes per-query files, 95% bootstrap intervals and coverage diagnostics. Warnings about skipped ranks are expected for filters that can reject individual products.
- `audit/fixed_limits.csv` sweeps all fixed lengths. `audit/summary.json` counts queries for which both targets are attainable. `results.md` contains the aggregate tables safe to compare with [the published copy](results.md).

To run individual stages, use

```bash
python -m evaluation.calibrate private/calibration.parquet
python -m evaluation.predict --archive private/scores.parquet --ablations --out results/ranks
python -m evaluation.evaluate_method \
  --reference private/gemini-reference-100-queries.zip \
  --ranking private/team/ranking_A.csv.gz \
  --ranking private/team/ranking_cos_mixed.csv.gz \
  --ranking results/ranks/ranking_SmartCut.csv.gz \
  --restrict --baseline cos_mixed --cutoff-baseline A --out results/comparison
```

## 3. Start from the original catalogue

The private replay bundle omits the full catalogue. For this route, supply the original product and query CSVs or an existing prepared directory.

```bash
python -m smartcut.prepare \
  --catalog data/raw/catalogue.csv --queries data/raw/queries.csv \
  --output data/processed

QID=$(python -c 'import json; print(json.load(open("data/processed/queries.json"))[0]["id"])')
python -m smartcut search --data data/processed --query-id "$QID"
python -m smartcut.server --data data/processed
```

The catalogue CSV requires `FIRST_GLOBAL_PARENT`, `ID_COLOR`, `IMAGE_EMBEDING` and `MIXED_EMBEDING`. The spelling of the last two headers matches the source export. The query CSV requires `SEARCH_QUERY`, `LANGUAGE` and `EMBEDDING`. Vectors must be nonzero finite arrays of equal dimension. The importer writes a manifest, metadata, images when supplied and three normalised float32 matrices.

The search command prints the full selected prefix as JSON. In the viewer, `k` limits the preview to at most 100 cards and `selected_count` is the actual cutoff on the filtered pool. The HTTP endpoint also supports the original image and joint cosine modes.

### Fresh benchmark run

Use the reference to define the candidate IDs. SmartCut's prediction step reads only the IDs. The attribute baselines also use the query text and catalogue metadata. Their training step needs the full catalogue with colour, family, section, title and description fields.

```bash
REF=private/gemini-reference-100-queries.zip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m evaluation.predict --data data/processed --reference "$REF" --out results/fresh
python -m baselines.predict --data data/processed --reference "$REF" --out results/fresh
python -m evaluation.evaluate_method \
  --reference "$REF" --restrict --baseline cos_mixed --cutoff-baseline A \
  --ranking results/fresh/ranking_SmartCut.csv.gz \
  --ranking results/fresh/ranking_A.csv.gz \
  --ranking results/fresh/ranking_cos_mixed.csv.gz --out results/fresh-evaluation
python -m evaluation.audit --reference "$REF" \
  --ranking results/fresh/ranking_SmartCut.csv.gz --out results/fresh-audit
python -m evaluation.timing --data data/processed --reference "$REF"
```

**Why the two routes differ.** One Spanish query is stored with spaces between its letters. Its original cached vector produces a different photo score distribution from the archived run, changing its cutoff from 104 to 120. Near ties can also change order when recomputing dot products. In our macOS arm64 check, 38 of 244,272 SmartCut decisions differed. The fresh run returned 40,850 products and scored 67.84% precision, 64.51% recall and 66.13% F1. Refitting the team baselines changed pooled F1 by up to 0.40 percentage points. Use the archive to compare against the report exactly.

**Timing protocol.** The timing command uses five warm-up queries and then runs each benchmark query once in a seeded order over all 43,248 products. It reports median and 95th-percentile times for the two matrix–vector products, ranking with cutoff, and the complete cached search. It times the cutoff alone again as a separate diagnostic. The report used one CPU core on the ETH student cluster. The computer, numerical libraries and memory bandwidth affect these measurements.
