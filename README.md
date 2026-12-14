# SmartCut

**Adaptive search result filtering for multilingual fashion search**

ETH Zürich · Data Science Lab · Team 5 · Autumn 2026 · In collaboration with Inditex

A search for *trousers* can have hundreds of good matches. A search for *black pleated trousers* may have only a few. SmartCut ranks the products and chooses how many to return for each query. The product embeddings are precomputed, so ranking and cutoff selection run on a CPU.

[How it works](docs/methods.md) · [Benchmark tables](docs/results.md) · [Detailed evaluation guide](docs/reproduction.md)

## Search with your own query

Type a new query, browse the ranked photos and see where SmartCut stopped. For the report tables, go straight to [benchmark evaluation](#reproduce-the-report-results).

**1. Get the two Inditex files.** Put `Dataset_1_catalog.csv` and `Dataset_2_search_queries.csv` in the same folder. The example below uses Downloads. You need Git and Python 3.10 or newer on macOS or Linux.

**2. Start the app.** Open a terminal and run the following commands. If you already have the latest version, open the repository folder and run only the last line.

```bash
git clone https://github.com/martaadl/smartcut.git
cd smartcut
python3 run_demo.py --csv-dir "$HOME/Downloads"
```

Change `"$HOME/Downloads"` if your files are elsewhere. The first run prepares the catalogue in `data/processed` and can take a few minutes. The launcher installs NumPy in a local environment if needed. Future runs reuse the prepared data.

**3. Choose how to search.** The launcher reads `GEMINI_API_KEY` if set. Otherwise, it asks for a key in the terminal.

- **New queries** — Enter your own Gemini API key at the hidden prompt. Try *burgundy cropped suede jacket* or *falda plisada azul marino* in the search box.
- **Saved queries** — Press Enter without a key and choose one of the 1,400 supplied queries. Add `--saved-only` to the launch command to use this mode even when a key is set.

**4. Inspect the results.** The browser opens automatically. The heading shows how many of the 43,248 products SmartCut selected. Click **Show more** to see the rest, **At the cutoff** to compare the last few products kept with the first few left out, or a product photo to see its ranks.

Keep the terminal open. If the browser did not open, use the private local link printed there. Press Ctrl+C to stop. From the repository folder, run `python3 run_demo.py` to start again. For a catalogue prepared elsewhere, use `python3 run_demo.py --data /path/to/processed`.

The app runs on your computer. New query text goes to Google's `gemini-embedding-2` API and may incur charges. The default limit is 50 new requests per run. The app reuses recent queries in memory. Product photos load from Inditex image servers. Ranking runs locally. Keep both CSVs and your API key private.

## Other ways to run SmartCut

These options require no API key. Start with [setup](#set-up-once) for the option you want.

| Goal | Files you need | Instructions |
|:---|:---|:---|
| Reproduce the report's benchmark tables | `SmartCut-private-replay.zip` only | [Reproduce the results](#reproduce-the-report-results) |
| Filter saved queries and export ranked IDs | Both Inditex CSVs or an already prepared catalogue | [Use the saved-query viewer and CLI](#run-smartcut-on-the-inditex-dataset) |
| Try SmartCut without private files | None | [Run the synthetic demo](#try-the-synthetic-demo) |

The evaluation ZIP contains the benchmark inputs. Full-catalogue search requires the Inditex data. Request private files from the team and keep them and any individual predictions out of GitHub.

### Set up once

If you have not cloned the repository yet, run `git clone https://github.com/martaadl/smartcut.git` and `cd smartcut`. From the repository folder, set up Python 3.12 for the command-line tools and evaluation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

In a new terminal, return to the repository folder and run `source .venv/bin/activate` again.

## Run SmartCut on the Inditex dataset

After [setup](#set-up-once), follow these steps with the two original CSVs. If you already have `data/processed/manifest.json`, go straight to step 2.

**1. Prepare the catalogue once.** Both CSVs already contain embeddings. Set `DATA_DIR` to the folder that contains them. The example uses your Downloads folder.

```bash
DATA_DIR="$HOME/Downloads"
python -m smartcut.prepare \
  --catalog "$DATA_DIR/Dataset_1_catalog.csv" \
  --queries "$DATA_DIR/Dataset_2_search_queries.csv" \
  --output data/processed
```

Allow a few minutes for the import. Check the final summary for **43,248 products** and **1,400 queries**.

**2. Open the saved-query viewer.**

```bash
python -m smartcut.server --data data/processed
```

Open the local link printed in the terminal and keep it private. Leave **SmartCut** selected and click a query on the left. The heading shows how many products SmartCut selected (*K*). **Products to preview** controls how many cards you see. Press Ctrl+C in the terminal to stop the viewer.

This viewer filters the 1,400 supplied queries. To type new text, use the [local search app](#search-with-your-own-query).

**3. Save the complete result list (optional).** This runs the first supplied query and writes its ID, cutoff `k` and all selected `variant_ids` in rank order.

```bash
QID=$(python -c 'import json; print(json.load(open("data/processed/queries.json"))[0]["id"])')
mkdir -p results
python -m smartcut search --data data/processed --query-id "$QID" > results/search.json
```

## Reproduce the report results

After [setup](#set-up-once), you only need `SmartCut-private-replay.zip`. It contains the archived scores, calibration judgements, team rankings and Gemini grades. You can skip the catalogue import.

**1. Install the evaluation tools and extract the bundle once.** Set `BUNDLE` to the path of your ZIP. Leave the inner archive, `private/gemini-reference-100-queries.zip`, intact.

```bash
BUNDLE="$HOME/Downloads/SmartCut-private-replay.zip"
python -m pip install -e '.[evaluation]'
python -m zipfile -e "$BUNDLE" private
```

**2. Run the evaluation and check the tables.**

```bash
OUT="results/report"
python -m evaluation.reproduce --inputs private --out "$OUT" &&
  diff -u docs/results.md "$OUT/results.md" &&
  echo "Benchmark tables match."
```

Look for `Benchmark tables match.` at the end. This confirms that the generated tables match the [published results](docs/results.md). Warnings about skipped ranks are expected for baselines that filter out individual products.

For the 100 benchmark queries, the SmartCut row should show **67.85% precision, 64.50% recall and 66.13% F1**.

| Output | What to look for |
|:---|:---|
| `results/report/results.md` | Summary tables for the report |
| `results/report/comparison/team_cutoff.csv` | Pooled metrics for SmartCut and the other methods |
| `results/report/ablations/team_cutoff.csv` | Pooled metrics for the ablations |
| `results/report/audit/fixed_limits.csv` | Comparison with every fixed cutoff |

For another run, repeat step 2 with a fresh output folder, for example `OUT="results/report-2"`. The evaluator preserves earlier runs.

The benchmark uses a different candidate pool for each query. A full-catalogue search can return a different *K*. See the [reproduction guide](docs/reproduction.md) to recompute scores from the original embeddings or inspect individual evaluation steps.

## Try the synthetic demo

After [setup](#set-up-once), run the built-in example.

```bash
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
| [run_demo.py](run_demo.py) | Launch the web app for new and saved queries |
| [smartcut/](smartcut/) | Ranking, cutoff, CSV import, command-line search and browser interfaces |
| [baselines/](baselines/) | Clustering, catalogue classifiers and attribute filters |
| [evaluation/](evaluation/) | Margin fitting, prediction export, team evaluator, ablations and timing |
| [tests/](tests/) | Synthetic tests for retrieval, evaluation, baselines and the viewer API |
| [docs/](docs/) | Method details, aggregate results and reproduction instructions |

The original catalogue, images, query logs, embeddings, reference judgements and private replay bundle are excluded from Git. The [reproduction guide](docs/reproduction.md) describes the input formats and the commands for people with authorised access.

## Team

Marta Adarve De León, Rachita Agrawal, Neil De La Fuente and Klaudia Honkisz

Inditex collaborators Laura Rodriguez Barreiro and Ignacio Arévalo Evans · Academic supervisor Valentina Boeva

The project code is available under the [MIT License](LICENSE). The licence does not grant rights to Inditex data or product imagery.
