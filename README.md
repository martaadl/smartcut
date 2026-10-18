# SmartCut retrieval explorer

Qualitative exploration of the supplied Inditex product catalog and multilingual query embeddings. Intended location: `/work/courses/dslab/team-05/smartcut`.

The viewer searches the complete prepared catalog with normalized cosine similarity. It supports the image-plus-text and image-only product embeddings, searchable dataset queries, language selection, catalog filters, score curves, and product details. The cutoff slider is a visual inspection aid. It does not implement a learned truncation method.

## Data layout

```text
/work/courses/dslab/team-05/
  smartcut/                     # this repository
  data/
    raw/
      Dataset_1_catalog.csv
      Dataset_2_search_queries.csv
    processed/                  # created by the importer
      manifest.json
      products.json
      queries.json
      products_mixed.f32
      products_image.f32
      queries.f32
      images/
  results/
```

Do not commit the supplied datasets, prepared vectors, image assets, credentials, or session access links to Git. Raw CSVs remain unchanged. Import writes into a temporary staging directory and only publishes a complete output directory. Existing processed data is never overwritten; choose another output directory for a new release.

## One-time preparation

From a cluster login shell:

```bash
cd /work/courses/dslab/team-05/smartcut
bash scripts/bootstrap.sh
bash scripts/prepare_data.sh
```

The preparation command uses a bounded CPU allocation with account `dslab_cpu`. It streams the multi-GB catalog instead of loading the CSV in memory. It validates dimensions, finite nonzero vectors, unique product-color identifiers and query IDs, normalizes vectors, and stores them as float32 memory maps. Supplied embedded images are materialized; supplied image URLs are retained. Images that cannot be interpreted are explicitly shown as unavailable.

Preparation expects the documented column spellings, including `MIXED_EMBEDING` and `IMAGE_EMBEDING`. It rejects mixed catalog models. The raw CSV SHA is not asserted; source filenames, byte sizes, and modification timestamps are recorded in the manifest.

## Start a viewing session

From a macOS or Linux laptop, the following single command prepares your personal
environment, starts one CPU for at most 15 minutes, forwards its loopback port,
and opens the browser. Replace `ETH_USERNAME` in both places:

```bash
ssh ETH_USERNAME@student-cluster.inf.ethz.ch 'cat /work/courses/dslab/team-05/smartcut/scripts/open_from_laptop.sh' | bash -s -- ETH_USERNAME
```

Keep that terminal open. Ctrl+C cancels only the job created by the launcher.
Only SSH access to the cluster login node is required; ETH VPN may be necessary
from outside the ETH network. A loopback relay uses Slurm steps inside the same
allocation to reach the viewer, so no compute-node password or SSH key is needed.
The launcher uses the existing
shared index. Optional arguments after the username are minutes and the local
port (defaults `15 8765`). The viewer and local port bind only to loopback; no JupyterHub
sharing or public server is enabled.

```bash
cd /work/courses/dslab/team-05/smartcut
bash scripts/start_viewer.sh 15
```

For short inspections, prefer this explicit 15-minute start from a cluster login shell. The default is also 15 minutes when no argument is supplied. It starts one CPU with 4 GiB of memory, and prints the compute hostname, job ID, and a private access link. Ctrl+C stops the viewer and releases the allocation created by this command.

Allocated wall time consumes the course budget even while the viewer is idle. If this command is run inside an existing Slurm allocation, it reuses that allocation without shortening its original time limit. Stopping the viewer then does not release the enclosing allocation. The viewer starts only when you explicitly run a launch command; nothing starts automatically on login.

The HTTP service binds only to the compute node's loopback interface. If you are connected to that compute session through VS Code Remote, forward port `8765` in VS Code's Ports panel and open the printed access link through the forwarded port. For the existing `cluster-tunnel` workflow, a local tunnel can use:

```bash
ssh -N -L 8765:127.0.0.1:8765 cluster-tunnel
```

That alias must connect to the same compute node and allocation as the viewer. Starting a separate `srun` allocation does not automatically retarget an existing cluster tunnel. For authenticated browser access without a laptop SSH tunnel, use the JupyterHub route below.

The first-use link installs an HttpOnly session cookie and redirects to remove the token from the URL. Do not post that access link publicly. The server does not log access tokens, accepts no uploads, and modifies no catalog data. No analytics or external JavaScript/CDN assets are used. Product images can load from the original supplied image hosts.

## Browser access through the course JupyterHub

Install the optional browser environment once with `bash scripts/bootstrap_browser.sh`. At `https://student-jupyter.inf.ethz.ch/`, select `dslab_cpu`, enable the custom environment path, and enter `/scratch/users/YOUR_ETH_USERNAME/dslab/smartcut-venv/bin`. The path must point to the executable directory and contain `batchspawner-singleuser`. Start the server, open a Terminal from the JupyterLab launcher, and run:

```bash
cd /work/courses/dslab/team-05/smartcut
bash scripts/start_in_jupyter.sh
```

Open the printed Jupyter browser path on the same host. This uses the Hub login and its authenticated proxy, keeping the app bound to loopback. This script uses the existing notebook allocation and does not start another Slurm job.

The course portal currently assigns CPU notebooks a fixed 240-minute time limit, and lowering a running job's limit was denied. That allocation consumes course budget while idle. Closing the browser, closing its tab, or stopping Python with Ctrl+C does **not** end the Hub allocation. When finished, open the JupyterHub control panel and select **Stop My Server** to release it. Prefer the standalone 15-minute session above when you can use a forwarded port for a short inspection.

While the catalog is pending, the viewer can list the supplied query texts, but product retrieval is disabled and the missing-data status is explicit. Restart the viewer after the catalog import completes.

## Existing queries and new prompts

The initial viewer selects from the real queries in the supplied CSV and uses their provided vectors. Typing in the query box searches that query dataset; it does not generate a new embedding or silently substitute another query.

Arbitrary new prompts require the exact matching model/version, text instructions/preprocessing, and authorized API credentials or a compatible local encoder. Both `gemini-embedding-001` and `gemini-embedding-2` can produce 3,072-dimensional outputs while using incompatible spaces. Dimensions alone must not select the encoder. Confirm the catalog's actual `MODEL` and Inditex's query-encoding recipe first. No API request is made by this version.

Scores are cosine similarities, not calibrated relevance probabilities. Similarity can retrieve semantically close products that miss an explicit color, material, garment type, or other constraint. Retrieval latency shown in the UI excludes image-network loading and browser rendering.

## Development and validation

Python 3.9+ and NumPy are sufficient; the web server uses the standard library.

```bash
PYTHONPYCACHEPREFIX=/tmp/smartcut-pycache python3 -m unittest discover -s tests -v
node --check static/app.js
```

The tests generate synthetic fixtures in temporary directories; no demonstration products or synthetic embeddings are included in the user-facing data path.

The prior project at https://github.com/Neilus03/hackupc-2024/ informed the product-grid workflow. This implementation uses the current catalog schema and replaces the historical 512-dimensional, cluster-restricted retrieval assumptions.
