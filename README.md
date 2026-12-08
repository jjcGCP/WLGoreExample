# Patent Prior-Art Funnel Reference Implementation (`v1` & `v2`)

Deterministic 6-stage Google Cloud BigQuery + Vertex AI (`Gemini`) patent prior-art search funnel with pre-run cost estimation, hard budget gates, turn-by-turn audit logging, zero-LLM citation verification, FastAPI REST + MCP server, and Cloud Run deployment.

## Architecture Overview (`v1`)

![Patent Prior-Art Funnel Architecture (v1)](docs/architecture_v1.png)

Download editable slide: [docs/architecture_v1.pptx](docs/architecture_v1.pptx)

## Versions Included

| Folder | Highlights | Included Sample Briefs |
| :--- | :--- | :--- |
| **`v1/`** | Baseline 6-stage funnel (`Retrieve -> Rank -> Screen -> Extract -> Synthesize -> Verify`), seeded CPC/assignee/citation/IVF recall, Dec 2026 US pricing, FastAPI + MCP server, Cloud Run deploy script. | `v1/briefs/gore_eptfe_sample_brief.json` |
| **`v2/`** | **Recommended.** Backward-compatible with `v1` briefs AND natively accepts customer JSON (`elements[].feature`, `summary`, `cpc_codes: []`, `assignees: []`, `seed_patents: []`, `date_range`), adds Stage 1 keyword text recall (`route_keyword`), removes zero-seed RRF tie bias, and adds `IN UNNEST` clustered description pruning in Stage 4 (~40x lower Stage 4 BigQuery scan). | `v2/briefs/gore_eptfe_sample_brief.json`, `v2/briefs/burrito_breather_brief.json` |

---

## Where to Change Your GCP Project ID (`# CHANGE ME`)

You can configure your GCP project and BigQuery dataset via **environment variables** (recommended, zero code edits) or by editing the defaults marked `# === CHANGE ME ===`:

| File | Line(s) | Setting / Default |
| :--- | :--- | :--- |
| `v1/src/gore_demo/config.py` & `v2/src/gore_demo/config.py` | Lines 35–44 | `GORE_DEMO_PROJECT_ID` (`YOUR_GCP_PROJECT_ID`), `GORE_DEMO_DATASET_ID` (`WL_Gore`), `GORE_DEMO_BQ_LOCATION` (`US`) |
| `v1/scripts/deploy_cloud_run.sh` & `v2/scripts/deploy_cloud_run.sh` | Lines 5–10 | `PROJECT_ID="${1:-YOUR_GCP_PROJECT_ID}"`, `BQ_DATASET="${3:-WL_Gore}"` |
| `.env.example` | Lines 1–5 | Template for local CLI/server environment variables |

### Prerequisites

- **Python**: **3.11+** (tested on **Python 3.13**; Cloud Run container uses `python:3.13-slim`)
- **Google Cloud CLI (`gcloud`)** with Application Default Credentials (`gcloud auth application-default login`)

### Quickstart (Environment Variables — Recommended)

```bash
cp .env.example .env
# Edit .env and replace YOUR_GCP_PROJECT_ID with your GCP project ID
source .env

cd v2
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Zero-cost pre-run BigQuery dry-run estimate
PYTHONPATH=src .venv/bin/python -m gore_demo.cli estimate \
  --brief briefs/burrito_breather_brief.json --max-budget 20.0

# 2. Execute full 6-stage pipeline and export HTML dashboard + CSV/JSON bundle
PYTHONPATH=src .venv/bin/python -m gore_demo.cli run \
  --brief briefs/burrito_breather_brief.json --max-budget 20.0

# 3. Start local FastAPI REST + Swagger UI (http://127.0.0.1:8080/docs)
export GORE_DEMO_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
PYTHONPATH=src .venv/bin/python -m gore_demo.cli serve-api --port 8080

# 4. Or start MCP stdio server (for Gemini Enterprise or desktop agents)
PYTHONPATH=src .venv/bin/python -m gore_demo.cli serve-mcp
```

### Deploy to Google Cloud Run

```bash
cd v2
bash scripts/deploy_cloud_run.sh YOUR_GCP_PROJECT_ID us-central1 WL_Gore
```

## BigQuery Prerequisites (`US` Multi-Region)

1. Materialize partitioned/clustered patent tables from `patents-public-data.patents.publications` and `patents-public-data.google_patents_research.publications` into your `US` dataset (`patents_sample_core`, `patents_sample_descriptions` clustered by `publication_number`, `patents_research_sample`, `patents_research_embeddings_v1`), plus operational tables (`run_registry`, `audit_log`, `evidence_table`).
2. Create the BigQuery ML remote embedding model `patent_embedding_model` targeting `gemini-embedding-2` via `CONNECTION DEFAULT`.
3. Note: Querying raw unclustered `patents-public-data.patents.publications` directly incurs ~1.08 TiB (Stage 4) + ~1.41 TiB (Stage 6) full description scans per run; a private clustered copy pays back in ~2 runs.

## Running Automated Tests

```bash
cd v1 && PYTHONPATH=src pytest -q
cd ../v2 && PYTHONPATH=src pytest -q
```
