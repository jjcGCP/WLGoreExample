# W. L. Gore Patent Funnel Demo — 10-Minute Live Walkthrough Script

**Project**: `YOUR_GCP_PROJECT_ID` *(CHANGE ME via `GORE_DEMO_PROJECT_ID`)* | **Dataset**: `WL_Gore` (`US` multi-region)  
**Models (`v3`)**: `gemini-embedding-2` (Stage 2) → `AI.RANK` (`semantic-ranker-default@latest`, Stage 2.5) → `gemini-3.5-flash-lite` (Stage 3) → Hybrid Keyword + `AI.RANK` + `gemini-4-hydrogen` (Stage 4) → `gemini-4-carbon` (Stage 5) → Zero-LLM Verifier (Stage 6)

---

## Walkthrough Mapped to Gary Harp's 7 Demo Questions

1. **Workflow Layout (Q1)**: Show the deterministic 6-stage orchestrator (`src/gore_demo/pipeline.py`) vs. an unconstrained chat loop (explaining why Gore's previous run reviewed 18 of 31,700 docs). Open `WL_Gore.audit_log` to inspect turn-by-turn SQL, BQ job IDs, prompts, and token counts.
2. **Pre-Run Cost Estimation & Budget Gates (Q2)**:
   ```bash
   PYTHONPATH=src .venv/bin/python -m gore_demo.cli estimate --brief briefs/gore_eptfe_sample_brief.json --max-budget 15.0
   ```
   Show BigQuery `dryRun=true` bytes scanned + token projection before spending a cent, plus `--batch-preview` for the 50% Vertex Batch discount.
3. **Best-Fit Gemini Tiering + `AI.RANK` (Q3)**: Walk through exact token/cost per stage in the HTML Dashboard's Audit Log table (`AI.RANK` cross-encoder reranking 3,000 docs for `~$0.03` and trimming Stage 3 input to 1,500 docs → `gemini-3.5-flash-lite` screening 1,500 docs → Hybrid Keyword + `AI.RANK` passages + `gemini-4-hydrogen` extracting 300 docs → `gemini-4-carbon` synthesizing only the structured top-50 matrix, including `thoughts_token_count` audit accounting).
4. **Search & Embeddings Strategy (Q4)**: Highlight the two verified dataset realities:
   - `embedding_v1` (64-dim closed WSABIE vector) powers Stage 1 **seed-patent similarity** (`idx_research_embedding_v1`), not free-text brief queries.
   - Stage 2 embeds only the working set + **each of Gore's 4 technical elements separately** (`gemini-embedding-2`, 768 dims — natively multimodal ready for future patent diagrams/PDFs) and fuses with fielded truncation/proximity SQL via deterministic RRF.
   - Stage 2.5 applies BigQuery `AI.RANK` (`semantic-ranker-default@latest`) with adaptive fusion (`1.0 / 1.0` RRF+AI.RANK on seeded briefs; `0.25 / 1.0` AI.RANK-dominant on zero-seed briefs) before trimming to `effective_stage2_5_top_k` (default `1,500`), cutting Stage 3 Flash-Lite volume by 50%.
   - Highlight the US-only `claims_localized` / `description_localized` schema finding (`4.48M` US descriptions vs. `34.73M` total rows) and US-first `family_id` deduplication.
5. **In-BigQuery vs. Agent Execution (Q5)**: Explain why Stages 1–3 run directly inside BigQuery (`AI.GENERATE_EMBEDDING`, `AI.RANK`, and `AI.GENERATE` for interactive speed, or Vertex Batch BQ→BQ for 50% off), while Stage 4 fuses deterministic keyword scores with batched `AI.RANK` over claim/paragraph chunks before calling `gemini-4-hydrogen`.
6. **Dual-Consumer Integration (Q6)**:
   - Start FastAPI (`127.0.0.1:8080`): `PYTHONPATH=src .venv/bin/python -m gore_demo.cli serve-api --port 8080`
   - Start MCP Server (`stdio`): `PYTHONPATH=src .venv/bin/python -m gore_demo.cli serve-mcp`
   Show how both Gemini Enterprise and Gore's existing desktop agent call the identical 4 tools (`estimate_patent_run`, `run_patent_pipeline`, `get_funnel_summary`, `export_evidence_bundle_tool`).
7. **Run Economics, Recall, Miss Rate & Zero-LLM Verification (Q7)**:
   Open the exported `exports/run_<id>_dashboard.html` in a browser: filter by **Seeds Only** (Recall), **REJECT AUDIT** (Stage 3 Miss Rate), and **VERIFIED / QUOTE_MISMATCH** (Stage 6 deterministic source check), and click live `patents.google.com` links.
