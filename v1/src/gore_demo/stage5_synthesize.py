"""Stage 5: Executive synthesis over Stage 4 top-50 structured evidence matrix (Gemini Pro)."""

from __future__ import annotations

import json
import time
from typing import Any

from google.cloud import bigquery

from gore_demo.audit import AuditLogger
from gore_demo.config import DemoConfig, estimate_bq_cost_usd, estimate_llm_cost_usd
from gore_demo.models import SearchBrief


def build_stage5_prompt(brief: SearchBrief, top_rows: list[dict[str, Any]]) -> str:
    """Serialize Stage 4 verified matrix into a bounded prompt for Gemini Pro."""
    if not top_rows:
        raise ValueError("Stage 5 requires at least one Stage 4 evidence record")
    compact = []
    for row in top_rows[: brief.funnel_targets.stage4_top_k]:
        compact.append({
            "pub": row["publication_number"],
            "is_seed": bool(row.get("is_seed", False)),
            "verdict": row.get("stage4_verdict"),
            "explicit_elements": row.get("explicit_element_count", 0),
            "summary": (row.get("technical_summary") or "")[:300],
            "matrix": row.get("element_matrix", []),
        })
    elements_desc = [
        {"id": e.id, "name": e.name, "description": e.description}
        for e in brief.technical_elements
    ]
    return (
        "You are a Principal Patent Strategist synthesizing structured prior-art evidence.\n"
        f"Topic: {brief.title}\n"
        f"Technical Elements: {json.dumps(elements_desc)}\n"
        "Instructions:\n"
        "1. Use ONLY the publication numbers and structured element matrix below.\n"
        "2. Identify 3-5 core technical themes across the closest references.\n"
        "3. Rank the top 5 closest prior-art publication numbers with exact justification.\n"
        "4. Identify any technical elements or combinations NOT well covered (whitespace/gaps).\n"
        "5. Propose 3 concrete query-language variants (new keywords/CPCs) to test recall expansion.\n"
        f"Structured Evidence ({len(compact)} patents):\n"
        f"{json.dumps(compact)}"
    )


def run_stage5_synthesis(
    *,
    client: bigquery.Client,
    config: DemoConfig,
    brief: SearchBrief,
    stage4_rows: list[dict[str, Any]],
    audit: AuditLogger,
) -> dict[str, Any]:
    """Run Gemini Pro synthesis over Stage 4 top-50 structured records via BigQuery AI.GENERATE."""
    t0 = time.monotonic()
    candidates = [r for r in stage4_rows if not r.get("is_miss_rate_audit")]
    top_rows = candidates[: brief.funnel_targets.stage4_top_k]
    if not top_rows:
        return {
            "executive_summary": "No patents reached Stage 5 synthesis.",
            "themes": [],
            "closest_references": [],
            "uncovered_elements": [],
            "query_variants": [],
        }

    prompt = build_stage5_prompt(brief, top_rows)
    endpoint = config.stage5_model
    sql = f"""
SELECT
  gen.executive_summary,
  gen.themes,
  gen.closest_references,
  gen.uncovered_elements,
  gen.query_variants,
  gen.status,
  COALESCE(INT64(gen.full_response.usage_metadata.prompt_token_count), 0) AS prompt_tokens,
  COALESCE(INT64(gen.full_response.usage_metadata.candidates_token_count), 0)
    + COALESCE(INT64(gen.full_response.usage_metadata.thoughts_token_count), 0) AS output_tokens
FROM (
  SELECT
    AI.GENERATE(
      @synthesis_prompt,
      endpoint => '{endpoint}',
      model_params => JSON '{{"generation_config": {{"temperature": 0.1, "max_output_tokens": 8192}}}}',
      output_schema => 'executive_summary STRING, themes ARRAY<STRING>, closest_references ARRAY<STRUCT<publication_number STRING, rationale STRING>>, uncovered_elements ARRAY<STRING>, query_variants ARRAY<STRING>'
    ) AS gen
)
"""
    job = client.query(
        sql,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("synthesis_prompt", "STRING", prompt)],
            labels={config.job_label_key: config.job_label_value},
        ),
        location=config.location,
    )
    row = next(iter(job.result(timeout=config.bq_query_timeout_sec)))
    prompt_toks = int(row["prompt_tokens"] or 0)
    out_toks = int(row["output_tokens"] or 0)
    llm_cost = estimate_llm_cost_usd(config.stage5_model, prompt_toks, out_toks)
    bq_billed = int(job.total_bytes_billed or 0)
    bq_cost = estimate_bq_cost_usd(bq_billed, config.bq_price_per_tib)

    synthesis = {
        "executive_summary": row["executive_summary"] or "",
        "themes": list(row["themes"] or []),
        "closest_references": [
            {
                "publication_number": ref["publication_number"],
                "rationale": ref["rationale"],
            }
            for ref in (row["closest_references"] or [])
        ],
        "uncovered_elements": list(row["uncovered_elements"] or []),
        "query_variants": list(row["query_variants"] or []),
    }

    audit.log_step(
        stage="stage5_synthesize",
        step_name="gemini_4_carbon_synthesis",
        engine="BigQuery AI.GENERATE",
        model_name=config.stage5_model,
        bq_job_id=job.job_id,
        bq_bytes_processed=int(job.total_bytes_processed or 0),
        bq_bytes_billed=bq_billed,
        bq_cost_usd=bq_cost,
        prompt_tokens=prompt_toks,
        output_tokens=out_toks,
        llm_cost_usd=llm_cost,
        docs_in=len(top_rows),
        docs_out=len(synthesis["closest_references"]),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
        query_or_prompt_text=prompt[:12000],
        decision_summary={
            "themes_count": len(synthesis["themes"]),
            "query_variants_proposed": synthesis["query_variants"],
        },
    )
    return synthesis
