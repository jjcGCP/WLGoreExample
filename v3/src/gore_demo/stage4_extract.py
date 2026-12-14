"""Stage 4: Pinpoint claim/paragraph passage chunking + Gemini Flash element extraction."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from google.cloud import bigquery

from gore_demo.audit import AuditLogger
from gore_demo.config import (
    DemoConfig,
    estimate_bq_cost_usd,
    estimate_llm_cost_usd,
    estimate_ranking_cost_usd,
)
from gore_demo.models import SearchBrief, TechnicalElement
from gore_demo.sql_templates import build_brief_rank_query_text

_CLAIM_SPLIT_RE = re.compile(r"(?m)(?=^\s*\d{1,3}[\.\)]\s+)")
_PARA_MARKER_RE = re.compile(r"(?m)(?=\[\d{4}\])")


def chunk_patent_passages(
    claims_text: str,
    description_text: str,
    max_chunk_chars: int = 1200,
) -> list[dict[str, str]]:
    """Split claims and description into pinpoint-labeled passages."""
    passages: list[dict[str, str]] = []
    if claims_text:
        raw_claims = [c.strip() for c in _CLAIM_SPLIT_RE.split(claims_text) if c.strip()]
        for idx, chunk in enumerate(raw_claims[:60], start=1):
            m = re.match(r"^(\d{1,3})[\.\)]", chunk)
            label = f"Claim {m.group(1)}" if m else f"Claim #{idx}"
            passages.append({"location": label, "text": chunk[:max_chunk_chars]})

    if description_text:
        if _PARA_MARKER_RE.search(description_text):
            raw_paras = [p.strip() for p in _PARA_MARKER_RE.split(description_text) if p.strip()]
        else:
            raw_paras = [p.strip() for p in re.split(r"\n{2,}", description_text) if len(p.strip()) >= 40]
        for idx, para in enumerate(raw_paras[:250], start=1):
            m = re.match(r"^\[(\d{4})\]", para)
            label = f"Desc [{m.group(1)}]" if m else f"Desc Para {idx}"
            passages.append({"location": label, "text": para[:max_chunk_chars]})
    return passages


def score_all_passages_keyword(
    elements: list[TechnicalElement],
    title: str,
    abstract: str,
    claims_text: str,
    description_text: str,
) -> list[dict[str, Any]]:
    """Deterministically score every claim and description passage per technical element."""
    if not elements:
        raise ValueError("elements cannot be empty")
    passages = chunk_patent_passages(claims_text, description_text)
    if abstract:
        passages.insert(0, {"location": "Abstract", "text": abstract[:1500]})
    if title:
        passages.insert(0, {"location": "Title", "text": title[:400]})

    compiled: list[tuple[int, re.Pattern[str]]] = []
    for el in elements:
        terms = list(dict.fromkeys([*el.distinctive_keywords, *el.synonyms]))
        pat = re.compile(
            "(?:" + "|".join(re.escape(t.lower()) for t in terms if t.strip()) + ")",
            re.IGNORECASE,
        )
        compiled.append((el.id, pat))

    scored: list[dict[str, Any]] = []
    for idx, p in enumerate(passages):
        text = p["text"]
        matched_ids: list[int] = []
        hit_count = 0
        for el_id, pat in compiled:
            hits = pat.findall(text)
            if hits:
                matched_ids.append(el_id)
                hit_count += len(hits)
        is_claim = p["location"].startswith("Claim")
        score = (len(matched_ids) * 3.0) + min(hit_count, 8) * 0.5 + (1.5 if is_claim else 0.0)
        scored.append({
            "location": p["location"],
            "text": text,
            "matched_elements": matched_ids,
            "score": round(score, 3),
            "order": idx,
        })

    scored.sort(key=lambda item: (-item["score"], item["order"]))
    for rank, item in enumerate(scored, start=1):
        item["kw_rank"] = rank
    return scored


def _pack_passages_within_budget(
    ordered_passages: list[dict[str, Any]],
    max_passages: int,
    max_total_chars: int,
) -> list[dict[str, Any]]:
    """Select top passages respecting explicit count and total character bounds."""
    if max_passages <= 0:
        raise ValueError("max_passages must be positive")
    if max_total_chars <= 0:
        raise ValueError("max_total_chars must be positive")
    selected: list[dict[str, Any]] = []
    char_budget = 0
    for item in ordered_passages:
        if len(selected) >= max_passages:
            break
        if char_budget + len(item["text"]) > max_total_chars and selected:
            continue
        selected.append(item)
        char_budget += len(item["text"])
    return selected


def retrieve_top_passages(
    elements: list[TechnicalElement],
    title: str,
    abstract: str,
    claims_text: str,
    description_text: str,
    max_passages: int = 10,
    max_total_chars: int = 11000,
) -> list[dict[str, Any]]:
    """Deterministically rank claim and description passages per technical element."""
    scored = score_all_passages_keyword(
        elements, title, abstract, claims_text, description_text
    )
    return _pack_passages_within_budget(scored, max_passages, max_total_chars)


def fuse_keyword_and_ai_rank_passages(
    scored_passages: list[dict[str, Any]],
    ai_scores_by_loc: dict[str, float],
    max_passages: int = 10,
    max_total_chars: int = 11000,
    rrf_k: float = 20.0,
) -> list[dict[str, Any]]:
    """Fuse deterministic keyword ranks with BigQuery AI.RANK scores via RRF."""
    if max_passages <= 0:
        raise ValueError("max_passages must be positive")
    if max_total_chars <= 0:
        raise ValueError("max_total_chars must be positive")
    if not scored_passages:
        return []

    enriched = [
        {
            **item,
            "kw_rank": int(item.get("kw_rank", idx)),
            "ai_score": float(ai_scores_by_loc.get(item["location"], -1.0)),
        }
        for idx, item in enumerate(scored_passages, start=1)
    ]
    ai_ordered = sorted(enriched, key=lambda x: (-x["ai_score"], x["order"]))
    ai_rank_by_loc = {item["location"]: r for r, item in enumerate(ai_ordered, start=1)}

    for item in enriched:
        ai_r = ai_rank_by_loc[item["location"]]
        item["ai_rank"] = ai_r
        item["hybrid_score"] = round(
            (1.0 / (rrf_k + item["kw_rank"])) + (1.0 / (rrf_k + ai_r)), 6
        )

    enriched.sort(key=lambda x: (-x["hybrid_score"], x["order"]))
    return _pack_passages_within_budget(enriched, max_passages, max_total_chars)


def _select_candidate_chunks_for_ai_rank(
    scored_passages: list[dict[str, Any]],
    max_chunks_per_doc: int = 40,
) -> list[dict[str, Any]]:
    """Bound per-patent passages sent to AI.RANK while keeping claims and early description."""
    if len(scored_passages) <= max_chunks_per_doc:
        return scored_passages
    chosen: dict[str, dict[str, Any]] = {}
    for item in scored_passages[: max_chunks_per_doc // 2]:
        chosen[item["location"]] = item
    for item in sorted(scored_passages, key=lambda x: x["order"]):
        if len(chosen) >= max_chunks_per_doc:
            break
        chosen.setdefault(item["location"], item)
    return list(chosen.values())


def _run_stage4_passage_ai_rank(
    *,
    client: bigquery.Client,
    config: DemoConfig,
    brief: SearchBrief,
    run_id: str,
    chunk_rows: list[dict[str, str]],
    audit: AuditLogger,
) -> dict[tuple[str, str], float]:
    """Load bounded candidate passages and score them in one BigQuery AI.RANK query."""
    if not chunk_rows:
        return {}
    t0 = time.monotonic()
    raw_chunks_fq = config.stage_table(run_id, "stage4_raw_chunks")
    raw_chunks_id = f"{config.project_id}.{config.dataset_id}.run_{run_id}_stage4_raw_chunks"
    load_job = client.load_table_from_json(
        chunk_rows,
        raw_chunks_id,
        job_config=bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            autodetect=True,
        ),
        location=config.location,
    )
    load_job.result(timeout=config.bq_query_timeout_sec)

    rank_query = build_brief_rank_query_text(brief)
    rank_sql = f"""
SELECT
  publication_number,
  passage_location,
  score AS ai_score
FROM AI.RANK(
  (
    SELECT
      publication_number,
      passage_location,
      COALESCE(NULLIF(TRIM(passage_text), ''), passage_location) AS passage_text
    FROM {raw_chunks_fq}
  ),
  'passage_text',
  @rank_query
)
"""
    rank_job = client.query(
        rank_sql,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("rank_query", "STRING", rank_query)],
            labels={config.job_label_key: config.job_label_value},
        ),
        location=config.location,
    )
    ranked_rows = list(rank_job.result(timeout=max(config.bq_query_timeout_sec, 300)))
    bq_billed = int(rank_job.total_bytes_billed or 0)
    rank_cost = estimate_ranking_cost_usd(
        len(chunk_rows), config.ranking_price_per_1k_queries, config.ranking_docs_per_query
    )
    audit.log_step(
        stage="stage4_extract",
        step_name="hybrid_ai_rank_passages",
        engine="BigQuery AI.RANK",
        model_name=config.ranking_model,
        bq_job_id=rank_job.job_id,
        bq_bytes_processed=int(rank_job.total_bytes_processed or 0),
        bq_bytes_billed=bq_billed,
        bq_cost_usd=estimate_bq_cost_usd(bq_billed, config.bq_price_per_tib),
        llm_cost_usd=rank_cost,
        docs_in=len(chunk_rows),
        docs_out=len(ranked_rows),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
        query_or_prompt_text=rank_query,
        decision_summary={"passages_ranked": len(chunk_rows)},
    )
    return {
        (str(r["publication_number"]), str(r["passage_location"])): float(r["ai_score"])
        for r in ranked_rows
    }


def build_stage4_rubric(brief: SearchBrief) -> str:
    """Build strict extraction instructions for Stage 4 Gemini Flash."""
    lines = [
        "You are a senior patent analyst building a verified element-mapping matrix.",
        f"Topic: {brief.title}",
        "Technical Elements:",
    ]
    for el in brief.technical_elements:
        lines.append(f"- Element {el.id} ({el.name}): {el.description}")
    lines.extend([
        "Rules:",
        "1. Rely ONLY on the numbered passages provided below. Never invent text or claim numbers.",
        "2. Set overall_verdict to 'relevant' (strong prior art covering key elements), 'background', or 'off_topic'.",
        "3. For EVERY technical element, emit an entry in element_matrix with:",
        "   - element_id (INT64)",
        "   - status: EXACTLY 'explicit', 'open_to_interpretation', or 'absent'",
        "   - pinpoint_location: the exact bracketed tag from the passage (e.g. 'Claim 1' or 'Desc [0042]') or 'NONE'",
        "   - verbatim_quote: an EXACT contiguous substring (8-30 words) copied verbatim from that passage, or '' if absent.",
        "--- RETRIEVED PASSAGES ---",
    ])
    return "\n".join(lines) + "\n"


def run_stage4_extraction(
    *,
    client: bigquery.Client,
    config: DemoConfig,
    brief: SearchBrief,
    run_id: str,
    stage3_table: str,
    audit: AuditLogger,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve pinpoint passages for Stage 3 survivors + audit sample and run Gemini Flash."""
    t0 = time.monotonic()
    desc_table = config.fq_table(config.descriptions_table)

    # Fetch Stage 3 survivor pub numbers first so BigQuery prunes clustered descriptions
    pubs_sql = f"SELECT publication_number FROM {stage3_table}"
    stage3_pubs = [
        str(r["publication_number"])
        for r in client.query(
            pubs_sql,
            job_config=bigquery.QueryJobConfig(
                labels={config.job_label_key: config.job_label_value}
            ),
            location=config.location,
        ).result(timeout=config.bq_query_timeout_sec)
    ]
    if not stage3_pubs:
        return config.stage_table(run_id, "stage4"), []

    fetch_sql = f"""
SELECT
  s.publication_number,
  s.title,
  s.abstract,
  s.en_claims,
  s.is_seed,
  s.is_miss_rate_audit,
  s.rrf_score,
  IFNULL(d.en_description, '') AS en_description
FROM {stage3_table} AS s
LEFT JOIN (
  SELECT publication_number, en_description
  FROM {desc_table}
  WHERE publication_number IN UNNEST(@stage3_pubs)
) AS d
  ON s.publication_number = d.publication_number
ORDER BY s.is_seed DESC, s.is_miss_rate_audit ASC, s.rrf_score DESC, s.publication_number ASC
"""
    fetch_job = client.query(
        fetch_sql,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ArrayQueryParameter("stage3_pubs", "STRING", stage3_pubs)
            ],
            labels={config.job_label_key: config.job_label_value},
        ),
        location=config.location,
    )
    rows = list(fetch_job.result(timeout=config.bq_query_timeout_sec))
    fetch_bytes_proc = int(fetch_job.total_bytes_processed or 0)
    fetch_bytes_billed = int(fetch_job.total_bytes_billed or 0)
    fetch_cost = estimate_bq_cost_usd(fetch_bytes_billed, config.bq_price_per_tib)

    scored_by_pub: dict[str, list[dict[str, Any]]] = {}
    ai_chunk_payload: list[dict[str, str]] = []
    use_ai_rank = brief.funnel_targets.enable_stage4_ai_rank_passages

    for row in rows:
        pub = str(row["publication_number"])
        scored = score_all_passages_keyword(
            elements=brief.technical_elements,
            title=row["title"] or "",
            abstract=row["abstract"] or "",
            claims_text=row["en_claims"] or "",
            description_text=row["en_description"] or "",
        )
        scored_by_pub[pub] = scored
        if use_ai_rank:
            for item in _select_candidate_chunks_for_ai_rank(scored):
                ai_chunk_payload.append({
                    "publication_number": pub,
                    "passage_location": item["location"],
                    "passage_text": item["text"],
                })

    ai_score_map: dict[tuple[str, str], float] = {}
    if use_ai_rank and ai_chunk_payload:
        ai_score_map = _run_stage4_passage_ai_rank(
            client=client,
            config=config,
            brief=brief,
            run_id=run_id,
            chunk_rows=ai_chunk_payload,
            audit=audit,
        )

    passage_rows: list[dict[str, Any]] = []
    for row in rows:
        pub = str(row["publication_number"])
        scored = scored_by_pub[pub]
        if use_ai_rank and ai_score_map:
            per_doc_scores = {
                loc: sc for (p, loc), sc in ai_score_map.items() if p == pub
            }
            passages = fuse_keyword_and_ai_rank_passages(scored, per_doc_scores)
        else:
            passages = _pack_passages_within_budget(scored, max_passages=10, max_total_chars=11000)
        formatted = "\n\n".join(f"[{p['location']}] {p['text']}" for p in passages)
        passage_rows.append({
            "publication_number": pub,
            "is_seed": bool(row["is_seed"]),
            "is_miss_rate_audit": bool(row["is_miss_rate_audit"]),
            "rrf_score": float(row["rrf_score"]),
            "passage_count": len(passages),
            "passage_pack": formatted,
        })

    audit.log_step(
        stage="stage4_extract",
        step_name="retrieve_pinpoint_passages",
        engine=(
            "BigQuery Join + Hybrid Keyword/AI.RANK Passage Chunker"
            if use_ai_rank
            else "BigQuery Join + Deterministic Passage Chunker"
        ),
        bq_job_id=fetch_job.job_id,
        bq_bytes_processed=fetch_bytes_proc,
        bq_bytes_billed=fetch_bytes_billed,
        bq_cost_usd=fetch_cost,
        docs_in=len(rows),
        docs_out=len(passage_rows),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
        query_or_prompt_text=fetch_sql.strip(),
        decision_summary={
            "avg_passages_per_doc": round(
                sum(r["passage_count"] for r in passage_rows) / max(1, len(passage_rows)), 2
            ),
            "miss_rate_audit_docs": sum(1 for r in passage_rows if r["is_miss_rate_audit"]),
            "hybrid_ai_rank_enabled": use_ai_rank,
        },
    )

    passages_table_fq = config.stage_table(run_id, "stage4_passages")
    passages_table_id = f"{config.project_id}.{config.dataset_id}.run_{run_id}_stage4_passages"
    load_job = client.load_table_from_json(
        passage_rows,
        passages_table_id,
        job_config=bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            autodetect=True,
        ),
        location=config.location,
    )
    load_job.result(timeout=config.bq_query_timeout_sec)

    t1 = time.monotonic()
    stage4_table_fq = config.stage_table(run_id, "stage4")
    rubric = build_stage4_rubric(brief)
    endpoint = config.stage4_model

    extract_sql = f"""CREATE OR REPLACE TABLE {stage4_table_fq} AS
WITH extracted AS (
  SELECT
    p.publication_number,
    p.is_seed,
    p.is_miss_rate_audit,
    p.rrf_score,
    p.passage_count,
    AI.GENERATE(
      CONCAT(@stage4_rubric, 'Publication: ', p.publication_number, '\\n', p.passage_pack),
      endpoint => '{endpoint}',
      model_params => JSON '{{"generation_config": {{"temperature": 0, "max_output_tokens": 4096, "thinking_config": {{"thinking_level": "LOW"}}}}}}',
      output_schema => 'overall_verdict STRING, element_matrix ARRAY<STRUCT<element_id INT64, status STRING, pinpoint_location STRING, verbatim_quote STRING>>, technical_summary STRING'
    ) AS gen
  FROM {passages_table_fq} AS p
)
SELECT
  publication_number,
  is_seed,
  is_miss_rate_audit,
  rrf_score,
  passage_count,
  CASE
    WHEN LOWER(TRIM(IFNULL(gen.overall_verdict, ''))) IN ('relevant', 'background', 'off_topic')
      THEN LOWER(TRIM(gen.overall_verdict))
    ELSE 'background'
  END AS stage4_verdict,
  TO_JSON(gen.element_matrix) AS element_matrix_json,
  ARRAY(
    SELECT m.pinpoint_location
    FROM UNNEST(gen.element_matrix) m
    WHERE m.pinpoint_location IS NOT NULL AND m.pinpoint_location != '' AND UPPER(m.pinpoint_location) != 'NONE'
  ) AS pinpoint_locations,
  ARRAY(
    SELECT m.verbatim_quote
    FROM UNNEST(gen.element_matrix) m
    WHERE m.verbatim_quote IS NOT NULL AND TRIM(m.verbatim_quote) != ''
  ) AS supporting_snippets,
  (SELECT COUNTIF(LOWER(m.status) = 'explicit') FROM UNNEST(gen.element_matrix) m) AS explicit_element_count,
  IFNULL(gen.technical_summary, '') AS technical_summary,
  IFNULL(gen.status, '') AS stage4_status,
  COALESCE(INT64(gen.full_response.usage_metadata.prompt_token_count), 0) AS stage4_prompt_tokens,
  COALESCE(INT64(gen.full_response.usage_metadata.candidates_token_count), 0)
    + COALESCE(INT64(gen.full_response.usage_metadata.thoughts_token_count), 0) AS stage4_output_tokens
FROM extracted
"""
    extract_job = client.query(
        extract_sql,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("stage4_rubric", "STRING", rubric)],
            labels={config.job_label_key: config.job_label_value},
        ),
        location=config.location,
    )
    extract_job.result(timeout=max(config.bq_query_timeout_sec, 600))

    read_sql = f"""
SELECT
  publication_number,
  is_seed,
  is_miss_rate_audit,
  rrf_score,
  stage4_verdict,
  TO_JSON_STRING(element_matrix_json) AS element_matrix_str,
  pinpoint_locations,
  supporting_snippets,
  explicit_element_count,
  technical_summary,
  stage4_prompt_tokens,
  stage4_output_tokens
FROM {stage4_table_fq}
ORDER BY
  is_miss_rate_audit ASC,
  is_seed DESC,
  IF(stage4_verdict = 'relevant', 2, IF(stage4_verdict = 'background', 1, 0)) DESC,
  explicit_element_count DESC,
  rrf_score DESC,
  publication_number ASC
"""
    out_rows = [
        dict(r)
        for r in client.query(
            read_sql,
            job_config=bigquery.QueryJobConfig(
                labels={config.job_label_key: config.job_label_value}
            ),
            location=config.location,
        ).result(timeout=config.bq_query_timeout_sec)
    ]
    for r in out_rows:
        r["element_matrix"] = json.loads(r["element_matrix_str"] or "[]")

    prompt_toks = sum(int(r["stage4_prompt_tokens"]) for r in out_rows)
    out_toks = sum(int(r["stage4_output_tokens"]) for r in out_rows)
    llm_cost = estimate_llm_cost_usd(config.stage4_model, prompt_toks, out_toks)
    bq_billed = int(extract_job.total_bytes_billed or 0)
    bq_cost = estimate_bq_cost_usd(bq_billed, config.bq_price_per_tib)

    relevant_non_audit = sum(
        1 for r in out_rows if not r["is_miss_rate_audit"] and r["stage4_verdict"] == "relevant"
    )
    audit_rows = [r for r in out_rows if r["is_miss_rate_audit"]]
    audit_missed = sum(1 for r in audit_rows if r["stage4_verdict"] == "relevant")

    audit.log_step(
        stage="stage4_extract",
        step_name="gemini_4_hydrogen_element_matrix",
        engine="BigQuery AI.GENERATE",
        model_name=config.stage4_model,
        bq_job_id=extract_job.job_id,
        bq_bytes_processed=int(extract_job.total_bytes_processed or 0),
        bq_bytes_billed=bq_billed,
        bq_cost_usd=bq_cost,
        prompt_tokens=prompt_toks,
        output_tokens=out_toks,
        llm_cost_usd=llm_cost,
        docs_in=len(passage_rows),
        docs_out=relevant_non_audit,
        elapsed_ms=int((time.monotonic() - t1) * 1000),
        query_or_prompt_text=rubric,
        decision_summary={
            "relevant_docs": relevant_non_audit,
            "miss_rate_audit_total": len(audit_rows),
            "miss_rate_audit_relevant": audit_missed,
        },
    )
    return stage4_table_fq, out_rows
