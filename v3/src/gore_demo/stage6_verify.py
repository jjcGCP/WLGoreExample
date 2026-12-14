"""Stage 6: Zero-LLM deterministic verification of citations, metadata, and quotes."""

from __future__ import annotations

import re
import time
from typing import Any

from google.cloud import bigquery

from gore_demo.audit import AuditLogger
from gore_demo.config import DemoConfig, estimate_bq_cost_usd
from gore_demo.models import VerificationItem

_WS_PUNCT_RE = re.compile(r"[^a-z0-9]+")


def normalize_for_match(text: str) -> str:
    """Normalize text to lowercase alphanumeric single-spaced tokens for quote verification."""
    return _WS_PUNCT_RE.sub(" ", (text or "").lower()).strip()


def verify_quote_in_corpus(quote: str, source_corpus_norm: str) -> bool:
    """Return True if a normalized quote (or its >=6-token core) exists verbatim in source."""
    q_norm = normalize_for_match(quote)
    if not q_norm or len(q_norm) < 10:
        return True  # Ignore empty/trivial fragments
    if q_norm in source_corpus_norm:
        return True
    tokens = q_norm.split()
    if len(tokens) >= 8:
        # Handle minor ellipsis or trailing punctuation drift by checking two 6-token windows
        head = " ".join(tokens[:6])
        tail = " ".join(tokens[-6:])
        return head in source_corpus_norm and tail in source_corpus_norm
    return False


def verify_record_against_source(
    cited: dict[str, Any],
    source: dict[str, Any] | None,
) -> VerificationItem:
    """Deterministically verify one cited patent's metadata and quoted passages."""
    pub = str(cited.get("publication_number") or "")
    if not pub:
        raise ValueError("cited record missing publication_number")
    if source is None:
        return VerificationItem(
            publication_number=pub,
            status="NOT_FOUND",
            title_match=False,
            priority_year_match=False,
            quotes_checked=0,
            quotes_verified=0,
            details={"reason": "publication_number not found in BigQuery sample"},
        )

    src_titles = {
        normalize_for_match(source.get("en_title") or ""),
        normalize_for_match(source.get("research_title") or ""),
    } - {""}
    cited_title = normalize_for_match(cited.get("title") or "")
    title_match = (not cited_title) or (cited_title in src_titles)

    src_year = int(source.get("priority_year") or 0)
    cited_year = int(cited.get("priority_year") or 0)
    year_match = (cited_year == 0) or (src_year == cited_year)

    full_corpus_norm = normalize_for_match(
        " ".join([
            source.get("en_title") or "",
            source.get("research_title") or "",
            source.get("en_abstract") or "",
            source.get("research_abstract") or "",
            source.get("en_claims") or "",
            source.get("en_description") or "",
        ])
    )

    quotes: list[str] = []
    if cited.get("stage3_quote"):
        quotes.append(str(cited["stage3_quote"]))
    for q in cited.get("supporting_snippets") or []:
        if q:
            quotes.append(str(q))

    checked = 0
    verified = 0
    failed: list[str] = []
    for q in quotes:
        if len(normalize_for_match(q)) < 10:
            continue
        checked += 1
        if verify_quote_in_corpus(q, full_corpus_norm):
            verified += 1
        else:
            failed.append(q[:180])

    if not (title_match and year_match):
        status = "METADATA_MISMATCH"
    elif failed:
        status = "QUOTE_MISMATCH"
    else:
        status = "VERIFIED"

    return VerificationItem(
        publication_number=pub,
        status=status,
        title_match=title_match,
        priority_year_match=year_match,
        quotes_checked=checked,
        quotes_verified=verified,
        failed_quotes=failed,
        details={
            "source_priority_year": src_year,
            "source_assignees": list(source.get("assignees") or []),
        },
    )


def run_stage6_verification(
    *,
    client: bigquery.Client,
    config: DemoConfig,
    cited_records: list[dict[str, Any]],
    audit: AuditLogger,
) -> dict[str, VerificationItem]:
    """Verify all cited patents from Stages 3-5 against ground-truth BigQuery records."""
    t0 = time.monotonic()
    pubs = sorted({str(r["publication_number"]) for r in cited_records if r.get("publication_number")})
    if not pubs:
        return {}

    core = config.fq_table(config.core_table)
    research = config.fq_table(config.research_table)
    desc = config.fq_table(config.descriptions_table)

    sql = f"""
SELECT
  c.publication_number,
  c.en_title,
  c.en_abstract,
  c.en_claims,
  c.priority_year,
  c.assignees,
  r.title AS research_title,
  r.abstract AS research_abstract,
  IFNULL(d.en_description, '') AS en_description
FROM {core} AS c
LEFT JOIN {research} AS r ON c.publication_number = r.publication_number
LEFT JOIN {desc} AS d ON c.publication_number = d.publication_number
WHERE c.publication_number IN UNNEST(@pubs)
"""
    job = client.query(
        sql,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ArrayQueryParameter("pubs", "STRING", pubs)],
            labels={config.job_label_key: config.job_label_value},
        ),
        location=config.location,
    )
    source_map = {
        str(r["publication_number"]): dict(r)
        for r in job.result(timeout=config.bq_query_timeout_sec)
    }

    results: dict[str, VerificationItem] = {}
    for rec in cited_records:
        pub = str(rec["publication_number"])
        results[pub] = verify_record_against_source(rec, source_map.get(pub))

    counts = {
        "VERIFIED": sum(1 for v in results.values() if v.status == "VERIFIED"),
        "QUOTE_MISMATCH": sum(1 for v in results.values() if v.status == "QUOTE_MISMATCH"),
        "METADATA_MISMATCH": sum(1 for v in results.values() if v.status == "METADATA_MISMATCH"),
        "NOT_FOUND": sum(1 for v in results.values() if v.status == "NOT_FOUND"),
    }
    bq_billed = int(job.total_bytes_billed or 0)
    bq_cost = estimate_bq_cost_usd(bq_billed, config.bq_price_per_tib)

    audit.log_step(
        stage="stage6_verify",
        step_name="deterministic_source_verification",
        engine="Deterministic SQL + Python (zero LLM)",
        bq_job_id=job.job_id,
        bq_bytes_processed=int(job.total_bytes_processed or 0),
        bq_bytes_billed=bq_billed,
        bq_cost_usd=bq_cost,
        docs_in=len(pubs),
        docs_out=counts["VERIFIED"],
        elapsed_ms=int((time.monotonic() - t0) * 1000),
        query_or_prompt_text=sql.strip(),
        decision_summary=counts,
    )
    return results
