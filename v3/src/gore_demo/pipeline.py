"""End-to-end 6-stage W. L. Gore patent funnel orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import secrets
import time
from typing import Any

from google.cloud import bigquery

from gore_demo.audit import AuditLogger
from gore_demo.budget import (
    dry_run_query_bytes,
    enforce_budget_gate,
    estimate_funnel_run,
)
from gore_demo.config import (
    DemoConfig,
    estimate_bq_cost_usd,
    estimate_llm_cost_usd,
    estimate_ranking_cost_usd,
    validate_run_id,
)
from gore_demo.models import EstimateResponse, SearchBrief
from gore_demo.sql_templates import (
    build_brief_rank_query_text,
    build_stage1_query,
    build_stage2_5_ai_rank_query,
    build_stage2_embed_docs_query,
    build_stage2_embed_elements_query,
    build_stage2_rank_query,
    build_stage3_rubric,
    build_stage3_screen_query,
    build_stage3_select_query,
)
from gore_demo.stage4_extract import run_stage4_extraction
from gore_demo.stage5_synthesize import run_stage5_synthesis
from gore_demo.stage6_verify import run_stage6_verification


def _run_bq(
    client: bigquery.Client,
    sql: str,
    params: list[Any],
    config: DemoConfig,
    timeout_sec: int | None = None,
) -> tuple[bigquery.QueryJob, list[dict[str, Any]]]:
    """Execute a parameterized BigQuery query with mandatory resource attribution label."""
    job_config = bigquery.QueryJobConfig(
        query_parameters=params,
        labels={config.job_label_key: config.job_label_value},
    )
    job = client.query(sql, job_config=job_config, location=config.location)
    rows = [dict(r) for r in job.result(timeout=timeout_sec or config.bq_query_timeout_sec)]
    return job, rows


def _table_count_and_hash(
    client: bigquery.Client, config: DemoConfig, fq_table: str
) -> tuple[int, str, list[str]]:
    """Return exact row count, deterministic repeatability SHA-256, and surviving seeds."""
    sql = f"""
SELECT
  publication_number,
  is_seed
FROM {fq_table}
ORDER BY publication_number ASC
"""
    _, rows = _run_bq(client, sql, [], config)
    pubs = [str(r["publication_number"]) for r in rows]
    seeds = [str(r["publication_number"]) for r in rows if r.get("is_seed")]
    digest = hashlib.sha256("\n".join(pubs).encode("utf-8")).hexdigest()
    return len(pubs), digest, seeds


def _sum_embedding_tokens(
    client: bigquery.Client, config: DemoConfig, emb_table: str
) -> int:
    """Read exact token counts from AI.GENERATE_EMBEDDING statistics JSON (v1 & v2)."""
    sql = f"""
SELECT
  COALESCE(
    SUM(
      COALESCE(
        INT64(statistics.prompt_token_count),
        INT64(statistics.token_count),
        0
      )
    ),
    0
  ) AS total_tokens
FROM {emb_table}
"""
    _, rows = _run_bq(client, sql, [], config)
    return int(rows[0]["total_tokens"] or 0) if rows else 0


class PatentFunnelOrchestrator:
    """Deterministic workflow orchestrator for Stages 1-6 over WL_Gore."""

    def __init__(
        self,
        config: DemoConfig | None = None,
        client: bigquery.Client | None = None,
    ) -> None:
        self.config = config or DemoConfig()
        self.client = client or bigquery.Client(
            project=self.config.project_id, location=self.config.location
        )

    def estimate_run(
        self,
        brief: SearchBrief,
        max_budget_usd: float = 20.0,
        use_batch_stage3_preview: bool = False,
    ) -> EstimateResponse:
        """Run a zero-cost BigQuery dry run for Stage 1 and estimate full funnel cost."""
        stage1_sql, stage1_params = build_stage1_query(brief, self.config, dest_table=None)
        s1_bytes = dry_run_query_bytes(self.client, stage1_sql, stage1_params, self.config)
        return estimate_funnel_run(
            brief=brief,
            max_budget_usd=max_budget_usd,
            stage1_dry_run_bytes=s1_bytes,
            config=self.config,
            use_batch_stage3_preview=use_batch_stage3_preview,
        )

    def execute_run(
        self,
        brief: SearchBrief,
        max_budget_usd: float = 20.0,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute Stages 1-6 with pre-stage budget gates, audit logging, and verification."""
        t_start = time.monotonic()
        rid = validate_run_id(run_id) if run_id else secrets.token_hex(6)
        audit = AuditLogger(self.client, self.config, rid)

        estimate = self.estimate_run(brief, max_budget_usd=max_budget_usd)
        stage_est = {s.stage: s for s in estimate.stages}
        enforce_budget_gate(0.0, estimate.total_estimated_cost_usd, max_budget_usd, "pre_run_gate")

        stage_counts: dict[str, Any] = {}
        repeatability: dict[str, str] = {}
        recall_by_stage: dict[str, list[str]] = {"expected_seeds": list(brief.seed_patents)}

        try:
            # --- Stage 1: Multi-Route SQL Recall + US-First Family Deduplication ---
            t1 = time.monotonic()
            s1_table = self.config.stage_table(rid, "stage1")
            s1_sql, s1_params = build_stage1_query(brief, self.config, dest_table=s1_table)
            s1_job, _ = _run_bq(self.client, s1_sql, s1_params, self.config, timeout_sec=300)
            s1_count, s1_hash, s1_seeds = _table_count_and_hash(self.client, self.config, s1_table)
            if s1_count == 0:
                raise ValueError(
                    "Stage 1 retrieved 0 candidate patents; broaden keywords, CPCs, or date range."
                )
            s1_billed = int(s1_job.total_bytes_billed or 0)
            s1_cost = estimate_bq_cost_usd(s1_billed, self.config.bq_price_per_tib)
            stage_counts["stage1_retrieve"] = s1_count
            repeatability["stage1_sha256"] = s1_hash
            recall_by_stage["stage1"] = s1_seeds

            audit.log_step(
                stage="stage1_retrieve",
                step_name="multi_route_recall_family_dedup",
                engine="BigQuery SQL (zero LLM)",
                bq_job_id=s1_job.job_id,
                bq_bytes_processed=int(s1_job.total_bytes_processed or 0),
                bq_bytes_billed=s1_billed,
                bq_cost_usd=s1_cost,
                docs_in=34730459,
                docs_out=s1_count,
                elapsed_ms=int((time.monotonic() - t1) * 1000),
                query_or_prompt_text=s1_sql.strip(),
                decision_summary={
                    "repeatability_sha256": s1_hash,
                    "seeds_retained": s1_seeds,
                    "seed_recall": round(len(s1_seeds) / len(brief.seed_patents), 4)
                    if brief.seed_patents
                    else None,
                },
            )

            # --- Stage 2: Per-Element Embeddings + Fielded Proximity + RRF ---
            enforce_budget_gate(
                audit.total_cost_usd,
                stage_est["stage2_rank_filter"].total_cost_usd,
                max_budget_usd,
                "stage2",
            )
            t2a = time.monotonic()
            elem_emb_table = self.config.stage_table(rid, "elem_emb")
            doc_emb_table = self.config.stage_table(rid, "stage1_emb")
            ee_sql, ee_params = build_stage2_embed_elements_query(
                brief, self.config, elem_emb_table
            )
            ee_job, _ = _run_bq(self.client, ee_sql, ee_params, self.config, timeout_sec=180)
            de_sql, de_params = build_stage2_embed_docs_query(
                self.config, s1_table, doc_emb_table
            )
            de_job, _ = _run_bq(self.client, de_sql, de_params, self.config, timeout_sec=600)
            emb_tokens = _sum_embedding_tokens(
                self.client, self.config, elem_emb_table
            ) + _sum_embedding_tokens(self.client, self.config, doc_emb_table)
            emb_cost = estimate_llm_cost_usd(self.config.stage2_embedding_model, emb_tokens, 0)
            emb_bq_billed = int(ee_job.total_bytes_billed or 0) + int(
                de_job.total_bytes_billed or 0
            )
            audit.log_step(
                stage="stage2_rank_filter",
                step_name="per_element_and_working_set_embeddings",
                engine="BigQuery AI.GENERATE_EMBEDDING",
                model_name=self.config.stage2_embedding_model,
                bq_job_id=de_job.job_id,
                bq_bytes_processed=int(de_job.total_bytes_processed or 0),
                bq_bytes_billed=emb_bq_billed,
                bq_cost_usd=estimate_bq_cost_usd(emb_bq_billed, self.config.bq_price_per_tib),
                prompt_tokens=emb_tokens,
                llm_cost_usd=emb_cost,
                docs_in=s1_count,
                docs_out=s1_count,
                elapsed_ms=int((time.monotonic() - t2a) * 1000),
                query_or_prompt_text=de_sql.strip(),
                decision_summary={"elements_embedded": len(brief.technical_elements), "dims": 768},
            )

            t2b = time.monotonic()
            s2_table = self.config.stage_table(rid, "stage2")
            s2_sql, s2_params = build_stage2_rank_query(
                brief, s1_table, doc_emb_table, elem_emb_table, s2_table
            )
            s2_job, _ = _run_bq(self.client, s2_sql, s2_params, self.config, timeout_sec=300)
            s2_count, s2_hash, s2_seeds = _table_count_and_hash(self.client, self.config, s2_table)
            s2_billed = int(s2_job.total_bytes_billed or 0)
            stage_counts["stage2_rank_filter"] = s2_count
            repeatability["stage2_sha256"] = s2_hash
            recall_by_stage["stage2"] = s2_seeds

            audit.log_step(
                stage="stage2_rank_filter",
                step_name="hybrid_lexical_proximity_rrf",
                engine="BigQuery SQL (zero LLM)",
                bq_job_id=s2_job.job_id,
                bq_bytes_processed=int(s2_job.total_bytes_processed or 0),
                bq_bytes_billed=s2_billed,
                bq_cost_usd=estimate_bq_cost_usd(s2_billed, self.config.bq_price_per_tib),
                docs_in=s1_count,
                docs_out=s2_count,
                elapsed_ms=int((time.monotonic() - t2b) * 1000),
                query_or_prompt_text=s2_sql.strip(),
                decision_summary={
                    "repeatability_sha256": s2_hash,
                    "seeds_retained": s2_seeds,
                    "seed_recall": round(len(s2_seeds) / len(brief.seed_patents), 4)
                    if brief.seed_patents
                    else None,
                },
            )

            # --- Stage 2.5: BigQuery AI.RANK Cross-Encoder Reranking + Adaptive Fusion ---
            stage3_input_table = s2_table
            stage3_input_count = s2_count
            if brief.funnel_targets.enable_stage2_5_ai_rank:
                enforce_budget_gate(
                    audit.total_cost_usd,
                    stage_est["stage2_5_ai_rank"].total_cost_usd,
                    max_budget_usd,
                    "stage2_5_ai_rank",
                )
                t25 = time.monotonic()
                s25_table = self.config.stage_table(rid, "stage2_5")
                s25_sql, s25_params = build_stage2_5_ai_rank_query(brief, s2_table, s25_table)
                s25_job, _ = _run_bq(self.client, s25_sql, s25_params, self.config, timeout_sec=300)
                s25_count, s25_hash, s25_seeds = _table_count_and_hash(
                    self.client, self.config, s25_table
                )
                s25_billed = int(s25_job.total_bytes_billed or 0)
                s25_rank_cost = estimate_ranking_cost_usd(
                    s2_count,
                    self.config.ranking_price_per_1k_queries,
                    self.config.ranking_docs_per_query,
                )
                stage_counts["stage2_5_ai_rank"] = s25_count
                repeatability["stage2_5_sha256"] = s25_hash
                recall_by_stage["stage2_5"] = s25_seeds
                stage3_input_table = s25_table
                stage3_input_count = s25_count

                audit.log_step(
                    stage="stage2_5_ai_rank",
                    step_name="semantic_cross_encoder_rerank",
                    engine="BigQuery AI.RANK",
                    model_name=self.config.ranking_model,
                    bq_job_id=s25_job.job_id,
                    bq_bytes_processed=int(s25_job.total_bytes_processed or 0),
                    bq_bytes_billed=s25_billed,
                    bq_cost_usd=estimate_bq_cost_usd(s25_billed, self.config.bq_price_per_tib),
                    llm_cost_usd=s25_rank_cost,
                    docs_in=s2_count,
                    docs_out=s25_count,
                    elapsed_ms=int((time.monotonic() - t25) * 1000),
                    query_or_prompt_text=build_brief_rank_query_text(brief),
                    decision_summary={
                        "repeatability_sha256": s25_hash,
                        "seeds_retained": s25_seeds,
                        "fusion_mode": "seeded_equal" if brief.seed_patents else "zero_seed_ai_dominant",
                        "stage2_5_top_k": brief.funnel_targets.effective_stage2_5_top_k,
                    },
                )

            # --- Stage 3: Gemini Flash-Lite Screening + Reject Audit Sample ---
            enforce_budget_gate(
                audit.total_cost_usd,
                stage_est["stage3_screen"].total_cost_usd,
                max_budget_usd,
                "stage3",
            )
            t3 = time.monotonic()
            s3_raw_table = self.config.stage_table(rid, "stage3_raw")
            s3_table = self.config.stage_table(rid, "stage3")
            s3_sql, s3_params = build_stage3_screen_query(
                brief, self.config, stage3_input_table, s3_raw_table
            )
            s3_job, _ = _run_bq(self.client, s3_sql, s3_params, self.config, timeout_sec=900)
            s3_sel_sql, s3_sel_params = build_stage3_select_query(
                brief, rid, s3_raw_table, s3_table
            )
            s3_sel_job, _ = _run_bq(
                self.client, s3_sel_sql, s3_sel_params, self.config, timeout_sec=180
            )

            _, s3_stats = _run_bq(
                self.client,
                f"""
                SELECT
                  COUNT(*) AS total_screened,
                  COUNTIF(stage3_verdict = 'relevant') AS relevant_cnt,
                  COUNTIF(stage3_verdict = 'background') AS background_cnt,
                  COUNTIF(stage3_verdict = 'off_topic') AS off_topic_cnt,
                  COALESCE(SUM(stage3_prompt_tokens), 0) AS prompt_tokens,
                  COALESCE(SUM(stage3_output_tokens), 0) AS output_tokens
                FROM {s3_raw_table}
                """,
                [],
                self.config,
            )
            st3 = s3_stats[0]
            s3_count, _, s3_seeds = _table_count_and_hash(self.client, self.config, s3_table)
            s3_ptok = int(st3["prompt_tokens"])
            s3_otok = int(st3["output_tokens"])
            s3_llm_cost = estimate_llm_cost_usd(self.config.stage3_model, s3_ptok, s3_otok)
            s3_bq_billed = int(s3_job.total_bytes_billed or 0) + int(
                s3_sel_job.total_bytes_billed or 0
            )
            stage_counts["stage3_screen"] = s3_count
            recall_by_stage["stage3"] = s3_seeds

            audit.log_step(
                stage="stage3_screen",
                step_name="gemini_flash_lite_screening",
                engine="BigQuery AI.GENERATE",
                model_name=self.config.stage3_model,
                bq_job_id=s3_job.job_id,
                bq_bytes_processed=int(s3_job.total_bytes_processed or 0),
                bq_bytes_billed=s3_bq_billed,
                bq_cost_usd=estimate_bq_cost_usd(s3_bq_billed, self.config.bq_price_per_tib),
                prompt_tokens=s3_ptok,
                output_tokens=s3_otok,
                llm_cost_usd=s3_llm_cost,
                docs_in=stage3_input_count,
                docs_out=s3_count,
                elapsed_ms=int((time.monotonic() - t3) * 1000),
                query_or_prompt_text=build_stage3_rubric(brief),
                decision_summary={
                    "relevant": int(st3["relevant_cnt"]),
                    "background": int(st3["background_cnt"]),
                    "off_topic": int(st3["off_topic_cnt"]),
                    "seeds_retained": s3_seeds,
                    "batch_50pct_equivalent_usd": round(s3_llm_cost * 0.5, 4),
                },
            )

            # --- Stage 4: Pinpoint Passage Retrieval + Gemini Flash Extraction ---
            enforce_budget_gate(
                audit.total_cost_usd,
                stage_est["stage4_extract"].total_cost_usd,
                max_budget_usd,
                "stage4",
            )
            s4_table, stage4_rows = run_stage4_extraction(
                client=self.client,
                config=self.config,
                brief=brief,
                run_id=rid,
                stage3_table=s3_table,
                audit=audit,
            )
            non_audit_s4 = [r for r in stage4_rows if not r["is_miss_rate_audit"]]
            audit_s4 = [r for r in stage4_rows if r["is_miss_rate_audit"]]
            s4_relevant = [r for r in non_audit_s4 if r["stage4_verdict"] == "relevant"]
            s4_top_pubs = [r["publication_number"] for r in non_audit_s4[: brief.funnel_targets.stage4_top_k]]
            s4_seeds = [r["publication_number"] for r in non_audit_s4 if r["is_seed"]]
            stage_counts["stage4_extract"] = len(non_audit_s4)
            stage_counts["stage4_relevant"] = len(s4_relevant)
            stage_counts["stage5_synthesis_input"] = len(s4_top_pubs)
            recall_by_stage["stage4"] = s4_seeds

            miss_rate_relevant = sum(1 for r in audit_s4 if r["stage4_verdict"] == "relevant")
            miss_rate_summary = {
                "rejects_audited": len(audit_s4),
                "reclassified_relevant": miss_rate_relevant,
                "miss_rate": round(miss_rate_relevant / len(audit_s4), 4) if audit_s4 else 0.0,
                "stage4_precision_on_concept": round(
                    len(s4_relevant) / max(1, len(non_audit_s4)), 4
                ),
            }

            # --- Stage 5: Gemini Pro Synthesis ---
            enforce_budget_gate(
                audit.total_cost_usd,
                stage_est["stage5_synthesize"].total_cost_usd,
                max_budget_usd,
                "stage5",
            )
            synthesis = run_stage5_synthesis(
                client=self.client,
                config=self.config,
                brief=brief,
                stage4_rows=stage4_rows,
                audit=audit,
            )

            # --- Stage 6: Zero-LLM Deterministic Verification + Evidence Persistence ---
            evidence_rows = self._assemble_and_verify_evidence(
                rid=rid,
                s3_raw_table=s3_raw_table,
                s4_table=s4_table,
                audit=audit,
            )
            verified_cnt = sum(
                1 for r in evidence_rows if r["verification_status"] == "VERIFIED"
            )
            stage_counts["stage6_verified"] = verified_cnt

            total_elapsed_ms = int((time.monotonic() - t_start) * 1000)
            recall_summary = {
                "expected_seeds": brief.seed_patents,
                "by_stage": recall_by_stage,
                "repeatability": repeatability,
            }
            self._persist_run_registry(
                rid=rid,
                status="COMPLETED",
                brief=brief,
                max_budget_usd=max_budget_usd,
                estimate=estimate,
                audit=audit,
                total_elapsed_ms=total_elapsed_ms,
                stage_counts=stage_counts,
                recall_summary=recall_summary,
                miss_rate_summary=miss_rate_summary,
                synthesis=synthesis,
                error_message=None,
            )
            return self.get_run_summary(rid)

        except Exception as exc:
            self._persist_run_registry(
                rid=rid,
                status="FAILED",
                brief=brief,
                max_budget_usd=max_budget_usd,
                estimate=estimate,
                audit=audit,
                total_elapsed_ms=int((time.monotonic() - t_start) * 1000),
                stage_counts=stage_counts,
                recall_summary={"by_stage": recall_by_stage, "repeatability": repeatability},
                miss_rate_summary={},
                synthesis={},
                error_message=str(exc)[:1000],
            )
            raise

    def _assemble_and_verify_evidence(
        self,
        *,
        rid: str,
        s3_raw_table: str,
        s4_table: str,
        audit: AuditLogger,
    ) -> list[dict[str, Any]]:
        """Merge Stage 2-4 outputs, run Stage 6 verification on cited rows, persist to BQ."""
        merge_sql = f"""
SELECT
  s3.publication_number,
  s3.family_id,
  s3.family_size,
  s3.country_code,
  s3.title,
  s3.assignees,
  s3.priority_year,
  s3.pub_year,
  s3.google_patents_url,
  s3.is_seed,
  CASE
    WHEN s4.publication_number IS NOT NULL THEN 4
    ELSE 3
  END AS stage_reached,
  s3.retrieval_routes,
  s3.lexical_score,
  s3.semantic_score,
  TO_JSON_STRING(s3.element_scores_json) AS element_scores_str,
  s3.rrf_score,
  s3.stage2_snippets,
  s3.stage3_verdict,
  s3.stage3_elements,
  s3.stage3_quote,
  s3.stage3_confidence,
  COALESCE(s4.is_miss_rate_audit, FALSE) AS is_miss_rate_audit,
  s4.stage4_verdict,
  TO_JSON_STRING(s4.element_matrix_json) AS element_matrix_str,
  IFNULL(s4.pinpoint_locations, CAST([] AS ARRAY<STRING>)) AS pinpoint_locations,
  IFNULL(s4.supporting_snippets, CAST([] AS ARRAY<STRING>)) AS supporting_snippets
FROM {s3_raw_table} AS s3
LEFT JOIN {s4_table} AS s4
  ON s3.publication_number = s4.publication_number
ORDER BY stage_reached DESC, s3.is_seed DESC, s3.rrf_score DESC, s3.publication_number ASC
"""
        _, merged = _run_bq(self.client, merge_sql, [], self.config)
        to_verify = [r for r in merged if r["stage_reached"] >= 4 or r["is_seed"]]
        ver_map = run_stage6_verification(
            client=self.client,
            config=self.config,
            cited_records=to_verify,
            audit=audit,
        )

        persist_rows: list[dict[str, Any]] = []
        for r in merged:
            pub = str(r["publication_number"])
            ver = ver_map.get(pub)
            persist_rows.append({
                "run_id": rid,
                "publication_number": pub,
                "family_id": r["family_id"],
                "family_size": int(r["family_size"] or 1),
                "country_code": r["country_code"],
                "title": r["title"],
                "assignees": list(r["assignees"] or []),
                "priority_year": int(r["priority_year"] or 0),
                "pub_year": int(r["pub_year"] or 0),
                "google_patents_url": r["google_patents_url"]
                or f"https://patents.google.com/patent/{pub.replace('-', '')}/en",
                "is_seed": bool(r["is_seed"]),
                "stage_reached": 6 if ver is not None else int(r["stage_reached"]),
                "retrieval_routes": list(r["retrieval_routes"] or []),
                "lexical_score": float(r["lexical_score"] or 0.0),
                "semantic_score": float(r["semantic_score"] or 0.0),
                "element_scores_json": json.loads(r["element_scores_str"] or "[]"),
                "rrf_score": float(r["rrf_score"] or 0.0),
                "stage2_snippets": list(r["stage2_snippets"] or []),
                "stage3_verdict": r["stage3_verdict"],
                "stage3_elements": [int(x) for x in (r["stage3_elements"] or [])],
                "stage3_quote": r["stage3_quote"],
                "stage3_confidence": float(r["stage3_confidence"] or 0.0),
                "is_miss_rate_audit": bool(r["is_miss_rate_audit"]),
                "stage4_verdict": r["stage4_verdict"],
                "element_matrix_json": json.loads(r["element_matrix_str"] or "[]"),
                "pinpoint_locations": list(r["pinpoint_locations"] or []),
                "supporting_snippets": list(r["supporting_snippets"] or []),
                "verification_status": ver.status if ver else "UNCHECKED_STAGE3",
                "verification_details_json": ver.model_dump(mode="json") if ver else {},
            })

        table_id = f"{self.config.project_id}.{self.config.dataset_id}.{self.config.evidence_table}"
        load_job = self.client.load_table_from_json(
            persist_rows,
            table_id,
            job_config=bigquery.LoadJobConfig(
                source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
                write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
            ),
            location=self.config.location,
        )
        load_job.result(timeout=self.config.bq_query_timeout_sec)
        return persist_rows

    def _persist_run_registry(
        self,
        *,
        rid: str,
        status: str,
        brief: SearchBrief,
        max_budget_usd: float,
        estimate: EstimateResponse,
        audit: AuditLogger,
        total_elapsed_ms: int,
        stage_counts: dict[str, Any],
        recall_summary: dict[str, Any],
        miss_rate_summary: dict[str, Any],
        synthesis: dict[str, Any],
        error_message: str | None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        row = {
            "run_id": rid,
            "created_at": now_iso,
            "updated_at": now_iso,
            "status": status,
            "brief_name": brief.brief_id,
            "brief_sha256": brief.canonical_sha256(),
            "brief_json": brief.model_dump(mode="json"),
            "max_budget_usd": max_budget_usd,
            "estimated_cost_usd": estimate.total_estimated_cost_usd,
            "actual_cost_usd": audit.total_cost_usd,
            "total_elapsed_ms": total_elapsed_ms,
            "total_bq_bytes_billed": audit.total_bq_bytes_billed,
            "stage_counts_json": stage_counts,
            "recall_summary_json": recall_summary,
            "miss_rate_summary_json": miss_rate_summary,
            "synthesis_json": synthesis,
            "error_message": error_message,
        }
        table_id = f"{self.config.project_id}.{self.config.dataset_id}.{self.config.registry_table}"
        job = self.client.load_table_from_json(
            [row],
            table_id,
            job_config=bigquery.LoadJobConfig(
                source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
                write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
            ),
            location=self.config.location,
        )
        job.result(timeout=self.config.bq_query_timeout_sec)

    def get_run_summary(self, run_id: str) -> dict[str, Any]:
        """Load persisted funnel summary, metrics, synthesis, and stage audit rollups."""
        rid = validate_run_id(run_id)
        reg = self.config.fq_table(self.config.registry_table)
        aud = self.config.fq_table(self.config.audit_table)
        _, reg_rows = _run_bq(
            self.client,
            f"""
            SELECT
              run_id,
              CAST(created_at AS STRING) AS created_at,
              status,
              brief_name,
              brief_sha256,
              max_budget_usd,
              estimated_cost_usd,
              actual_cost_usd,
              total_elapsed_ms,
              total_bq_bytes_billed,
              TO_JSON_STRING(stage_counts_json) AS stage_counts_str,
              TO_JSON_STRING(recall_summary_json) AS recall_summary_str,
              TO_JSON_STRING(miss_rate_summary_json) AS miss_rate_summary_str,
              TO_JSON_STRING(synthesis_json) AS synthesis_str,
              error_message
            FROM {reg}
            WHERE run_id = @run_id
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            [bigquery.ScalarQueryParameter("run_id", "STRING", rid)],
            self.config,
        )
        if not reg_rows:
            raise KeyError(f"Run {rid} not found")
        row = reg_rows[0]
        _, aud_rows = _run_bq(
            self.client,
            f"""
            SELECT
              seq_num, stage, step_name, engine, model_name, bq_job_id,
              bq_bytes_processed, bq_bytes_billed, bq_cost_usd,
              prompt_tokens, output_tokens, llm_cost_usd,
              docs_in, docs_out, elapsed_ms,
              TO_JSON_STRING(decision_summary_json) AS decision_summary_str
            FROM {aud}
            WHERE run_id = @run_id
            ORDER BY seq_num ASC
            """,
            [bigquery.ScalarQueryParameter("run_id", "STRING", rid)],
            self.config,
        )
        return {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "status": row["status"],
            "brief_name": row["brief_name"],
            "brief_sha256": row["brief_sha256"],
            "max_budget_usd": row["max_budget_usd"],
            "estimated_cost_usd": row["estimated_cost_usd"],
            "actual_cost_usd": row["actual_cost_usd"],
            "total_elapsed_ms": row["total_elapsed_ms"],
            "total_bq_bytes_billed": row["total_bq_bytes_billed"],
            "stage_counts": json.loads(row["stage_counts_str"] or "{}"),
            "recall_summary": json.loads(row["recall_summary_str"] or "{}"),
            "miss_rate_summary": json.loads(row["miss_rate_summary_str"] or "{}"),
            "synthesis": json.loads(row["synthesis_str"] or "{}"),
            "error_message": row["error_message"],
            "audit_steps": [
                {
                    **a,
                    "decision_summary": json.loads(a.pop("decision_summary_str") or "{}"),
                }
                for a in aud_rows
            ],
        }

    def get_evidence_rows(
        self, run_id: str, limit: int = 3000, min_stage: int = 3
    ) -> list[dict[str, Any]]:
        """Query filterable evidence rows for a completed run."""
        rid = validate_run_id(run_id)
        bounded_limit = max(1, min(int(limit), 5000))
        ev = self.config.fq_table(self.config.evidence_table)
        _, rows = _run_bq(
            self.client,
            f"""
            SELECT
              publication_number, family_id, family_size, country_code, title,
              assignees, priority_year, pub_year, google_patents_url, is_seed,
              stage_reached, retrieval_routes, lexical_score, semantic_score,
              TO_JSON_STRING(element_scores_json) AS element_scores_str,
              rrf_score, stage2_snippets, stage3_verdict, stage3_elements,
              stage3_quote, stage3_confidence, is_miss_rate_audit,
              stage4_verdict, TO_JSON_STRING(element_matrix_json) AS element_matrix_str,
              pinpoint_locations, supporting_snippets, verification_status,
              TO_JSON_STRING(verification_details_json) AS verification_details_str
            FROM {ev}
            WHERE run_id = @run_id AND stage_reached >= @min_stage
            ORDER BY stage_reached DESC, is_seed DESC, rrf_score DESC, publication_number ASC
            LIMIT @lim
            """,
            [
                bigquery.ScalarQueryParameter("run_id", "STRING", rid),
                bigquery.ScalarQueryParameter("min_stage", "INT64", int(min_stage)),
                bigquery.ScalarQueryParameter("lim", "INT64", bounded_limit),
            ],
            self.config,
        )
        for r in rows:
            r["element_scores"] = json.loads(r.pop("element_scores_str") or "[]")
            r["element_matrix"] = json.loads(r.pop("element_matrix_str") or "[]")
            r["verification_details"] = json.loads(r.pop("verification_details_str") or "{}")
        return rows
