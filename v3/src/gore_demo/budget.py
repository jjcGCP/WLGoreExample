"""Pre-run BigQuery dry-run scanner, token estimator, and hard budget gate."""

from __future__ import annotations

from typing import Any

from google.cloud import bigquery

from gore_demo.config import (
    DemoConfig,
    estimate_bq_cost_usd,
    estimate_llm_cost_usd,
    estimate_ranking_cost_usd,
)
from gore_demo.models import EstimateResponse, SearchBrief, StageEstimate


class BudgetExceededError(RuntimeError):
    """Raised when estimated or actual spend exceeds the configured budget cap."""


def dry_run_query_bytes(
    client: bigquery.Client,
    sql: str,
    query_parameters: list[Any],
    config: DemoConfig,
) -> int:
    """Execute a zero-cost BigQuery dry run and return exact bytes to process."""
    if not sql or not sql.strip():
        raise ValueError("SQL query must be non-empty")
    job_config = bigquery.QueryJobConfig(
        dry_run=True,
        use_query_cache=False,
        query_parameters=query_parameters,
        labels={config.job_label_key: config.job_label_value},
    )
    job = client.query(sql, job_config=job_config, location=config.location)
    return int(job.total_bytes_processed or 0)


def estimate_funnel_run(
    brief: SearchBrief,
    max_budget_usd: float,
    stage1_dry_run_bytes: int,
    config: DemoConfig,
    use_batch_stage3_preview: bool = False,
) -> EstimateResponse:
    """Compute a transparent, stage-by-stage cost estimate before execution."""
    if max_budget_usd <= 0:
        raise ValueError("max_budget_usd must be positive")
    if stage1_dry_run_bytes < 0:
        raise ValueError("stage1_dry_run_bytes cannot be negative")

    targets = brief.funnel_targets
    s1_docs = targets.stage1_max_docs
    s2_docs = targets.stage2_top_k
    s25_enabled = targets.enable_stage2_5_ai_rank
    s3_input_docs = targets.effective_stage2_5_top_k if s25_enabled else s2_docs
    s3_survivors = targets.stage3_max_survivors + targets.stage3_reject_audit_cap
    s4_docs = targets.stage4_top_k

    # Stage 1: BQ SQL retrieval (verified dry-run bytes)
    s1_bq_cost = estimate_bq_cost_usd(stage1_dry_run_bytes, config.bq_price_per_tib)

    # Stage 2: Per-element embeddings on Stage 1 working set (~450 tokens/doc)
    s2_emb_tokens = (s1_docs * 450) + (len(brief.technical_elements) * 120)
    s2_llm_cost = estimate_llm_cost_usd(config.stage2_embedding_model, s2_emb_tokens, 0)
    s2_bq_bytes = s1_docs * 6000
    s2_bq_cost = estimate_bq_cost_usd(s2_bq_bytes, config.bq_price_per_tib)

    # Stage 2.5: BigQuery AI.RANK semantic reranking over Stage 2 candidates
    s25_bq_bytes = max(10 * 1024 * 1024, s2_docs * 10_000)
    s25_bq_cost = estimate_bq_cost_usd(s25_bq_bytes, config.bq_price_per_tib)
    s25_rank_cost = estimate_ranking_cost_usd(
        s2_docs, config.ranking_price_per_1k_queries, config.ranking_docs_per_query
    )

    # Stage 3: Gemini Flash-Lite screening over Stage 2.5 (or Stage 2) survivors (~1,350 in / 180 out)
    s3_in = s3_input_docs * 1350
    s3_out = s3_input_docs * 180
    s3_discount = 0.5 if use_batch_stage3_preview else 1.0
    s3_llm_cost = round(
        estimate_llm_cost_usd(config.stage3_model, s3_in, s3_out) * s3_discount, 6
    )

    # Stage 4: Clustered IN UNNEST description join (~10 GiB) + optional AI.RANK passage fusion + Gemini 4 Hydrogen
    s4_in = s3_survivors * 2200
    s4_out = s3_survivors * 900
    s4_rank_cost = (
        estimate_ranking_cost_usd(
            s3_survivors * 25,
            config.ranking_price_per_1k_queries,
            config.ranking_docs_per_query,
        )
        if targets.enable_stage4_ai_rank_passages
        else 0.0
    )
    s4_llm_cost = round(
        estimate_llm_cost_usd(config.stage4_model, s4_in, s4_out) + s4_rank_cost, 6
    )
    s4_bq_bytes = 10 * 1024**3
    s4_bq_cost = estimate_bq_cost_usd(s4_bq_bytes, config.bq_price_per_tib)

    # Stage 5: Gemini 4 Carbon synthesis over Stage 4 top-K matrix (~1,200 in/doc, ~3K out incl. thinking)
    s5_in = (s4_docs * 1200) + 1500
    s5_out = 3500
    s5_llm_cost = estimate_llm_cost_usd(config.stage5_model, s5_in, s5_out)

    # Stage 6: Zero-LLM deterministic verifier
    s6_bq_bytes = 150 * 1024 * 1024
    s6_bq_cost = estimate_bq_cost_usd(s6_bq_bytes, config.bq_price_per_tib)

    stages = [
        StageEstimate(
            stage="stage1_retrieve",
            engine="BigQuery SQL (multi-route recall + US-first family dedup)",
            bq_bytes_estimated=stage1_dry_run_bytes,
            bq_cost_usd=s1_bq_cost,
            total_cost_usd=s1_bq_cost,
        ),
        StageEstimate(
            stage="stage2_rank_filter",
            engine="BigQuery SQL + AI.GENERATE_EMBEDDING + RRF",
            model_name=config.stage2_embedding_model,
            bq_bytes_estimated=s2_bq_bytes,
            bq_cost_usd=s2_bq_cost,
            estimated_prompt_tokens=s2_emb_tokens,
            llm_cost_usd=s2_llm_cost,
            total_cost_usd=round(s2_bq_cost + s2_llm_cost, 6),
        ),
    ]
    if s25_enabled:
        stages.append(
            StageEstimate(
                stage="stage2_5_ai_rank",
                engine="BigQuery AI.RANK + Adaptive RRF Fusion",
                model_name=config.ranking_model,
                bq_bytes_estimated=s25_bq_bytes,
                bq_cost_usd=s25_bq_cost,
                llm_cost_usd=s25_rank_cost,
                total_cost_usd=round(s25_bq_cost + s25_rank_cost, 6),
            )
        )
    stages.extend([
        StageEstimate(
            stage="stage3_screen",
            engine="Vertex Batch (50% off)" if use_batch_stage3_preview else "BigQuery AI.GENERATE",
            model_name=config.stage3_model,
            estimated_prompt_tokens=s3_in,
            estimated_output_tokens=s3_out,
            llm_cost_usd=s3_llm_cost,
            total_cost_usd=s3_llm_cost,
        ),
        StageEstimate(
            stage="stage4_extract",
            engine=(
                "Hybrid Keyword+AI.RANK Passages + BigQuery AI.GENERATE"
                if targets.enable_stage4_ai_rank_passages
                else "Passage Retrieval + BigQuery AI.GENERATE"
            ),
            model_name=config.stage4_model,
            bq_bytes_estimated=s4_bq_bytes,
            bq_cost_usd=s4_bq_cost,
            estimated_prompt_tokens=s4_in,
            estimated_output_tokens=s4_out,
            llm_cost_usd=s4_llm_cost,
            total_cost_usd=round(s4_bq_cost + s4_llm_cost, 6),
        ),
        StageEstimate(
            stage="stage5_synthesize",
            engine="BigQuery AI.GENERATE",
            model_name=config.stage5_model,
            estimated_prompt_tokens=s5_in,
            estimated_output_tokens=s5_out,
            llm_cost_usd=s5_llm_cost,
            total_cost_usd=s5_llm_cost,
        ),
        StageEstimate(
            stage="stage6_verify",
            engine="Deterministic SQL + Python Verifier (zero LLM)",
            bq_bytes_estimated=s6_bq_bytes,
            bq_cost_usd=s6_bq_cost,
            total_cost_usd=s6_bq_cost,
        ),
    ])

    total_bq_bytes = sum(s.bq_bytes_estimated for s in stages)
    total_bq_cost = round(sum(s.bq_cost_usd for s in stages), 6)
    total_llm_cost = round(sum(s.llm_cost_usd for s in stages), 6)
    total_cost = round(total_bq_cost + total_llm_cost, 4)

    return EstimateResponse(
        brief_id=brief.brief_id,
        brief_sha256=brief.canonical_sha256(),
        max_budget_usd=max_budget_usd,
        within_budget=total_cost <= max_budget_usd,
        total_bq_bytes_estimated=total_bq_bytes,
        total_bq_cost_usd=total_bq_cost,
        total_llm_cost_usd=total_llm_cost,
        total_estimated_cost_usd=total_cost,
        stages=stages,
    )


def enforce_budget_gate(spent_usd: float, projected_next_usd: float, cap_usd: float, stage: str) -> None:
    """Fail closed if cumulative spend plus projected stage cost exceeds cap."""
    if cap_usd <= 0:
        raise ValueError("Budget cap must be positive")
    if spent_usd < 0 or projected_next_usd < 0:
        raise ValueError("Cost figures cannot be negative")
    if spent_usd + projected_next_usd > cap_usd:
        raise BudgetExceededError(
            f"Budget cap ${cap_usd:.2f} would be exceeded before {stage}: "
            f"spent=${spent_usd:.4f}, projected=${projected_next_usd:.4f}"
        )
