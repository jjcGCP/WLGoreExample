"""Append-only turn-by-turn audit logger backed by BigQuery WL_Gore.audit_log."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from google.cloud import bigquery

from gore_demo.config import DemoConfig, validate_run_id


class AuditLogger:
    """Persists every SQL query, model invocation, token count, and decision."""

    def __init__(self, client: bigquery.Client, config: DemoConfig, run_id: str) -> None:
        validate_run_id(run_id)
        self._client = client
        self._config = config
        self._run_id = run_id
        self._seq = 0
        self.records: list[dict[str, Any]] = []

    def log_step(
        self,
        *,
        stage: str,
        step_name: str,
        engine: str,
        model_name: str | None = None,
        bq_job_id: str | None = None,
        bq_bytes_processed: int = 0,
        bq_bytes_billed: int = 0,
        bq_cost_usd: float = 0.0,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        llm_cost_usd: float = 0.0,
        docs_in: int = 0,
        docs_out: int = 0,
        elapsed_ms: int = 0,
        query_or_prompt_text: str = "",
        decision_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a single execution turn in memory and append to BigQuery."""
        if not stage or not step_name:
            raise ValueError("stage and step_name are required")
        self._seq += 1
        row = {
            "run_id": self._run_id,
            "seq_num": self._seq,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "step_name": step_name,
            "engine": engine,
            "model_name": model_name,
            "bq_job_id": bq_job_id,
            "bq_bytes_processed": int(bq_bytes_processed),
            "bq_bytes_billed": int(bq_bytes_billed),
            "bq_cost_usd": round(float(bq_cost_usd), 6),
            "prompt_tokens": int(prompt_tokens),
            "output_tokens": int(output_tokens),
            "llm_cost_usd": round(float(llm_cost_usd), 6),
            "docs_in": int(docs_in),
            "docs_out": int(docs_out),
            "elapsed_ms": int(elapsed_ms),
            "query_or_prompt_text": query_or_prompt_text[:20000],
            "decision_summary_json": decision_summary or {},
        }
        self.records.append(row)
        self._append_rows([row])
        return row

    def _append_rows(self, rows: list[dict[str, Any]]) -> None:
        table_id = f"{self._config.project_id}.{self._config.dataset_id}.{self._config.audit_table}"
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        load_job = self._client.load_table_from_json(
            rows,
            table_id,
            job_config=job_config,
            location=self._config.location,
        )
        load_job.result(timeout=self._config.bq_query_timeout_sec)

    @property
    def total_cost_usd(self) -> float:
        return round(
            sum(r["bq_cost_usd"] + r["llm_cost_usd"] for r in self.records), 6
        )

    @property
    def total_bq_bytes_billed(self) -> int:
        return sum(r["bq_bytes_billed"] for r in self.records)
