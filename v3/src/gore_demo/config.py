"""Immutable configuration, model rate cards, and path/identifier guards."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re

_BQ_IDENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_RUN_ID_RE = re.compile(r"^[a-f0-9]{8,16}$")


@dataclass(frozen=True)
class ModelRate:
    """Published token/unit cost estimate in USD per 1M tokens."""

    input_per_million: float
    output_per_million: float


def _default_export_dir() -> Path:
    env_dir = os.environ.get("GORE_DEMO_EXPORT_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if os.environ.get("K_SERVICE"):
        return Path("/tmp/gore_exports")
    return Path(__file__).resolve().parents[2] / "exports"


@dataclass(frozen=True)
class DemoConfig:
    """Frozen runtime configuration for the WL_Gore patent funnel demo."""

    # === CHANGE ME: Set GORE_DEMO_PROJECT_ID / GORE_DEMO_DATASET_ID env vars (or edit defaults below) ===
    project_id: str = field(
        default_factory=lambda: os.environ.get("GORE_DEMO_PROJECT_ID", "YOUR_GCP_PROJECT_ID")
    )
    dataset_id: str = field(
        default_factory=lambda: os.environ.get("GORE_DEMO_DATASET_ID", "WL_Gore")
    )
    location: str = field(
        default_factory=lambda: os.environ.get("GORE_DEMO_BQ_LOCATION", "US")
    )
    core_table: str = "patents_sample_core"
    descriptions_table: str = "patents_sample_descriptions"
    research_table: str = "patents_research_sample"
    embeddings_v1_table: str = "patents_research_embeddings_v1"
    embedding_model_name: str = "patent_embedding_model"
    audit_table: str = "audit_log"
    registry_table: str = "run_registry"
    evidence_table: str = "evidence_table"
    stage2_embedding_model: str = "gemini-embedding-2"
    ranking_model: str = "semantic-ranker-default@latest"
    stage3_model: str = "gemini-3.5-flash-lite"
    stage4_model: str = "gemini-4-hydrogen"
    stage5_model: str = "gemini-4-carbon"
    bq_price_per_tib: float = 6.25
    ranking_price_per_1k_queries: float = 1.00
    ranking_docs_per_query: int = 100
    bq_query_timeout_sec: int = 300
    export_dir: Path = field(default_factory=_default_export_dir)
    job_label_key: str = "app"
    job_label_value: str = "patent_funnel"

    def __post_init__(self) -> None:
        validate_bq_identifier(self.project_id, "project_id")
        validate_bq_identifier(self.dataset_id, "dataset_id")
        if self.bq_price_per_tib <= 0:
            raise ValueError("bq_price_per_tib must be positive")
        if self.ranking_price_per_1k_queries <= 0:
            raise ValueError("ranking_price_per_1k_queries must be positive")
        if self.ranking_docs_per_query <= 0:
            raise ValueError("ranking_docs_per_query must be positive")
        if self.bq_query_timeout_sec <= 0:
            raise ValueError("bq_query_timeout_sec must be positive")

    def fq_table(self, table_name: str) -> str:
        """Return a validated fully-qualified BigQuery table reference."""
        validate_bq_identifier(table_name, "table_name")
        return f"`{self.project_id}.{self.dataset_id}.{table_name}`"

    def stage_table(self, run_id: str, suffix: str) -> str:
        """Return a validated run-scoped BigQuery staging table reference."""
        validate_run_id(run_id)
        validate_bq_identifier(suffix, "suffix")
        return self.fq_table(f"run_{run_id}_{suffix}")


MODEL_RATES: dict[str, ModelRate] = {
    # Verified Dec 2026 Vertex AI US non-global (+10% regional over global list) rates
    "gemini-embedding-2": ModelRate(input_per_million=0.20, output_per_million=0.0),
    "gemini-embedding-001": ModelRate(input_per_million=0.15, output_per_million=0.0),
    "text-embedding-005": ModelRate(input_per_million=0.10, output_per_million=0.0),
    "gemini-3.5-flash-lite": ModelRate(input_per_million=0.33, output_per_million=2.75),
    "gemini-3.8-flash": ModelRate(input_per_million=0.825, output_per_million=4.125),
    "gemini-4-hydrogen": ModelRate(input_per_million=1.65, output_per_million=8.25),
    "gemini-4-neon": ModelRate(input_per_million=3.30, output_per_million=16.50),
    "gemini-4-argon": ModelRate(input_per_million=4.40, output_per_million=22.00),
    "gemini-4-carbon": ModelRate(input_per_million=4.40, output_per_million=22.00),
    "gemini-2.5-pro": ModelRate(input_per_million=2.00, output_per_million=12.00),
}


def validate_bq_identifier(value: str, field_name: str) -> str:
    """Validate a BigQuery identifier against a strict allow-list regex."""
    if not isinstance(value, str) or not _BQ_IDENT_RE.fullmatch(value):
        raise ValueError(f"Invalid BigQuery identifier for {field_name}")
    return value


def validate_run_id(run_id: str) -> str:
    """Validate a hex run_id before using it in queries or export paths."""
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError("Invalid run_id: expected 8-16 lowercase hex chars")
    return run_id


def safe_export_path(export_dir: Path, filename: str) -> Path:
    """Resolve an export file path and enforce strict directory containment."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid export filename")
    base = export_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = (base / filename).resolve()
    if not str(target).startswith(str(base) + "/"):
        raise ValueError("Export path escaped target directory")
    return target


def estimate_bq_cost_usd(bytes_processed: int, price_per_tib: float = 6.25) -> float:
    """Convert BigQuery bytes processed into estimated on-demand USD cost."""
    if bytes_processed < 0:
        raise ValueError("bytes_processed cannot be negative")
    return round((bytes_processed / float(1024**4)) * price_per_tib, 6)


def estimate_llm_cost_usd(
    model_name: str, prompt_tokens: int, output_tokens: int
) -> float:
    """Calculate estimated USD spend from verified token counts and rate card."""
    if prompt_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative")
    rate = MODEL_RATES.get(model_name)
    if rate is None:
        raise ValueError(f"Unknown model rate for {model_name}")
    in_cost = (prompt_tokens / 1_000_000.0) * rate.input_per_million
    out_cost = (output_tokens / 1_000_000.0) * rate.output_per_million
    return round(in_cost + out_cost, 6)


def estimate_ranking_cost_usd(
    num_docs: int,
    price_per_1k_queries: float = 1.00,
    docs_per_query: int = 100,
) -> float:
    """Estimate Discovery Engine Ranking API (BigQuery AI.RANK) cost in USD.

    Published rate: $1.00 per 1,000 queries; each block of up to 100 documents
    counts as 1 query.
    """
    if num_docs < 0:
        raise ValueError("num_docs cannot be negative")
    if price_per_1k_queries <= 0:
        raise ValueError("price_per_1k_queries must be positive")
    if docs_per_query <= 0:
        raise ValueError("docs_per_query must be positive")
    if num_docs == 0:
        return 0.0
    queries = math.ceil(num_docs / float(docs_per_query))
    return round((queries / 1000.0) * price_per_1k_queries, 6)
