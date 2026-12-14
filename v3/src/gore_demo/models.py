"""Strict Pydantic v2 schemas for briefs, pipeline stages, audit logs, and APIs."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SAFE_TERM_RE = re.compile(r"^[A-Za-z0-9\s\-/\.&]{1,80}$")
_PUB_NUM_RE = re.compile(r"^[A-Z]{2}-[A-Za-z0-9]+-[A-Z0-9]{1,3}$")
_CPC_PREFIX_RE = re.compile(r"^[A-HY][0-9]{2}[A-Z][0-9]{0,4}(?:/[0-9]{0,6})?$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-\d{2}-\d{2}$")


def _slugify_title(title: str) -> str:
    """Create a safe brief_id slug from a brief title when brief_id is omitted."""
    slug = re.sub(r"[^a-z0-9]+", "_", title.strip().lower()).strip("_")
    return slug[:64] if len(slug) >= 2 else "patent_brief"


def _parse_iso_year(date_val: Any, field_name: str) -> int:
    """Extract a validated 4-digit year from an ISO YYYY-MM-DD date string."""
    if not isinstance(date_val, str):
        raise ValueError(f"{field_name} must be an ISO date string YYYY-MM-DD")
    match = _ISO_DATE_RE.fullmatch(date_val.strip())
    if not match:
        raise ValueError(f"Invalid ISO date for {field_name}: {date_val!r}")
    return int(match.group(1))


class TechnicalElement(BaseModel):
    """One numbered technical element from Gore's structured JSON brief."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=1, le=10)
    name: str = Field(min_length=2, max_length=160)
    description: str = Field(min_length=5, max_length=600)
    distinctive_keywords: list[str] = Field(min_length=1, max_length=20)
    synonyms: list[str] = Field(default_factory=list, max_length=20)
    proximity_pairs: list[tuple[str, str]] = Field(default_factory=list, max_length=10)

    @model_validator(mode="before")
    @classmethod
    def _normalize_customer_element(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "feature" in out:
            feat = str(out.pop("feature")).strip()
            out.setdefault("name", feat[:160])
            out.setdefault("description", feat)
        return out

    @field_validator("distinctive_keywords", "synonyms")
    @classmethod
    def _validate_terms(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for term in values:
            val = term.strip()
            if not _SAFE_TERM_RE.fullmatch(val):
                raise ValueError(f"Disallowed characters in search term: {val!r}")
            cleaned.append(val)
        return cleaned

    @field_validator("proximity_pairs")
    @classmethod
    def _validate_pairs(cls, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        cleaned: list[tuple[str, str]] = []
        for left, right in pairs:
            l_val, r_val = left.strip(), right.strip()
            if not (_SAFE_TERM_RE.fullmatch(l_val) and _SAFE_TERM_RE.fullmatch(r_val)):
                raise ValueError(f"Disallowed characters in proximity pair: {(l_val, r_val)!r}")
            cleaned.append((l_val, r_val))
        return cleaned


class SearchParameters(BaseModel):
    """Structured Stage 1 retrieval parameters."""

    model_config = ConfigDict(extra="forbid")

    cpc_prefixes: list[str] = Field(default_factory=list, max_length=25)
    assignees: list[str] = Field(default_factory=list, max_length=30)
    broad_keywords: list[str] = Field(default_factory=list, max_length=30)
    min_pub_year: int = Field(default=2000, ge=1900, le=2035)
    max_pub_year: int = Field(default=2026, ge=1900, le=2035)
    include_forward_citations: bool = True
    include_backward_citations: bool = True
    embedding_seed_top_k: int = Field(default=2500, ge=50, le=10000)

    @model_validator(mode="before")
    @classmethod
    def _normalize_customer_params(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "cpc_codes" in out and "cpc_prefixes" not in out:
            out["cpc_prefixes"] = out.pop("cpc_codes")
        if "broader_keywords" in out and "broad_keywords" not in out:
            out["broad_keywords"] = out.pop("broader_keywords")
        if "citations" in out:
            cits = out.pop("citations")
            if not isinstance(cits, dict):
                raise ValueError("citations must be an object with forward/backward booleans")
            if "forward" in cits:
                out.setdefault("include_forward_citations", bool(cits["forward"]))
            if "backward" in cits:
                out.setdefault("include_backward_citations", bool(cits["backward"]))
        if "date_range" in out:
            dr = out.pop("date_range")
            if not isinstance(dr, dict):
                raise ValueError("date_range must be an object with start/end ISO dates")
            if dr.get("start"):
                out.setdefault("min_pub_year", _parse_iso_year(dr["start"], "date_range.start"))
            if dr.get("end"):
                out.setdefault("max_pub_year", _parse_iso_year(dr["end"], "date_range.end"))
        return out

    @field_validator("cpc_prefixes")
    @classmethod
    def _validate_cpcs(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for code in values:
            val = code.strip().upper()
            if not _CPC_PREFIX_RE.fullmatch(val):
                raise ValueError(f"Invalid CPC prefix: {val!r}")
            cleaned.append(val)
        return cleaned

    @field_validator("assignees", "broad_keywords")
    @classmethod
    def _validate_text_list(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            val = item.strip()
            if not _SAFE_TERM_RE.fullmatch(val):
                raise ValueError(f"Disallowed characters in parameter: {val!r}")
            cleaned.append(val)
        return cleaned

    @model_validator(mode="after")
    def _check_year_bounds(self) -> SearchParameters:
        if self.min_pub_year > self.max_pub_year:
            raise ValueError("min_pub_year cannot exceed max_pub_year")
        return self


class FunnelTargets(BaseModel):
    """Configurable per-stage target volumes (default keeps exact Gore Stage 3-5)."""

    model_config = ConfigDict(extra="forbid")

    stage1_max_docs: int = Field(default=25000, ge=100, le=100000)
    stage2_top_k: int = Field(default=3000, ge=50, le=10000)
    enable_stage2_5_ai_rank: bool = True
    stage2_5_top_k: int | None = Field(default=None, ge=50, le=10000)
    stage3_max_survivors: int = Field(default=300, ge=10, le=1000)
    stage3_reject_audit_rate: float = Field(default=0.05, ge=0.0, le=0.25)
    stage3_reject_audit_cap: int = Field(default=30, ge=0, le=100)
    enable_stage4_ai_rank_passages: bool = True
    stage4_top_k: int = Field(default=50, ge=5, le=200)

    @property
    def effective_stage2_5_top_k(self) -> int:
        """Resolved Stage 2.5 cutoff (defaults to 1500, clamped cleanly to Stage 2/3 bounds)."""
        if self.stage2_5_top_k is not None:
            return self.stage2_5_top_k
        return max(self.stage3_max_survivors, min(1500, self.stage2_top_k))

    @model_validator(mode="after")
    def _check_monotone(self) -> FunnelTargets:
        if self.stage2_top_k > self.stage1_max_docs:
            raise ValueError("stage2_top_k cannot exceed stage1_max_docs")
        if self.stage3_max_survivors > self.stage2_top_k:
            raise ValueError("stage3_max_survivors cannot exceed stage2_top_k")
        if self.stage2_5_top_k is not None:
            if self.stage2_5_top_k > self.stage2_top_k:
                raise ValueError("stage2_5_top_k cannot exceed stage2_top_k")
            if self.stage2_5_top_k < self.stage3_max_survivors:
                raise ValueError("stage2_5_top_k cannot be less than stage3_max_survivors")
        if self.stage4_top_k > self.stage3_max_survivors:
            raise ValueError("stage4_top_k cannot exceed stage3_max_survivors")
        return self


class SearchBrief(BaseModel):
    """Complete structured search brief supplied by the patent analyst."""

    model_config = ConfigDict(extra="forbid")

    brief_id: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=5, max_length=1000)
    technical_elements: list[TechnicalElement] = Field(min_length=1, max_length=8)
    search_parameters: SearchParameters
    seed_patents: list[str] = Field(default_factory=list, max_length=25)
    funnel_targets: FunnelTargets = Field(default_factory=FunnelTargets)

    @model_validator(mode="before")
    @classmethod
    def _normalize_customer_brief(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "summary" in out and "description" not in out:
            out["description"] = out.pop("summary")
        if "elements" in out and "technical_elements" not in out:
            out["technical_elements"] = out.pop("elements")
        if not out.get("brief_id") and isinstance(out.get("title"), str):
            out["brief_id"] = _slugify_title(out["title"])
        return out

    @field_validator("seed_patents")
    @classmethod
    def _validate_seeds(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for pub in values:
            val = pub.strip().upper()
            if not _PUB_NUM_RE.fullmatch(val):
                raise ValueError(f"Invalid patent publication_number: {val!r}")
            cleaned.append(val)
        return cleaned

    @model_validator(mode="after")
    def _validate_unique_element_ids(self) -> SearchBrief:
        ids = [el.id for el in self.technical_elements]
        if len(ids) != len(set(ids)):
            raise ValueError("technical_elements must have unique ids")
        sp = self.search_parameters
        if not (sp.cpc_prefixes or sp.assignees or sp.broad_keywords or self.seed_patents):
            raise ValueError(
                "At least one Stage 1 recall criterion is required "
                "(cpc_prefixes, assignees, broad_keywords, or seed_patents)"
            )
        return self

    def canonical_sha256(self) -> str:
        """Return deterministic SHA-256 digest of the brief for repeatability tracking."""
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class RunRequest(BaseModel):
    """API request payload to estimate or execute a patent funnel run."""

    model_config = ConfigDict(extra="forbid")

    brief: SearchBrief
    max_budget_usd: float = Field(default=20.0, gt=0.0, le=200.0)
    use_batch_stage3_preview: bool = False


class StageEstimate(BaseModel):
    """Pre-run cost and resource estimate for a single pipeline stage."""

    stage: str
    engine: str
    model_name: str | None = None
    bq_bytes_estimated: int = 0
    bq_cost_usd: float = 0.0
    estimated_prompt_tokens: int = 0
    estimated_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    total_cost_usd: float = 0.0


class EstimateResponse(BaseModel):
    """Pre-run dry-run cost and budget-gate check result."""

    brief_id: str
    brief_sha256: str
    max_budget_usd: float
    within_budget: bool
    total_bq_bytes_estimated: int
    total_bq_cost_usd: float
    total_llm_cost_usd: float
    total_estimated_cost_usd: float
    stages: list[StageEstimate]


class VerificationItem(BaseModel):
    """Deterministic Stage 6 verification record for one patent."""

    publication_number: str
    status: Literal["VERIFIED", "QUOTE_MISMATCH", "METADATA_MISMATCH", "NOT_FOUND"]
    title_match: bool
    priority_year_match: bool
    quotes_checked: int
    quotes_verified: int
    failed_quotes: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
