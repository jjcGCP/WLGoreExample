"""Automated unit, security, and verifier tests for the WL_Gore patent funnel demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from gore_demo.budget import BudgetExceededError, enforce_budget_gate, estimate_funnel_run
from gore_demo.config import (
    MODEL_RATES,
    DemoConfig,
    estimate_ranking_cost_usd,
    safe_export_path,
    validate_bq_identifier,
    validate_run_id,
)
from gore_demo.dashboard import export_evidence_bundle, render_dashboard_html
from gore_demo.mcp_server import create_mcp_server
from gore_demo.models import SearchBrief
from gore_demo.server import create_app
from gore_demo.sql_templates import (
    build_brief_rank_query_text,
    build_element_regexes,
    build_stage1_query,
    build_stage2_5_ai_rank_query,
    build_stage2_rank_query,
    build_stage3_screen_query,
)
from gore_demo.stage4_extract import (
    chunk_patent_passages,
    fuse_keyword_and_ai_rank_passages,
    retrieve_top_passages,
    score_all_passages_keyword,
)
from gore_demo.stage6_verify import verify_record_against_source

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BRIEF_PATH = PROJECT_ROOT / "briefs" / "gore_eptfe_sample_brief.json"
BURRITO_BRIEF_PATH = PROJECT_ROOT / "briefs" / "burrito_breather_brief.json"


def _sample_brief() -> SearchBrief:
    return SearchBrief.model_validate_json(BRIEF_PATH.read_text(encoding="utf-8"))


def test_sample_brief_validates_and_is_deterministic() -> None:
    brief = _sample_brief()
    assert brief.brief_id == "gore_eptfe_vascular_graft_v1"
    assert len(brief.technical_elements) == 4
    assert len(brief.seed_patents) == 4
    assert brief.funnel_targets.stage2_top_k == 3000
    assert brief.funnel_targets.stage3_max_survivors == 300
    assert brief.funnel_targets.stage4_top_k == 50
    assert brief.canonical_sha256() == _sample_brief().canonical_sha256()


def test_input_validation_blocks_sql_injection_and_bad_identifiers() -> None:
    raw = json.loads(BRIEF_PATH.read_text(encoding="utf-8"))
    raw["seed_patents"] = ["US-123'; DROP TABLE patents;--"]
    with pytest.raises(ValidationError):
        SearchBrief.model_validate(raw)

    with pytest.raises(ValueError):
        validate_bq_identifier("bad; DROP TABLE x", "table")
    with pytest.raises(ValueError):
        validate_run_id("../../etc/passwd")


def test_safe_export_path_blocks_traversal(tmp_path: Path) -> None:
    ok = safe_export_path(tmp_path, "run_abcdef12_dashboard.html")
    assert ok.parent == tmp_path.resolve()
    for bad in ["../escape.html", "sub/file.html", "..\\win.html", ""]:
        with pytest.raises(ValueError):
            safe_export_path(tmp_path, bad)


def test_sql_builders_are_fully_parameterized() -> None:
    cfg = DemoConfig()
    assert cfg.stage2_embedding_model == "gemini-embedding-2"
    assert cfg.stage3_model == "gemini-3.5-flash-lite"
    assert cfg.stage4_model == "gemini-4-hydrogen"
    assert cfg.stage5_model == "gemini-4-carbon"
    brief = _sample_brief()
    sql1, params1 = build_stage1_query(brief, cfg, dest_table=cfg.stage_table("abcdef12", "stage1"))
    assert "@seed_patents" in sql1
    assert "@cpc_prefixes" in sql1
    assert "US-11547548-B2" not in sql1  # Must be parameterized, never concatenated
    assert "(?=" not in sql1 and "(?!" not in sql1  # RE2 forbids lookarounds
    assert any(p.name == "seed_patents" for p in params1)

    ids, kws, proxs, texts = build_element_regexes(brief.technical_elements)
    assert len(ids) == len(kws) == len(proxs) == len(texts) == 4
    assert all("(?" not in p or "(?i)" in p or "(?:" in p for p in proxs)

    sql2, params2 = build_stage2_rank_query(
        brief,
        cfg.stage_table("abcdef12", "stage1"),
        cfg.stage_table("abcdef12", "stage1_emb"),
        cfg.stage_table("abcdef12", "elem_emb"),
        cfg.stage_table("abcdef12", "stage2"),
    )
    assert "@elem_ids" in sql2 and "@stage2_top_k" in sql2
    assert any(p.name == "stage2_top_k" for p in params2)

    sql3, params3 = build_stage3_screen_query(
        brief, cfg, cfg.stage_table("abcdef12", "stage2"), cfg.stage_table("abcdef12", "stage3_raw")
    )
    assert "gemini-3.5-flash-lite" in sql3
    assert '"generation_config"' in sql3
    assert "@brief_rubric" in sql3
    assert len(params3) == 1


def test_budget_gate_and_estimator() -> None:
    cfg = DemoConfig()
    brief = _sample_brief()
    est = estimate_funnel_run(brief, max_budget_usd=20.0, stage1_dry_run_bytes=50 * 1024**3, config=cfg)
    assert est.within_budget is True
    assert len(est.stages) == 7
    by_name = {s.stage: s for s in est.stages}
    assert "stage2_5_ai_rank" in by_name
    assert by_name["stage2_5_ai_rank"].llm_cost_usd == pytest.approx(0.03, abs=1e-6)
    assert est.total_estimated_cost_usd > 0

    est_batch = estimate_funnel_run(
        brief,
        max_budget_usd=20.0,
        stage1_dry_run_bytes=50 * 1024**3,
        config=cfg,
        use_batch_stage3_preview=True,
    )
    by_name_batch = {s.stage: s for s in est_batch.stages}
    assert by_name_batch["stage3_screen"].llm_cost_usd < by_name["stage3_screen"].llm_cost_usd

    with pytest.raises(BudgetExceededError):
        enforce_budget_gate(spent_usd=18.5, projected_next_usd=2.0, cap_usd=20.0, stage="stage4")


def test_stage4_passage_chunking_and_pinpoint_ranking() -> None:
    brief = _sample_brief()
    claims = (
        "1. A stented vascular graft comprising an ePTFE tubular member with nodes and fibrils.\n"
        "2. The graft of claim 1 having a self-expanding nitinol stent for endoluminal delivery."
    )
    desc = (
        "[0001] Background of general surgical tools.\n"
        "[0042] The expanded polytetrafluoroethylene microporous membrane comprises nodes and fibrils "
        "coupled to an elastomeric layer to reduce needle puncture fluid leakage in vascular grafts."
    )
    chunks = chunk_patent_passages(claims, desc)
    locations = [c["location"] for c in chunks]
    assert "Claim 1" in locations
    assert "Desc [0042]" in locations

    ranked = retrieve_top_passages(brief.technical_elements, "Stented vascular graft", "", claims, desc)
    assert ranked[0]["location"] in {"Desc [0042]", "Claim 1"}


def test_stage6_verifier_catches_hallucinated_quote_and_bad_metadata() -> None:
    source = {
        "en_title": "Stented vascular graft",
        "research_title": "Stented vascular graft",
        "en_abstract": "A vascular graft incorporating a self-expanding stent and an ePTFE tubular graft.",
        "en_claims": "1. A vascular graft comprising an ePTFE membrane with nodes and fibrils.",
        "en_description": "[0042] The microporous ePTFE layer prevents blood leakage after needle puncture.",
        "priority_year": 2007,
        "assignees": ["GORE & ASS"],
    }
    good = verify_record_against_source(
        {
            "publication_number": "US-11547548-B2",
            "title": "Stented vascular graft",
            "priority_year": 2007,
            "stage3_quote": "vascular graft incorporating a self-expanding stent and an ePTFE tubular graft",
            "supporting_snippets": ["microporous ePTFE layer prevents blood leakage after needle puncture"],
        },
        source,
    )
    assert good.status == "VERIFIED"
    assert good.quotes_checked == 2 and good.quotes_verified == 2

    hallucinated = verify_record_against_source(
        {
            "publication_number": "US-11547548-B2",
            "title": "Stented vascular graft",
            "priority_year": 2007,
            "supporting_snippets": ["titanium graphene quantum coating invented in 2099 for spacecraft"],
        },
        source,
    )
    assert hallucinated.status == "QUOTE_MISMATCH"
    assert len(hallucinated.failed_quotes) == 1

    bad_meta = verify_record_against_source(
        {
            "publication_number": "US-11547548-B2",
            "title": "Completely Fabricated Patent Title",
            "priority_year": 1991,
        },
        source,
    )
    assert bad_meta.status == "METADATA_MISMATCH"

    missing = verify_record_against_source({"publication_number": "US-99999999-B2"}, None)
    assert missing.status == "NOT_FOUND"


def test_dashboard_escapes_xss_and_forbids_innerhtml(tmp_path: Path) -> None:
    summary = {
        "run_id": "abcdef12",
        "status": "COMPLETED",
        "brief_name": "gore_test",
        "actual_cost_usd": 4.25,
        "total_elapsed_ms": 12000,
        "stage_counts": {"stage1_retrieve": 100, "stage2_rank_filter": 50},
        "miss_rate_summary": {"miss_rate": 0.0, "stage4_precision_on_concept": 0.8},
        "synthesis": {"executive_summary": "</script><script>alert(1)</script>"},
        "audit_steps": [],
    }
    evidence = [
        {
            "publication_number": "US-11547548-B2",
            "title": "<img src=x onerror=alert(1)>",
            "assignees": ["GORE & ASS"],
            "priority_year": 2007,
            "stage_reached": 6,
            "is_seed": True,
            "lexical_score": 10.0,
            "semantic_score": 0.88,
            "rrf_score": 0.045,
            "stage3_verdict": "relevant",
            "stage4_verdict": "relevant",
            "verification_status": "VERIFIED",
            "pinpoint_locations": ["Claim 1"],
            "supporting_snippets": ["safe snippet"],
            "google_patents_url": "javascript:alert(1)",
        }
    ]
    html, nonce = render_dashboard_html(summary, evidence)
    assert "innerHTML" not in html
    assert "outerHTML" not in html
    assert 'id="f-audit"' in html
    assert "Reject Audit Only" in html
    assert f"nonce-{nonce}" in html
    assert "</script><script>alert(1)</script>" not in html  # Escaped as \u003c
    assert "https://patents.google.com/" in html  # Safe URL validator active

    paths = export_evidence_bundle(tmp_path, "abcdef12", summary, evidence)
    assert Path(paths["dashboard_html"]).exists()
    assert Path(paths["evidence_csv"]).exists()
    assert Path(paths["bundle_json"]).exists()


class _FakeOrchestrator:
    """In-memory stub for testing FastAPI auth, headers, rate limiting, and MCP tools."""

    def __init__(self, export_dir: Path) -> None:
        self.config = DemoConfig(export_dir=export_dir)
        self.completed_runs: set[str] = {"abcdef12"}

    def estimate_run(
        self, brief: SearchBrief, max_budget_usd: float = 20.0, use_batch_stage3_preview: bool = False
    ) -> Any:
        return estimate_funnel_run(
            brief, max_budget_usd, 1024**3, self.config, use_batch_stage3_preview
        )

    def execute_run(
        self, brief: SearchBrief, max_budget_usd: float = 20.0, run_id: str | None = None
    ) -> dict[str, Any]:
        if max_budget_usd < 0.05:
            raise BudgetExceededError("Cap exceeded")
        rid = run_id or "abcdef12"
        self.completed_runs.add(rid)
        return self.get_run_summary(rid)

    def get_run_summary(self, run_id: str) -> dict[str, Any]:
        if run_id not in self.completed_runs:
            raise KeyError(run_id)
        return {
            "run_id": run_id,
            "status": "COMPLETED",
            "brief_name": "gore_eptfe_vascular_graft_v1",
            "actual_cost_usd": 3.5,
            "total_elapsed_ms": 5000,
            "stage_counts": {"stage1_retrieve": 1000, "stage2_rank_filter": 300},
            "recall_summary": {},
            "miss_rate_summary": {"miss_rate": 0.0, "stage4_precision_on_concept": 0.75},
            "synthesis": {"executive_summary": "OK"},
            "audit_steps": [],
        }

    def get_evidence_rows(
        self, run_id: str, limit: int = 500, min_stage: int = 3
    ) -> list[dict[str, Any]]:
        return [{"publication_number": "US-11547548-B2", "stage_reached": 6, "verification_status": "VERIFIED"}]


def test_fastapi_security_headers_auth_and_rate_limit(tmp_path: Path) -> None:
    token = "test-secure-token-1234567890"
    app = create_app(
        orchestrator=_FakeOrchestrator(tmp_path),  # type: ignore[arg-type]
        api_token=token,
        rate_limit_per_min=5,
    )
    client = TestClient(app)

    # Unauthenticated request rejected
    res = client.get("/api/v1/runs/abcdef12/summary")
    assert res.status_code == 401
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert "default-src 'none'" in res.headers["content-security-policy"]

    # Disallowed HTTP method blocked
    res_del = client.delete("/api/v1/runs/abcdef12/summary")
    assert res_del.status_code == 405

    # Authorized request succeeds
    headers = {"Authorization": f"Bearer {token}"}
    res_ok = client.get("/api/v1/runs/abcdef12/summary", headers=headers)
    assert res_ok.status_code == 200
    assert res_ok.json()["run_id"] == "abcdef12"

    # Dashboard returns nonce CSP
    res_dash = client.get("/api/v1/runs/abcdef12/dashboard", headers=headers)
    assert res_dash.status_code == 200
    assert "nonce-" in res_dash.headers["content-security-policy"]

    # Budget cap returns 402
    brief_dict = json.loads(BRIEF_PATH.read_text(encoding="utf-8"))
    res_cap = client.post(
        "/api/v1/runs",
        json={"brief": brief_dict, "max_budget_usd": 0.01},
        headers=headers,
    )
    assert res_cap.status_code == 402

    # 6th request trips 5 req/min rate limit
    res_429 = client.get("/health")
    assert res_429.status_code == 429


def test_mcp_server_exposes_four_tools(tmp_path: Path) -> None:
    mcp = create_mcp_server(_FakeOrchestrator(tmp_path))  # type: ignore[arg-type]
    tool_names = set(mcp._tool_manager._tools.keys())
    assert {
        "estimate_patent_run",
        "run_patent_pipeline",
        "get_funnel_summary",
        "export_evidence_bundle_tool",
    }.issubset(tool_names)


def test_cloud_run_async_endpoint_x_api_key_and_deployment_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "cloud-run-test-token-abcdef123456"
    app = create_app(
        orchestrator=_FakeOrchestrator(tmp_path),  # type: ignore[arg-type]
        api_token=token,
        rate_limit_per_min=20,
    )
    client = TestClient(app)
    brief_dict = json.loads(BRIEF_PATH.read_text(encoding="utf-8"))

    # X-API-Key auth works alongside Cloud Run IAM Authorization header
    res_async = client.post(
        "/api/v1/runs/async",
        json={"brief": brief_dict, "max_budget_usd": 20.0},
        headers={"X-API-Key": token},
    )
    assert res_async.status_code == 202
    body = res_async.json()
    assert body["status"] == "QUEUED"
    assert len(body["run_id"]) == 12

    # Fail closed in Cloud Run when GORE_DEMO_API_TOKEN is missing
    monkeypatch.setenv("K_SERVICE", "gore-patent-funnel")
    monkeypatch.delenv("GORE_DEMO_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        create_app(orchestrator=_FakeOrchestrator(tmp_path))  # type: ignore[arg-type]

    # Reject wildcard CORS origin
    monkeypatch.setenv("GORE_DEMO_API_TOKEN", token)
    monkeypatch.setenv("GORE_DEMO_ALLOWED_ORIGINS", "*")
    with pytest.raises(ValueError):
        create_app(orchestrator=_FakeOrchestrator(tmp_path))  # type: ignore[arg-type]

    # Verify Dockerfile and deploy script security invariants
    root = BRIEF_PATH.parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    deploy_sh = (root / "scripts" / "deploy_cloud_run.sh").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "--no-allow-unauthenticated" in deploy_sh
    assert "--set-secrets=" in deploy_sh
    assert "YOUR_GCP_PROJECT_ID" in deploy_sh


def test_swagger_docs_uses_nonce_csp_without_unsafe_inline(tmp_path: Path) -> None:
    app = create_app(
        orchestrator=_FakeOrchestrator(tmp_path),  # type: ignore[arg-type]
        api_token="docs-test-token-1234567890",
        rate_limit_per_min=20,
    )
    client = TestClient(app)
    res = client.get("/docs")
    assert res.status_code == 200
    csp = res.headers["content-security-policy"]
    assert "cdn.jsdelivr.net" in csp
    assert "connect-src 'self'" in csp
    assert "'nonce-" in csp
    assert "unsafe-inline" not in csp
    assert "nonce=\"" in res.text


def test_burrito_customer_brief_normalizes_and_generates_safe_sql() -> None:
    brief = SearchBrief.model_validate_json(BURRITO_BRIEF_PATH.read_text(encoding="utf-8"))
    assert brief.brief_id == "burrito_breather"
    assert brief.title == "Burrito Breather"
    assert "microporous vent patch" in brief.description
    assert len(brief.technical_elements) == 4
    assert brief.technical_elements[0].name == "Reusable flexible wrap for a handheld hot food"
    assert brief.search_parameters.cpc_prefixes == []
    assert brief.search_parameters.assignees == []
    assert brief.search_parameters.broad_keywords == ["food wrap", "steam vent", "thermochromic"]
    assert brief.search_parameters.min_pub_year == 2000
    assert brief.search_parameters.max_pub_year == 2026
    assert brief.seed_patents == []

    cfg = DemoConfig()
    sql1, params1 = build_stage1_query(brief, cfg, dest_table=cfg.stage_table("abcdef12", "stage1"))
    assert "route_keyword" in sql1
    assert "VECTOR_SEARCH" not in sql1
    assert "route_cpc" not in sql1
    assert "route_assignee" not in sql1
    assert "thermochromic" not in sql1  # Must stay strictly parameterized
    assert any(p.name == "broad_regex" for p in params1)
    assert any(p.name == "elem_kw_regexes" for p in params1)

    sql2, _ = build_stage2_rank_query(
        brief,
        cfg.stage_table("abcdef12", "stage1"),
        cfg.stage_table("abcdef12", "stage1_emb"),
        cfg.stage_table("abcdef12", "elem_emb"),
        cfg.stage_table("abcdef12", "stage2"),
    )
    assert "IF(seed_v1_score > 0" in sql2
    assert "IF(has_citation_link" in sql2


def test_burrito_defensive_validation_and_dec_2026_rates() -> None:
    raw = json.loads(BURRITO_BRIEF_PATH.read_text(encoding="utf-8"))
    raw["search_parameters"]["broader_keywords"] = []
    with pytest.raises(ValidationError):
        SearchBrief.model_validate(raw)

    raw_bad_date = json.loads(BURRITO_BRIEF_PATH.read_text(encoding="utf-8"))
    raw_bad_date["search_parameters"]["date_range"] = {"start": "01/01/2000", "end": "2026-11-30"}
    with pytest.raises(ValidationError):
        SearchBrief.model_validate(raw_bad_date)

    assert MODEL_RATES["gemini-3.5-flash-lite"].input_per_million == 0.33
    assert MODEL_RATES["gemini-3.5-flash-lite"].output_per_million == 2.75
    assert MODEL_RATES["gemini-4-hydrogen"].input_per_million == 1.65
    assert MODEL_RATES["gemini-4-carbon"].input_per_million == 4.40


def test_v3_ranking_cost_estimator_and_defensive_bounds() -> None:
    cfg = DemoConfig()
    assert cfg.ranking_model == "semantic-ranker-default@latest"
    assert estimate_ranking_cost_usd(0) == 0.0
    assert estimate_ranking_cost_usd(1) == pytest.approx(0.001, abs=1e-6)
    assert estimate_ranking_cost_usd(132) == pytest.approx(0.002, abs=1e-6)
    assert estimate_ranking_cost_usd(3000) == pytest.approx(0.03, abs=1e-6)

    with pytest.raises(ValueError):
        estimate_ranking_cost_usd(-1)
    with pytest.raises(ValueError):
        estimate_ranking_cost_usd(100, price_per_1k_queries=0.0)
    with pytest.raises(ValueError):
        estimate_ranking_cost_usd(100, docs_per_query=0)


def test_v3_stage2_5_ai_rank_adaptive_weighting_and_parameterization() -> None:
    cfg = DemoConfig()
    eptfe = _sample_brief()
    assert eptfe.funnel_targets.enable_stage2_5_ai_rank is True
    assert eptfe.funnel_targets.effective_stage2_5_top_k == 1500

    rank_q = build_brief_rank_query_text(eptfe)
    assert "Expanded PTFE" in rank_q
    assert len(rank_q) <= 800

    sql_seed, params_seed = build_stage2_5_ai_rank_query(
        eptfe,
        cfg.stage_table("abcdef12", "stage2"),
        cfg.stage_table("abcdef12", "stage2_5"),
    )
    assert "AI.RANK(" in sql_seed
    assert "@rank_query" in sql_seed
    assert "@rrf_weight" in sql_seed and "@ai_weight" in sql_seed
    assert "@stage2_5_top_k" in sql_seed
    assert "is_seed = TRUE" in sql_seed
    assert "Expanded PTFE" not in sql_seed  # Must be strictly parameterized
    p_seed = {p.name: p.value for p in params_seed}
    assert p_seed["rrf_weight"] == 1.0
    assert p_seed["ai_weight"] == 1.0
    assert p_seed["stage2_5_top_k"] == 1500

    burrito = SearchBrief.model_validate_json(BURRITO_BRIEF_PATH.read_text(encoding="utf-8"))
    assert burrito.funnel_targets.effective_stage2_5_top_k == 1500
    sql_zero, params_zero = build_stage2_5_ai_rank_query(
        burrito,
        cfg.stage_table("abcdef12", "stage2"),
        cfg.stage_table("abcdef12", "stage2_5"),
    )
    assert "thermochromic" not in sql_zero
    p_zero = {p.name: p.value for p in params_zero}
    assert p_zero["rrf_weight"] == 0.25
    assert p_zero["ai_weight"] == 1.0

    # Explicit stage2_5_top_k monotonicity checks
    raw_bad_high = json.loads(BRIEF_PATH.read_text(encoding="utf-8"))
    raw_bad_high["funnel_targets"]["stage2_5_top_k"] = 4000
    with pytest.raises(ValidationError):
        SearchBrief.model_validate(raw_bad_high)

    raw_bad_low = json.loads(BRIEF_PATH.read_text(encoding="utf-8"))
    raw_bad_low["funnel_targets"]["stage2_5_top_k"] = 200
    with pytest.raises(ValidationError):
        SearchBrief.model_validate(raw_bad_low)


def test_v3_stage4_hybrid_passage_fusion_recovers_zero_keyword_passages() -> None:
    burrito = SearchBrief.model_validate_json(BURRITO_BRIEF_PATH.read_text(encoding="utf-8"))
    claims = "\n".join(
        [f"{i}. A laminated cellulose paper sheet for packaging items." for i in range(1, 11)]
        + ["11. The sheet of claim 1 having a pore size of less than about 15 microns for vapor escape."]
    )
    desc = "[0001] Wrap materials for hot handheld foods to retain heat without condensation."
    scored = score_all_passages_keyword(
        burrito.technical_elements,
        title="Food wrap base sheet",
        abstract="Paper wrap sheet with controlled porosity.",
        claims_text=claims,
        description_text=desc,
    )
    # Claim 11 has zero exact keyword hits and falls outside keyword Top-10
    kw_top10_locs = {p["location"] for p in scored[:10]}
    assert "Claim 11" not in kw_top10_locs

    # AI.RANK semantically identifies Claim 11 and Desc [0001] as top passages
    ai_scores = {"Claim 11": 0.91, "Desc [0001]": 0.85, "Claim 1": 0.60}
    fused = fuse_keyword_and_ai_rank_passages(
        scored, ai_scores, max_passages=10, max_total_chars=11000
    )
    fused_locs = {p["location"] for p in fused}
    assert "Claim 11" in fused_locs
    assert "Desc [0001]" in fused_locs
    assert "Claim 1" in fused_locs
    assert len(fused) <= 10

    with pytest.raises(ValueError):
        fuse_keyword_and_ai_rank_passages(scored, ai_scores, max_passages=0)
    with pytest.raises(ValueError):
        fuse_keyword_and_ai_rank_passages(scored, ai_scores, max_total_chars=0)


def test_v3_budget_estimator_trims_stage3_and_toggles_stage2_5() -> None:
    cfg = DemoConfig()
    brief_on = _sample_brief()
    est_on = estimate_funnel_run(brief_on, max_budget_usd=20.0, stage1_dry_run_bytes=10**9, config=cfg)

    raw_off = json.loads(BRIEF_PATH.read_text(encoding="utf-8"))
    raw_off["funnel_targets"]["enable_stage2_5_ai_rank"] = False
    brief_off = SearchBrief.model_validate(raw_off)
    est_off = estimate_funnel_run(brief_off, max_budget_usd=20.0, stage1_dry_run_bytes=10**9, config=cfg)

    assert len(est_on.stages) == 7
    assert len(est_off.stages) == 6
    s3_on = next(s for s in est_on.stages if s.stage == "stage3_screen")
    s3_off = next(s for s in est_off.stages if s.stage == "stage3_screen")
    assert s3_on.llm_cost_usd == pytest.approx(s3_off.llm_cost_usd * 0.5, rel=0.01)


def test_v3_deploy_script_enables_discovery_engine_and_viewer_role() -> None:
    deploy_sh = (PROJECT_ROOT / "scripts" / "deploy_cloud_run.sh").read_text(encoding="utf-8")
    assert "discoveryengine.googleapis.com" in deploy_sh
    assert "roles/discoveryengine.viewer" in deploy_sh




