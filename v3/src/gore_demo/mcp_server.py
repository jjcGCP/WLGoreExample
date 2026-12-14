"""MCP server exposing the WL_Gore patent funnel to Gemini Enterprise & desktop agents."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from gore_demo.config import DemoConfig, validate_run_id
from gore_demo.dashboard import export_evidence_bundle
from gore_demo.models import SearchBrief
from gore_demo.pipeline import PatentFunnelOrchestrator


def create_mcp_server(
    orchestrator: PatentFunnelOrchestrator | None = None,
) -> MCPServer:
    """Create an MCPServer (mcp 2.x) exposing the 4 Gore patent pipeline tools."""
    config = orchestrator.config if orchestrator else DemoConfig()
    orch = orchestrator or PatentFunnelOrchestrator(config=config)
    mcp = MCPServer("wl-gore-patent-funnel")

    @mcp.tool()
    def estimate_patent_run(
        brief_json: str,
        max_budget_usd: float = 20.0,
        use_batch_stage3_preview: bool = False,
    ) -> dict[str, Any]:
        """Dry-run Stage 1 BigQuery scan and estimate stage-by-stage token and USD cost."""
        brief = SearchBrief.model_validate_json(brief_json)
        est = orch.estimate_run(
            brief,
            max_budget_usd=max_budget_usd,
            use_batch_stage3_preview=use_batch_stage3_preview,
        )
        return est.model_dump(mode="json")

    @mcp.tool()
    def run_patent_pipeline(
        brief_json: str,
        max_budget_usd: float = 20.0,
    ) -> dict[str, Any]:
        """Execute the full 6-stage BigQuery + Gemini patent prior-art funnel."""
        brief = SearchBrief.model_validate_json(brief_json)
        return orch.execute_run(brief, max_budget_usd=max_budget_usd)

    @mcp.tool()
    def get_funnel_summary(run_id: str) -> dict[str, Any]:
        """Retrieve funnel counts, recall, miss rate, synthesis, and audit log for a run."""
        rid = validate_run_id(run_id)
        return orch.get_run_summary(rid)

    @mcp.tool()
    def export_evidence_bundle_tool(run_id: str) -> dict[str, str]:
        """Export the hotlinked HTML dashboard, CSV evidence table, and JSON audit bundle."""
        rid = validate_run_id(run_id)
        summary = orch.get_run_summary(rid)
        rows = orch.get_evidence_rows(rid, limit=5000, min_stage=3)
        return export_evidence_bundle(config.export_dir, rid, summary, rows)

    return mcp


def main() -> None:
    """Run the MCP server over stdio for local Gemini Enterprise / desktop agent clients."""
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
