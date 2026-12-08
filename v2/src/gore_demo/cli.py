"""CLI entry point to estimate, run, export, or serve the WL_Gore patent demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from gore_demo.config import DemoConfig
from gore_demo.dashboard import export_evidence_bundle
from gore_demo.mcp_server import create_mcp_server
from gore_demo.models import SearchBrief
from gore_demo.pipeline import PatentFunnelOrchestrator
from gore_demo.server import create_app


def _load_brief(path: str) -> SearchBrief:
    raw = Path(path).read_text(encoding="utf-8")
    return SearchBrief.model_validate_json(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="W. L. Gore Patent Funnel Demo CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_est = sub.add_parser("estimate", help="Dry-run cost estimate for a JSON brief")
    p_est.add_argument("--brief", required=True)
    p_est.add_argument("--max-budget", type=float, default=20.0)
    p_est.add_argument("--batch-preview", action="store_true")

    p_run = sub.add_parser("run", help="Execute Stages 1-6 and export dashboard bundle")
    p_run.add_argument("--brief", required=True)
    p_run.add_argument("--max-budget", type=float, default=20.0)
    p_run.add_argument("--run-id", default=None)

    p_srv = sub.add_parser("serve-api", help="Start FastAPI server strictly on 127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    sub.add_parser("serve-mcp", help="Start MCP stdio server for agent clients")

    args = parser.parse_args()
    cfg = DemoConfig()

    if args.cmd == "estimate":
        orch = PatentFunnelOrchestrator(cfg)
        est = orch.estimate_run(
            _load_brief(args.brief),
            max_budget_usd=args.max_budget,
            use_batch_stage3_preview=args.batch_preview,
        )
        print(json.dumps(est.model_dump(mode="json"), indent=2))
    elif args.cmd == "run":
        orch = PatentFunnelOrchestrator(cfg)
        summary = orch.execute_run(
            _load_brief(args.brief),
            max_budget_usd=args.max_budget,
            run_id=args.run_id,
        )
        rows = orch.get_evidence_rows(summary["run_id"], limit=5000, min_stage=3)
        paths = export_evidence_bundle(cfg.export_dir, summary["run_id"], summary, rows)
        print(json.dumps({"summary": summary, "exports": paths}, indent=2))
    elif args.cmd == "serve-api":
        app = create_app(PatentFunnelOrchestrator(cfg))
        # Always bind strictly to loopback 127.0.0.1 (never 0.0.0.0)
        uvicorn.run(app, host="127.0.0.1", port=args.port)
    elif args.cmd == "serve-mcp":
        create_mcp_server(PatentFunnelOrchestrator(cfg)).run()


if __name__ == "__main__":
    main()
