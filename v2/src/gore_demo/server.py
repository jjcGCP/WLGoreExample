"""Hardened FastAPI server bound strictly to 127.0.0.1 for Gore patent demo."""

from __future__ import annotations

from collections import deque
import logging
import os
import secrets
import time
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from gore_demo.budget import BudgetExceededError
from gore_demo.config import DemoConfig, validate_run_id
from gore_demo.dashboard import export_evidence_bundle, render_dashboard_html
from gore_demo.models import EstimateResponse, RunRequest
from gore_demo.pipeline import PatentFunnelOrchestrator

logger = logging.getLogger("gore_demo.server")
_BEARER = HTTPBearer(auto_error=False)
_ALLOWED_METHODS = frozenset({"GET", "POST", "OPTIONS"})


class SlidingWindowRateLimiter:
    """In-memory bounded per-client rate limiter (requests per 60 seconds)."""

    def __init__(self, max_requests: int = 60, window_sec: float = 60.0) -> None:
        if max_requests <= 0 or window_sec <= 0:
            raise ValueError("Rate limiter bounds must be positive")
        self._max = max_requests
        self._window = window_sec
        self._hits: dict[str, deque[float]] = {}

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        bucket = self._hits.setdefault(client_key, deque())
        cutoff = now - self._window
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self._max:
            return False
        bucket.append(now)
        return True


def _resolve_api_token() -> str:
    """Resolve API bearer token from env; fail closed in Cloud Run, CSPRNG fallback locally."""
    env_tok = os.environ.get("GORE_DEMO_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if os.environ.get("K_SERVICE"):
        raise RuntimeError(
            "GORE_DEMO_API_TOKEN must be mounted via Secret Manager in Cloud Run."
        )
    # TODO(security): Replace ephemeral local token with OAuth2/OIDC (IAP/Cloud Run IAM) for multi-user deployment.
    token = secrets.token_hex(32)
    logger.warning(
        "GORE_DEMO_API_TOKEN not set; generated instance-isolated ephemeral bearer token."
    )
    return token


def _resolve_allowed_origins() -> list[str]:
    """Parse explicit CORS allow-list from env; reject wildcard origins."""
    raw = os.environ.get(
        "GORE_DEMO_ALLOWED_ORIGINS", "http://127.0.0.1:8080,http://localhost:8080"
    )
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    if any(o == "*" for o in origins):
        raise ValueError("Wildcard CORS origin '*' is forbidden")
    return origins


def create_app(
    orchestrator: PatentFunnelOrchestrator | None = None,
    api_token: str | None = None,
    rate_limit_per_min: int = 60,
) -> FastAPI:
    """Create a security-hardened FastAPI application for the WL_Gore demo."""
    config = orchestrator.config if orchestrator else DemoConfig()
    orch = orchestrator or PatentFunnelOrchestrator(config=config)
    expected_token = api_token or _resolve_api_token()
    limiter = SlidingWindowRateLimiter(max_requests=rate_limit_per_min, window_sec=60.0)

    app = FastAPI(
        title="W. L. Gore Patent Funnel API",
        version="1.0.0",
        description="Deterministic 6-stage BigQuery + Gemini patent search funnel.",
        docs_url=None,
        redoc_url=None,
    )
    app.state.api_token = expected_token
    app.state.orchestrator = orch

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def security_headers_and_guards(request: Request, call_next: Any) -> Response:
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.allow(client_ip):
            response: Response = JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded"},
            )
        elif request.method.upper() not in _ALLOWED_METHODS:
            response = JSONResponse(
                status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
                content={"detail": "Method not allowed"},
            )
        else:
            response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        return response

    def require_auth(
        creds: HTTPAuthorizationCredentials | None = Depends(_BEARER),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        # Support X-API-Key when Cloud Run IAM occupies the Authorization header
        presented: str | None = None
        if x_api_key:
            presented = x_api_key.strip()
        elif creds is not None and creds.scheme.lower() == "bearer":
            presented = creds.credentials
        if not presented:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
            )
        if not secrets.compare_digest(presented, expected_token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid credentials",
            )

    @app.get("/docs", include_in_schema=False)
    def swagger_docs() -> HTMLResponse:
        nonce = secrets.token_urlsafe(16)
        raw_html = get_swagger_ui_html(
            openapi_url=app.openapi_url or "/openapi.json",
            title=f"{app.title} - Swagger UI",
        ).body.decode("utf-8")
        nonced_html = raw_html.replace("<script>", f'<script nonce="{nonce}">', 1)
        return HTMLResponse(
            content=nonced_html,
            headers={
                "Content-Security-Policy": (
                    f"default-src 'none'; "
                    f"script-src https://cdn.jsdelivr.net 'nonce-{nonce}'; "
                    f"style-src https://cdn.jsdelivr.net; "
                    f"img-src 'self' data: https://fastapi.tiangolo.com; "
                    f"connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
                )
            },
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "project": config.project_id,
            "dataset": config.dataset_id,
            "location": config.location,
        }

    @app.post(
        "/api/v1/estimate",
        response_model=EstimateResponse,
        dependencies=[Depends(require_auth)],
    )
    def estimate_run(req: RunRequest) -> EstimateResponse:
        try:
            return orch.estimate_run(
                req.brief,
                max_budget_usd=req.max_budget_usd,
                use_batch_stage3_preview=req.use_batch_stage3_preview,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Estimate failed")
            raise HTTPException(status_code=500, detail="Estimate execution failed") from exc

    @app.post("/api/v1/runs", dependencies=[Depends(require_auth)])
    def create_run(req: RunRequest) -> dict[str, Any]:
        try:
            return orch.execute_run(req.brief, max_budget_usd=req.max_budget_usd)
        except BudgetExceededError as exc:
            raise HTTPException(status_code=402, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Run execution failed")
            raise HTTPException(status_code=500, detail="Pipeline run failed") from exc

    @app.post(
        "/api/v1/runs/async",
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_auth)],
    )
    def create_run_async(
        req: RunRequest, background_tasks: BackgroundTasks
    ) -> dict[str, Any]:
        """Enqueue a run and return run_id immediately (avoids ~60s GE/agent HTTP timeouts)."""
        try:
            est = orch.estimate_run(req.brief, max_budget_usd=req.max_budget_usd)
            if not est.within_budget:
                raise BudgetExceededError(
                    f"Estimated cost ${est.total_estimated_cost_usd:.2f} exceeds cap ${req.max_budget_usd:.2f}"
                )
            rid = secrets.token_hex(6)
            background_tasks.add_task(
                orch.execute_run,
                req.brief,
                max_budget_usd=req.max_budget_usd,
                run_id=rid,
            )
            return {
                "run_id": rid,
                "status": "QUEUED",
                "estimated_cost_usd": est.total_estimated_cost_usd,
                "poll_url": f"/api/v1/runs/{rid}/summary",
            }
        except BudgetExceededError as exc:
            raise HTTPException(status_code=402, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Async run enqueue failed")
            raise HTTPException(status_code=500, detail="Async run enqueue failed") from exc

    @app.get("/api/v1/runs/{run_id}/summary", dependencies=[Depends(require_auth)])
    def get_summary(run_id: str) -> dict[str, Any]:
        try:
            rid = validate_run_id(run_id)
            return orch.get_run_summary(rid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Run not found") from exc
        except Exception as exc:
            logger.exception("Summary lookup failed")
            raise HTTPException(status_code=500, detail="Summary lookup failed") from exc

    @app.get("/api/v1/runs/{run_id}/evidence", dependencies=[Depends(require_auth)])
    def get_evidence(
        run_id: str,
        limit: int = Query(default=500, ge=1, le=5000),
        min_stage: int = Query(default=3, ge=1, le=6),
    ) -> dict[str, Any]:
        try:
            rid = validate_run_id(run_id)
            rows = orch.get_evidence_rows(rid, limit=limit, min_stage=min_stage)
            return {"run_id": rid, "count": len(rows), "rows": rows}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Evidence lookup failed")
            raise HTTPException(status_code=500, detail="Evidence lookup failed") from exc

    @app.post("/api/v1/runs/{run_id}/export", dependencies=[Depends(require_auth)])
    def export_run(run_id: str) -> dict[str, str]:
        try:
            rid = validate_run_id(run_id)
            summary = orch.get_run_summary(rid)
            rows = orch.get_evidence_rows(rid, limit=5000, min_stage=3)
            return export_evidence_bundle(config.export_dir, rid, summary, rows)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Run not found") from exc
        except Exception as exc:
            logger.exception("Export failed")
            raise HTTPException(status_code=500, detail="Export failed") from exc

    @app.get("/api/v1/runs/{run_id}/dashboard", dependencies=[Depends(require_auth)])
    def get_dashboard(run_id: str) -> HTMLResponse:
        try:
            rid = validate_run_id(run_id)
            summary = orch.get_run_summary(rid)
            rows = orch.get_evidence_rows(rid, limit=5000, min_stage=3)
            html, nonce = render_dashboard_html(summary, rows)
            return HTMLResponse(
                content=html,
                headers={
                    "Content-Security-Policy": (
                        f"default-src 'none'; style-src 'nonce-{nonce}'; "
                        f"script-src 'nonce-{nonce}'; frame-ancestors 'none'; base-uri 'none'"
                    )
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Run not found") from exc
        except Exception as exc:
            logger.exception("Dashboard render failed")
            raise HTTPException(status_code=500, detail="Dashboard render failed") from exc

    return app
