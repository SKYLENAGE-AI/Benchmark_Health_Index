"""FastAPI application exposing the BHI daily engineering platform.

Run with::

    uvicorn web_app.server:app --host 0.0.0.0 --port 8000

All JSON payloads are sanitised (``NaN``/``Infinity`` become ``null``) before
leaving the process, and the research snapshot directories are mounted for
direct CSV downloads.
"""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import bhi_service, catalog, scheduler, scraper

PROJECT_ROOT = scraper.PROJECT_ROOT
STATIC_DIR = PROJECT_ROOT / "web_app" / "static"


# --------------------------------------------------------------------------- #
# JSON sanitisation
# --------------------------------------------------------------------------- #
def _sanitize(value: Any) -> Any:
    """Recursively replace NaN / Infinity with ``None`` for strict JSON."""
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NaT:
        return None
    if isinstance(value, (datetime,)):
        return value.isoformat()
    return value


class SafeJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(
            _sanitize(content),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bootstrap the data layer and the daily scheduler."""
    try:
        scraper.init_db()
        # A fresh service does not publish the demo matrix as a real snapshot.
        # The daily scheduler will build and verify the observed release.
        if os.environ.get("BHI_DISABLE_SCHEDULER", "").lower() not in ("1", "true", "yes"):
            try:
                scheduler.start_scheduler()
                next_run = scheduler.get_next_run_time()
                print(f"[startup] daily scheduler next run: {next_run or 'not scheduled'}", flush=True)
            except Exception as exc:  # noqa: BLE001 – the API must still start
                print(f"[startup] scheduler warning: {type(exc).__name__}: {exc}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[startup] bootstrap warning: {type(exc).__name__}: {exc}", flush=True)
    yield
    try:
        scheduler.shutdown_scheduler(wait=False)
    except Exception:  # noqa: BLE001
        pass


app = FastAPI(
    title="Benchmark Health Index – Daily Engineering Platform",
    description=(
        "Automated daily benchmark scraping and BHI (Benchmark Health Index) "
        "scoring service built on top of the BHI research pipeline."
    ),
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    default_response_class=SafeJSONResponse,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.middleware("http")
async def require_get_for_api(request: Request, call_next):
    path = request.url.path
    if (path == "/api" or path.startswith("/api/")) and request.method != "GET":
        return JSONResponse({"detail": "Only GET is allowed"}, status_code=405, headers={"Allow": "GET"})
    return await call_next(request)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _snapshot_or_404(snapshot: str) -> str:
    snapshot_id = bhi_service.normalize_snapshot_id(snapshot)
    if bhi_service._snapshot_dir(snapshot_id) is None:
        raise HTTPException(status_code=404, detail=f"snapshot not found: {snapshot}")
    return snapshot_id


def _error(message: str, status: int = 400, **extra: Any) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": message, **extra})


# --------------------------------------------------------------------------- #
# Health & overview
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health() -> dict[str, Any]:
    snapshots = bhi_service.discover_snapshots()
    active = next((s["snapshot_id"] for s in snapshots if s["kind"] == "latest"), None)
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "active_snapshot": active or (snapshots[0]["snapshot_id"] if snapshots else "latest_daily"),
        "version": app.version,
        "snapshots": len(snapshots),
    }


@app.get("/api/overview")
def overview(snapshot: str = Query("latest_daily")) -> dict[str, Any]:
    snapshot_id = _snapshot_or_404(snapshot)
    return bhi_service.get_overview(snapshot_id)


@app.get("/api/rankings")
def rankings(
    snapshot: str = Query("latest_daily"),
    compare_to: str | None = Query("june_historical"),
    category: str = Query("all"),
    tier: str = Query("all"),
    search: str = Query(""),
    sort_by: str = Query("BHI"),
    order: str = Query("desc"),
) -> dict[str, Any]:
    snapshot_id = _snapshot_or_404(snapshot)
    compare_id = None
    if compare_to:
        try:
            compare_id = bhi_service.normalize_snapshot_id(compare_to)
            if bhi_service._snapshot_dir(compare_id) is None:
                compare_id = None
        except Exception:  # noqa: BLE001
            compare_id = None
    return bhi_service.get_rankings(
        snapshot=snapshot_id,
        compare_to=compare_id,
        category=category,
        tier=tier,
        search=search,
        sort_by=sort_by,
        order=order,
    )


@app.get('/api/recent-main')
def recent_main() -> dict[str, Any]:
    from .recent_main_publication import ARTIFACT
    from fastapi.responses import JSONResponse

    directory = bhi_service._snapshot_dir('latest_daily')
    path = directory / ARTIFACT if directory else None
    if not path or not path.is_file():
        raise HTTPException(status_code=404, detail='Rolling main ranking not yet published')
    data = json.loads(path.read_text(encoding='utf-8'))
    # Keep detailed collection audits in the snapshot, not in the homepage response.
    for key in ('score_panel_changes', 'date_audit'):
        data.pop(key, None)
    return JSONResponse(data, headers={'Cache-Control': 'no-store'})


@app.get('/api/potential-benchmarks')
def potential_benchmarks(snapshot: str = Query('latest_daily')) -> dict[str, Any]:
    return bhi_service.get_potential_rankings(_snapshot_or_404(snapshot))


@app.get("/api/benchmark/{benchmark_name:path}")
def benchmark_detail(benchmark_name: str, snapshot: str = Query("latest_daily")) -> dict[str, Any]:
    snapshot_id = _snapshot_or_404(snapshot)
    try:
        return bhi_service.get_benchmark_detail(benchmark_name, snapshot_id)
    except KeyError:
        raise _error(f"benchmark not found: {benchmark_name}", status=404) from None


# --------------------------------------------------------------------------- #
# Snapshots
# --------------------------------------------------------------------------- #
@app.get("/api/snapshots")
def snapshots(summary_only: bool = False) -> dict[str, Any]:
    return bhi_service.get_snapshots_payload(summary_only=summary_only)


@app.get("/api/snapshots/compare")
def snapshots_compare(
    base: str = Query("april_baseline"),
    target: str = Query("latest_daily"),
) -> dict[str, Any]:
    base_id = _snapshot_or_404(base)
    target_id = _snapshot_or_404(target)
    if base_id == target_id:
        raise _error("base and target must be different snapshots")
    return bhi_service.compare_snapshots(base_id, target_id)


# --------------------------------------------------------------------------- #
# Sandbox defaults
# --------------------------------------------------------------------------- #
@app.get("/api/sandbox/defaults")
def sandbox_defaults() -> dict[str, Any]:
    return {
        "defaults": bhi_service.SANDBOX_DEFAULTS,
        "bounds": {k: {"min": v[0], "max": v[1]} for k, v in bhi_service.SANDBOX_BOUNDS.items()},
        "weighting_modes": ["critic", "equal"],
    }


# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #
# Raw run metadata, collection evidence, and manifests remain on the server.
ALLOWED_DOWNLOADS = set(bhi_service.RESULT_FILES) | {"ranking_input.csv"}


@app.get("/api/download/csv")
def download_csv(
    snapshot: str = Query("latest_daily"),
    file: str = Query("final_bhi_rankings.csv"),
) -> FileResponse:
    if file in ("benchmark_matrix.csv", "input"):
        path = bhi_service.snapshot_matrix_path(snapshot)
        if path is None:
            raise _error("this snapshot does not have an archived scoring input", status=404)
        return FileResponse(path, media_type="text/csv", filename="benchmark_matrix.csv")
    name = Path(file).name
    if name not in ALLOWED_DOWNLOADS:
        raise _error(f"unsupported file: {file}", status=400)
    snapshot_id = _snapshot_or_404(snapshot)
    directory = bhi_service._snapshot_dir(snapshot_id)
    path = directory / name
    if not path.exists():
        raise _error(f"file not produced for snapshot {snapshot_id}: {name}", status=404)
    return FileResponse(path, media_type="text/csv", filename=f"{snapshot_id}_{name}")


@app.get("/api/download/matrix")
def download_matrix() -> FileResponse:
    path = bhi_service.snapshot_matrix_path()
    if path is None:
        raise _error("the published scoring input is unavailable", status=404)
    return FileResponse(path, media_type="text/csv", filename="benchmark_matrix.csv")


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
@app.get("/api/experiments")
def experiments() -> dict[str, Any]:
    return bhi_service.get_experiments_data()


@app.get("/api/categories")
def categories() -> dict[str, Any]:
    snapshot = bhi_service.load_snapshot("latest_daily")
    counts: dict[str, int] = {}
    ranked = bhi_service._group_rankings(snapshot.frame, snapshot.inclusion["Benchmark"])[0]
    excluded = bhi_service._excluded_groups(snapshot.inclusion, ranked["Benchmark"])
    for name in [*ranked["Benchmark"], *(rows[0]["Benchmark"] for rows in excluded.values())]:
        category = catalog.infer_category(name)
        counts[category] = counts.get(category, 0) + 1
    return {
        "categories": [
            {
                "name": name,
                "description": catalog.CATEGORY_DESCRIPTIONS.get(name, ""),
                "benchmarks": counts.get(name, 0),
            }
            for name in catalog.CATEGORY_ORDER
        ],
        "tiers": {"Excellent": 0.50, "Healthy": 0.40, "Moderate": 0.30, "Saturated": 0.0},
    }


# --------------------------------------------------------------------------- #
# Static frontend
# --------------------------------------------------------------------------- #
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index(request: Request):
    index_html = STATIC_DIR / "index.html"
    if index_html.exists():
        return FileResponse(index_html, media_type="text/html")
    return JSONResponse({
        "service": "BHI Daily Engineering Platform",
        "status": "ok",
        "methodology": "/docs/METHODOLOGY.md",
        "api": [
            "/api/health", "/api/overview", "/api/rankings", "/api/benchmark/{name}",
            "/api/snapshots", "/api/snapshots/compare", "/api/sandbox/defaults",
            "/api/download/csv", "/api/experiments",
        ],
        "note": "The web dashboard (web_app/static/index.html) is not installed yet.",
    })


@app.get("/docs/METHODOLOGY.md", include_in_schema=False)
def methodology_document() -> FileResponse:
    return FileResponse(PROJECT_ROOT / 'docs' / 'METHODOLOGY.md', media_type='text/plain')


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return PlainTextResponse("", status_code=204)


def _bootstrap_cli() -> None:  # pragma: no cover - developer helper
    """``python -m web_app.server --init`` bootstraps data and exits."""
    import sys

    if "--init" in sys.argv:
        scraper.init_db()
        result = scraper.run_daily_scrape(trigger="bootstrap", include_live=True)
        print(json.dumps(_sanitize(result), ensure_ascii=False, indent=2)[:4000])
        raise SystemExit(0)


_bootstrap_cli()