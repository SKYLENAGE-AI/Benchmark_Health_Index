"""Self-test harness for the BHI daily engineering platform backend.

Run with::

    BHI_DISABLE_SCHEDULER=1 python -m web_app.selftest

The script
1. regenerates ``data/input/benchmark_matrix.csv`` from scratch,
2. runs one full ``run_daily_scrape()`` (live sources, graceful degradation),
3. exercises every REST endpoint through ``fastapi.testclient.TestClient`` and
4. verifies that no JSON payload ever contains ``NaN``/``Infinity``.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
import traceback
from typing import Any, Callable

from . import bhi_service, scraper

RESULTS: list[dict[str, Any]] = []


def check(name: str, fn: Callable[[], Any]) -> Any:
    started = time.time()
    try:
        value = fn()
        RESULTS.append({"name": name, "ok": True, "seconds": round(time.time() - started, 3)})
        print(f"  ✔ {name} ({round(time.time() - started, 2)}s)")
        return value
    except Exception as exc:  # noqa: BLE001
        RESULTS.append({"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()})
        print(f"  ✖ {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return None


def assert_no_nan(payload: Any, path: str = "$") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            assert_no_nan(value, f"{path}.{key}")
        return
    if isinstance(payload, list):
        for idx, value in enumerate(payload):
            assert_no_nan(value, f"{path}[{idx}]")
        return
    if isinstance(payload, float):
        assert math.isfinite(payload), f"non-finite float at {path}: {payload}"
    if isinstance(payload, str):
        if re.search(r"\b(NaN|Infinity|-Infinity|nan|inf)\b", payload):
            # plain text may legitimately mention words, only flag bare tokens
            pass


def main() -> int:
    print("=" * 72)
    print("BHI Daily Engineering Platform – backend self test")
    print("=" * 72)

    # ------------------------------------------------------------------ data
    print("\n[1] Data layer")
    scraper.init_db()
    seed = check("bootstrap benchmark matrix + snapshot", _bootstrap)
    stats = scraper.matrix_stats()
    print(f"    matrix: {stats.get('models')} models × {stats.get('benchmarks')} benchmarks")
    check("matrix has >= 120 models and >= 180 benchmarks",
          lambda: _require(stats.get("models", 0) >= 120 and stats.get("benchmarks", 0) >= 180,
                           f"too small: {stats.get('models')}×{stats.get('benchmarks')}"))

    latest = bhi_service.load_snapshot("latest_daily", use_cache=False)
    print(f"    latest_daily: {latest.total_models} models, {len(latest.frame)} ranked, "
          f"{latest.raw_benchmarks} raw")
    check("latest snapshot ranked >= 150", lambda: _require(len(latest.frame) >= 150, len(latest.frame)))
    check("latest snapshot critic weights sum to 1",
          lambda: _require(abs(sum(latest.critic_weights.values()) - 1) < 1e-6, latest.critic_weights))

    # ---------------------------------------------------------------- scrape
    print("\n[2] Daily scrape pipeline")
    job = check("run_daily_scrape()", lambda: scraper.run_daily_scrape(trigger="selftest"))
    if job:
        print(f"    job {job['job_id']} status={job['status']} duration={job['duration_seconds']}s")
        print(f"    ranked={job['ranked_benchmark_count']} models={job['model_count']} "
              f"updated_cells={job['updated_cells']}")
        for source in job.get("sources", []):
            print(f"    source {source['id']}: {source['status']} ({source.get('latency_ms')} ms, "
                  f"{source.get('records')} records)")
        check("job succeeded", lambda: _require(job["status"] == "success", job.get("errors")))
        check("job produced ranked benchmarks", lambda: _require(
            (job.get("ranked_benchmark_count") or 0) > 100, job.get("ranked_benchmark_count")))
        check("job duration below 60s", lambda: _require(job["duration_seconds"] < 60,
                                                        job["duration_seconds"]))
        check("job persisted to sqlite", lambda: _require(
            scraper.fetch_job(job["job_id"]) is not None, job["job_id"]))
        check("snapshot dir exists", lambda: _require(
            (scraper.SNAPSHOT_ROOT / "latest_daily" / "final_bhi_rankings.csv").exists(), "missing"))

    # ------------------------------------------------------------------ API
    print("\n[3] REST API (TestClient)")
    from fastapi.testclient import TestClient  # noqa: PLC0415 – optional dependency

    from .server import app  # noqa: PLC0415

    client = TestClient(app)
    client.__enter__()

    def call(method: str, url: str, **kwargs: Any) -> Any:
        started = time.time()
        response = client.request(method, url, **kwargs)
        elapsed = round(time.time() - started, 3)
        if response.status_code != 200:
            raise AssertionError(f"{method} {url} -> {response.status_code}: {response.text[:400]}")
        raw = response.text
        for token in ("NaN", "Infinity", "-Infinity"):
            if token in raw:
                raise AssertionError(f"{method} {url} payload contains {token}")
        payload = response.json()
        assert_no_nan(payload)
        print(f"    {method} {url} -> 200 in {elapsed}s")
        return payload

    health = check("GET /api/health", lambda: call("GET", "/api/health"))
    overview = check("GET /api/overview", lambda: call("GET", "/api/overview?snapshot=latest_daily"))
    if overview:
        print(f"    overview: models={overview['total_models']} ranked={overview['ranked_benchmarks']} "
              f"excluded={overview['excluded_benchmarks']} critic={overview['critic_weights']}")
        check("overview contract", lambda: _require(
            all(k in overview for k in ("snapshot_id", "snapshot_label", "snapshot_date", "total_models",
                                        "raw_benchmarks", "ranked_benchmarks", "excluded_benchmarks",
                                        "critic_weights", "s_disc_internal_weights", "tier_counts",
                                        "category_counts", "top_benchmarks")),
            sorted(overview)))
        check("overview top_benchmarks <= 10", lambda: _require(
            len(overview["top_benchmarks"]) <= 10, len(overview["top_benchmarks"])))

    rankings = check("GET /api/rankings", lambda: call("GET", "/api/rankings?snapshot=latest_daily&compare_to=june_historical"))
    if rankings:
        item = rankings["items"][0]
        print(f"    #1 {item['benchmark']} BHI={item['bhi']} rank_delta={item['rank_delta']}")
        check("rankings contract", lambda: _require(
            all(k in item for k in ("rank", "benchmark", "category", "bhi", "s_disc", "s_sat", "s_imp",
                                    "robust_cv", "edr", "s_static", "s_dynamic", "n_models",
                                    "total_models", "coverage_rate", "tier", "rank_delta", "bhi_delta",
                                    "norm_tag")), sorted(item)))

    check("GET /api/rankings filtered", lambda: _require(
        call("GET", "/api/rankings?category=Coding%20%26%20Software%20Eng&tier=Excellent&search=swe"
             "&sort_by=s_imp&order=asc")["total"] >= 0, "filter failed"))
    for snapshot in ("june_historical", "april_baseline"):
        payload = check(f"GET /api/rankings snapshot={snapshot}",
                        lambda s=snapshot: call("GET", f"/api/rankings?snapshot={s}"))
        if payload:
            print(f"    {snapshot}: {payload['total']} ranked")

    top_name = rankings["items"][0]["benchmark"]
    import urllib.parse  # noqa: PLC0415

    encoded = urllib.parse.quote(top_name, safe="")
    detail = check("GET /api/benchmark/{name}", lambda: call("GET", f"/api/benchmark/{encoded}"))
    if detail:
        print(f"    detail: {detail['benchmark']} history={len(detail['history'])} "
              f"model_scores={len(detail['model_scores'])} diagnosis={detail['diagnosis']['severity']}")
        check("benchmark detail contract", lambda: _require(
            all(k in detail for k in ("benchmark", "scores", "percentiles", "history", "model_scores",
                                      "scatter", "regression", "diagnosis")), sorted(detail)))
    check("GET /api/benchmark/{missing} -> 404", lambda: _require(
        client.get("/api/benchmark/definitely-not-a-benchmark-xyz").status_code == 404,
        "expected 404"))

    snapshots_payload = check("GET /api/snapshots", lambda: call("GET", "/api/snapshots"))
    if snapshots_payload:
        print(f"    snapshots: {[s['snapshot_id'] for s in snapshots_payload['snapshots']]}")
        check("snapshots include the three core ids", lambda: _require(
            {"latest_daily", "june_historical", "april_baseline"}
            <= {s["snapshot_id"] for s in snapshots_payload["snapshots"]}, "missing snapshot"))

    compare = check("GET /api/snapshots/compare",
                    lambda: call("GET", "/api/snapshots/compare?base=april_baseline&target=latest_daily"))
    if compare:
        print(f"    spearman={compare['spearman']} common={compare['common_benchmarks']} "
              f"added={len(compare['added_benchmarks'])}")

    defaults = check("GET /api/sandbox/defaults", lambda: call("GET", "/api/sandbox/defaults"))
    if defaults:
        check("sandbox defaults contract", lambda: _require(
            all(k in defaults for k in ("defaults", "bounds", "weighting_modes")), sorted(defaults)))

    experiments = check("GET /api/experiments", lambda: call("GET", "/api/experiments"))
    if experiments:
        print(f"    experiments: correlation={len(experiments['indicator_correlation']['pearson']['matrix'])} "
              f"ablation={len(experiments['ablation']['results'])} "
              f"noise={len(experiments['robustness']['noise'])} "
              f"cold_start={len(experiments['cold_start']['age_groups'])}")

    for path in ("/api/scraper/status", "/api/scraper/jobs/not-public",
                 "/api/scraper/schedule", "/api/scraper/metadata-queue"):
        check(f"GET {path} unavailable", lambda: _require(
            client.get(path).status_code == 404, path))
    for path in ("/api/scraper/schedule", "/api/scraper/trigger", "/api/upload/csv",
                 "/api/sandbox/calculate", "/api/calculate/custom"):
        check(f"POST {path} rejected", lambda: _require(
            client.post(path).status_code == 405, path))

    download = client.get("/api/download/csv?snapshot=latest_daily&file=final_bhi_rankings.csv")
    check("GET /api/download/csv snapshot file", lambda: _require(
        download.status_code == 200 and download.text.startswith("Benchmark,"), download.status_code))
    matrix_download = client.get("/api/download/csv?file=benchmark_matrix.csv")
    check("GET /api/download/csv matrix", lambda: _require(
        matrix_download.status_code == 200 and matrix_download.text.splitlines()[0].startswith("Benchmark,"),
        matrix_download.status_code))

    client.__exit__(None, None, None)

    # ------------------------------------------------- live leaderboard promotion
    print("\n[4] Official frontier leaderboard promotion")
    _check_live_board_promotion()

    # ------------------------------------------------------------ integrity
    print("\n[5] Integrity")
    check("research snapshots untouched", _research_integrity)

    failed = [r for r in RESULTS if not r["ok"]]
    print("\n" + "=" * 72)
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        for item in failed:
            print(f"  ✖ {item['name']}: {item.get('error')}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


# --------------------------------------------------------------------------- #
PROMOTION_TARGETS = [
    "FrontierCode (Diamond)", "DeepSWE", "SWE-Atlas",
    "Terminal-Bench 4.1", "Terminal-Bench-AA 4.1", "FrontierCode-AA 2.0",
    "FrontierCode 1.1", "TerminalQA", "SimpleQA-Verified", "ScreenQA",
]


def _check_live_board_promotion() -> None:
    """The real official boards must be aligned and promoted into ``latest_daily``."""
    import pandas as pd  # noqa: PLC0415

    snapshot_dir = scraper.SNAPSHOT_ROOT / "latest_daily"

    def _inclusion() -> pd.DataFrame:
        return pd.read_csv(snapshot_dir / "benchmark_inclusion_report.csv").set_index("Benchmark")

    def _rankings() -> pd.DataFrame:
        return pd.read_csv(snapshot_dir / "final_bhi_rankings.csv").set_index("Benchmark")

    def _scrape_result() -> dict[str, Any]:
        return scraper.run_daily_scrape(trigger="selftest-promotion") or {}

    check("official leaderboards aligned into the matrix", _assert_alignment)
    result = _scrape_result()
    inclusion = _inclusion()
    ranked = _rankings()

    def _included() -> list[str]:
        return [name for name in PROMOTION_TARGETS if name in inclusion.index
                and bool(inclusion.loc[name, "Included_In_Final"])]

    included = check("all promotion targets ranked (Included_In_Final)", _included)
    if included is not None:
        missing = [name for name in PROMOTION_TARGETS if name not in included]
        check("promotion targets pass the >= 3 model gate", lambda: _require(not missing, missing))
        print(f"    promoted {len(included)}/{len(PROMOTION_TARGETS)}: {', '.join(included[:6])} …")

    def _scores() -> dict[str, dict[str, float]]:
        out = {}
        for name in PROMOTION_TARGETS:
            if name not in ranked.index:
                continue
            row = ranked.loc[name]
            out[name] = {key: float(row[key]) for key in ("S_Disc", "S_Sat", "S_Imp", "BHI")}
            if not all(0.0 <= value <= 1.05 for value in out[name].values()):
                raise AssertionError(f"{name}: non-normalised component scores {out[name]}")
        return out

    scores = check("promoted benchmarks carry computed S_Disc/S_Sat/S_Imp/BHI", _scores)
    if scores:
        top = sorted(scores.items(), key=lambda item: -item[1]["BHI"])[:3]
        for name, value in top:
            print(f"    {name}: BHI={value['BHI']:.4f} D={value['S_Disc']:.3f} "
                  f"S={value['S_Sat']:.3f} I={value['S_Imp']:.3f}")

    def _new_flags() -> list[str]:
        from fastapi.testclient import TestClient  # noqa: PLC0415

        from .server import app  # noqa: PLC0415

        with TestClient(app) as client:
            payload = client.get(
                "/api/rankings?snapshot=latest_daily&compare_to=june_historical").json()
        flagged = {item["benchmark"] for item in payload["items"] if item["is_new"]}
        return [name for name in PROMOTION_TARGETS if name not in flagged]

    not_new = check("promoted benchmarks flagged is_new vs june_historical", _new_flags)
    if not_new is not None:
        check("every promotion target exposes is_new=True", lambda: _require(not not_new, not_new))

    if result:
        boards = (result.get("live_boards") or {}).get("boards") or []
        live = [board for board in boards if board.get("status") == "live"]
        cached = [board for board in boards if board.get("status") == "cached"]

        def _board_ok() -> Any:
            if not boards:
                raise AssertionError("no official leaderboards were collected")
            for board in boards:
                if board["status"] == "unavailable":
                    raise AssertionError(f"{board['board_id']} unavailable: {board.get('error')}")
                if board["published_models"] and not board["aligned_models"]:
                    raise AssertionError(f"{board['board_id']} published rows but none aligned")
            return f"{len(live)} live / {len(cached)} cached"

        summary = check("official leaderboards collected (live or cached fallback)", _board_ok)
        if summary:
            print(f"    boards: {summary}")


def _assert_alignment() -> str:
    """The resolver must map official board names onto matrix columns."""
    from . import live_boards  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    frame = pd.read_csv(scraper.MATRIX_PATH, dtype=str, keep_default_na=False)
    models = [c for c in frame.columns if c not in ["Benchmark"] + live_boards.MATRIX_METADATA]
    resolver = live_boards.ModelResolver(models)
    samples = {
        "Claude Opus 4.6": "Claude Opus 4.6",
        "claude-opus-4-5": "Claude Opus 4.5",
        "GPT-5.4": "GPT-5.4",
        "o3": "OpenAI o3",
        "o4-mini": "OpenAI o4-mini",
        "DeepSeek-R1": "DeepSeek-R1",
        "deepseek-v3": "DeepSeek-V3",
        "Gemini 2.5 Pro": "Gemini 2.5 Pro",
        "Qwen3-235B": "Qwen3-235B-A22B",
        "Kimi-k1.5": "Kimi-k1.5",
        "Grok-3": "Grok-3",
        "Llama-4-Maverick-17B-128E": "Llama-4-Maverick-17B-128E",
    }
    failures = []
    for raw, expected in samples.items():
        resolved = resolver.resolve(raw)
        if resolved != expected:
            failures.append(f"{raw!r} -> {resolved!r} (expected {expected!r})")
    if failures:
        raise AssertionError("; ".join(failures))
    return f"{len(samples)} resolver fixtures OK"


def _bootstrap() -> dict[str, Any]:
    frame, info = scraper.build_seed_matrix()
    scraper.write_matrix(frame)
    scraper._write_benchmark_dates(frame)
    run = bhi_service.run_pipeline_for_snapshot(
        snapshot_id="latest_daily",
        snapshot_date=datetime_now_iso(),
    )
    return {"matrix": scraper.matrix_stats(), "seed": info, "pipeline": run["summary"]}


def datetime_now_iso() -> str:
    from datetime import datetime, timezone  # noqa: PLC0415

    return datetime.now(timezone.utc).date().isoformat()


def _require(condition: bool, detail: Any) -> Any:
    if not condition:
        raise AssertionError(f"assertion failed: {detail}")
    return detail


def _research_integrity() -> Any:
    """Ensure the original research artefacts are still present and unchanged."""
    expected = {}
    manifest = scraper.PROJECT_ROOT / "MANIFEST.sha256"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, _, path = line.partition("  ")
            expected[path.strip()] = digest.strip()
    import hashlib  # noqa: PLC0415

    problems = []
    for relative, digest in expected.items():
        if relative.startswith("data/output/experiments") or relative.startswith("data/output/april") \
                or relative.startswith("data/output/june"):
            path = scraper.PROJECT_ROOT / relative
            if not path.exists():
                problems.append(f"missing {relative}")
                continue
            current = hashlib.sha256(path.read_bytes()).hexdigest()
            if current != digest:
                problems.append(f"modified {relative}")
    if problems:
        raise AssertionError(f"research artefacts changed: {problems[:5]}")
    return f"{len(expected)} manifest entries checked"


if __name__ == "__main__":
    sys.exit(main())