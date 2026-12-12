"""Official Arena (LMArena / arena.ai) leaderboards from the CC-BY-4.0 dataset.

The published board at ``lmarena.ai`` answers with an anti-bot challenge, so the
flagship dataset :data:`DATASET_ID` (``lmarena-ai/leaderboard-dataset``) is read
through the official Hugging Face Datasets Server ``/rows`` JSON route. Every
request is bounded by an explicit timeout, a page cap and a hard wall-clock
budget; the page size is validated before any request because the public
endpoint rejects requests for more rows per page.

Three metric families are kept strictly apart -- mixing them would put
different units on one axis:

``"rating"``
    Bradley-Terry Arena Score for ``webdev``, ``text``, ``vision`` and
    ``search`` (``overall`` subset of the ``latest`` split). A bounded
    preference rating that is unbounded above, so it needs the ``(no limited)``
    matrix tag.
``"agent_ips"``
    Bare Agent Arena (``agent`` subset). The dataset card documents these
    columns as an IPS estimate ``τ̂``; the live values are **signed** (roughly
    -0.28 .. +0.33), i.e. an effect relative to the average model, *not* an
    A/B win rate, preference index or bounded percentage. It is therefore
    never published as a matrix row. The status entry still carries the
    verified aggregate scores for inspection, and
    :func:`report_conclusions` flags rankings that lean on it.
``"agent_index"``
    The Agent *Index* subsets (``agent_capability``, ``agent_task_outcome``,
    ...) are on a nonnegative index scale, but the dataset card does not state
    the index construction (the ``raw_score`` columns are empty), so they are
    reported as :data:`UNVERIFIED` instead of being ranked.

No task content (prompts, outputs, votes, battle records) is requested or kept:
only per-model aggregate values. No score is ever fabricated -- a source that
fails contributes diagnostics, not rows.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Iterable
from urllib.parse import urlencode, urlsplit

DATASET_ID = "lmarena-ai/leaderboard-dataset"
DATASET_SERVER = "https://datasets-server.huggingface.co"
ROWS_ENDPOINT = f"{DATASET_SERVER}/rows"
PARQUET_ENDPOINT = f"{DATASET_SERVER}/parquet"  # scripted file URLs for one config
# Filled from the official file list; never composed by hand.
_FILES: dict[tuple[str, str], str] = {}
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
METHODOLOGY_URLS = {
    "rating": "https://arena.ai/blog/lmarena-chatbot-arena/",
    "agent_ips": "https://arena.ai/blog/agent-arena-methodology/",
    "agent_index": "https://arena.ai/resources/agent-arena-signals",
}

SOURCE_ID = "official_arena"
# Publication scope inside the shared matrix. ``vendor_reports`` owns the marker
# grammar (and the single-row-per-benchmark merge), so the scope is written in
# its syntax instead of a private one.
SCOPE = "official_arena"
# The published boards describe the rating as a preference score on an open
# upper scale, so the raw value is kept and the row is tagged "(no limited)".
BOUNDED = False
UNVERIFIED = "unverified_methodology"

DEFAULT_TIMEOUT = 10.0
# Public endpoint limit per /rows request; larger values are rejected outright.
PAGE_SIZE = 100
# Ceiling on requests per split (text: 11320 rows -> 114 pages).
MAX_PAGES = 200
# Consecutive pages without a new row before pagination is treated as stuck.
REPEAT_TOLERANCE = 2
# Hard wall-clock budget for a whole fetch, independent of per-request timeouts.
DEFAULT_BUDGET = 120.0
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
USER_AGENT = "bhi-official-arena/1.0 (+https://github.com/bhi-benchmarks)"
OVERALL_CATEGORY = "overall"
_PUBLISH_DATE = 10  # len("YYYY-MM-DD")

RATINGS = "rating"
AGENT_IPS = "agent_ips"
AGENT_INDEX = "agent_index"
_RATING_COLUMN = "rating"
_AGENT_IPS_COLUMN = "score"
_AGENT_INDEX_COLUMN = "index_score"
# Official dataset configs, as published by the dataset server ``/splits``
# route. Only these names may be requested; anything else is rejected locally.
CONFIGS = {
    "agent": "agent", "agent_capability": "agent_capability",
    "agent_task_outcome": "agent_task_outcome", "search": "search", "text": "text",
    "vision": "vision", "webdev": "webdev",
}
# Dataset files are addressed as ``<config>/latest-<split>.parquet``.
DATASET_FILENAME = {"webdev": "webdev", "text": "text", "vision": "vision", "search": "search",
                    "agent": "agent", "agent_capability": "agent_capability",
                    "agent_task_outcome": "agent_task_outcome"}
# Only columns used to build aggregate records; anything else is dropped.
_KEEP_FIELDS = (
    "model_name", "organization", "license", "category", "leaderboard_publish_date",
    "rank", "vote_count", "variance", "rating_lower", "rating_upper",
    "session_count", "observation_count", "score_ci_lower", "score_ci_upper",
    "index_score_ci_lower", "index_score_ci_upper",
)


# Matrix tag for an open-upper-bound score (see docs/INPUT_SCHEMA.md).
OPEN_TAG = "(no limited)"


def _ledger(*rows: tuple[str, str, str, str, str]) -> tuple[dict[str, Any], ...]:
    """(config, name, metric, status, why) -> ledger entry with its matrix row name."""
    entries = []
    for config, name, metric, status, why in rows:
        benchmark = f"{name}{OPEN_TAG}" if metric == RATINGS else name
        entries.append({"config": config, "name": name, "benchmark": benchmark, "metric": metric,
                        "status": status, "details": why})
    return tuple(entries)


# Every official Arena subset is listed, including the ones that are never
# published, so an outage shows up as a failed source rather than silence.
# ``name`` is the display label; ``benchmark`` is the matrix row identity and
# carries the BHI normalization tag, so a reader sees the scale without
# inspecting the metric. Only the published families carry the tag.
_RATING_WHY = "Bradley-Terry Arena Score, overall subset of the latest split."
SOURCES: tuple[dict[str, Any], ...] = _ledger(
    ("webdev", "Code Arena (WebDev)", RATINGS, "publish", _RATING_WHY),
    ("text", "LMArena", RATINGS, "publish", _RATING_WHY),
    ("vision", "Vision Arena", RATINGS, "publish", _RATING_WHY),
    ("search", "Search Arena", RATINGS, "publish", _RATING_WHY),
    ("agent", "Agent Arena (IPS)", AGENT_IPS, "skip", "Signed effect, not a bounded percentage or win rate."),
    ("agent_capability", "Agent Capability Index", AGENT_INDEX, UNVERIFIED, "Index construction not stated in the dataset card."),
    ("agent_task_outcome", "Agent Task Outcome Index", AGENT_INDEX, UNVERIFIED, "Index construction not stated in the dataset card."),
)


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
class _BudgetExceeded(Exception):
    """Raised instead of starting a request once the wall-clock budget is gone."""


def _status_text(status: int) -> str:
    return {401: "unknown dataset", 404: "unknown config, split or route",
            422: "invalid parameters", 429: "rate limited", 503: "datasets-server busy"}.get(status, "server error")


def _http_json(url: str, timeout: float) -> Any:
    """GET JSON with a per-request timeout. Raises ``RuntimeError`` on HTTP faults.

    The public ``/rows`` route shares one parser quota per IP; when it is spent
    every page answers 429 and retrying only extends the wait, so the failure is
    surfaced immediately as a diagnostic instead.
    """
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 -- fixed public host
            body = response.read(MAX_RESPONSE_BYTES + 1)
            headers = response.headers
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read(1024).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 -- diagnostics only
            detail = ""
        raise RuntimeError(parser_hint(f"HTTP {exc.code} ({_status_text(exc.code)}): {detail[:200]}",
                                       _quota_used(headers=exc.headers))) from None
    _record_quota(headers)
    if len(body) > MAX_RESPONSE_BYTES:
        raise RuntimeError(f"response larger than {MAX_RESPONSE_BYTES} bytes")
    return json.loads(body.decode("utf-8"))


_QUOTA: dict[str, Any] = {}


def _record_quota(headers: Any) -> None:
    try:
        _QUOTA.update({"used": int(headers.get("X-Used-Quota")), "url": _QUOTA.get("url")})
    except (TypeError, ValueError):
        pass


def _quota_used(*, headers: Any = None) -> int | None:
    if headers is not None:
        try:
            used = int(headers.get("X-Used-Quota"))
        except (TypeError, ValueError):
            return _QUOTA.get("used")
        if str(headers.get("X-Is-Limited", "")).lower() == "true" or used:
            return used
        return None
    return _QUOTA.get("used")


def parser_hint(message: str, quota_used: int | None) -> str:
    """Explain a 429 with the shared parser quota instead of a raw HTML page."""
    if quota_used is None:
        return message
    return (f"datasets-server parser quota exhausted (X-Used-Quota={quota_used}, X-Is-Limited=true); "
            "the quota is shared per IP, so a retry storm only extends the wait")


def quota_snapshot() -> dict[str, Any]:
    """Most recent ``X-Used-Quota`` observed on a ``/rows`` response (diagnostics only)."""
    return dict(_QUOTA)


# --------------------------------------------------------------------------- #
# Transport helpers: allow-listed URLs and the parquet fast path
# --------------------------------------------------------------------------- #
def rows_url(config: str, offset: int = 0, length: int = PAGE_SIZE, split: str = "latest") -> str:
    """Official ``/rows`` JSON URL. Unknown configs are rejected locally."""
    query = urlencode({"dataset": DATASET_ID, "config": _config(config), "split": split,
                       "offset": offset, "length": length})
    return f"{ROWS_ENDPOINT}?{query}"


def parquet_url(config: str, split: str = "latest") -> str:
    """``/rows`` equivalent for the scripted parquet download (no pagination)."""
    query = urlencode({"dataset": DATASET_ID, "config": _config(config), "split": split})
    return f"{PARQUET_ENDPOINT}?{query}"


def parquet_list_url(split: str = "latest") -> str:
    """Scripted file list for the whole dataset (one small JSON document)."""
    return f"{PARQUET_ENDPOINT}?{urlencode({'dataset': DATASET_ID})}"


MAIN_BRANCH = "main"
# Verified live on 2026-12-07: both layouts answer 200 for every published
# config. Used only when the scripted file list itself is unavailable, so a
# rate-limited list endpoint cannot cost the boards.
KNOWN_FILES = {
    "converted": f"https://huggingface.co/datasets/{DATASET_ID}/resolve/refs%2Fconvert%2Fparquet/"
                 "{config}/latest/0000.parquet",
    MAIN_BRANCH: f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/{{config}}/latest-00000-of-00001.parquet",
}


def data_url(config: str, split: str = "latest", files: dict | None = None) -> str:
    """Resolved parquet file URL for one config/split.

    Prefers the URL from the official file list; falls back to the verified
    ``main`` branch path when that list could not be fetched.
    """
    config = _config(config)
    candidates = ([files.get(config)] if files is not None else []) or [KNOWN_FILES[MAIN_BRANCH]]
    for url in candidates:
        if isinstance(url, str) and is_official_url(url):
            return url
    raise LookupError(f"no official parquet file for {config}/{split}")


def known_files(config: str) -> list[str]:
    """Both documented layouts for one config, for the loader to try in order."""
    return [KNOWN_FILES[MAIN_BRANCH].format(config=_config(config)),
            KNOWN_FILES["converted"].format(config=_config(config))]


def parquet_files(fetch_json: Callable[[str, float], Any] | None = None, timeout: float = DEFAULT_TIMEOUT,
                  split: str = "latest") -> dict[str, str]:
    """``config -> resolved URL`` from ``/parquet``; validated against the allow list."""
    payload = (fetch_json or _http_json)(parquet_list_url(split), timeout)
    files = {}
    for item in (payload or {}).get("parquet_files") or ():
        if not isinstance(item, dict) or item.get("split") != split:
            continue
        config, url = item.get("config"), item.get("url")
        if config in CONFIGS and isinstance(url, str) and is_official_url(url):
            files[config] = url
    if not files:
        raise LookupError("the Dataset Server returned no usable parquet files")
    return files


def _config(config: str) -> str:
    if config not in CONFIGS:
        raise ValueError(f"unlisted dataset config: {config!r}")
    return CONFIGS[config]


def is_official_url(url: str) -> bool:
    """True only for the dataset server / parquet file / dataset card hosts."""
    parts = urlsplit(url)
    if parts.scheme != "https":
        return False
    host = parts.hostname or ""
    if host == "datasets-server.huggingface.co":
        return parts.path in ("/rows", "/parquet")
    if ".." in parts.path or "//" in parts.path.lstrip("/"):
        return False
    if host == "huggingface.co":
        head = f"/datasets/{DATASET_ID}/resolve/"
        return (parts.path.startswith(head) and parts.path.endswith(".parquet")
                and parts.path[len(head):].split("/", 1)[0] in ("main", "refs%2Fconvert%2Fparquet"))
    return False


def table_to_rows(loader: Any, url: str) -> list[dict[str, Any]]:
    """Read one parquet file through ``loader`` into plain aggregate rows.

    ``loader`` is any callable ``url -> bytes | DataFrame | pyarrow.Table``;
    the default downloads the resolved file with pandas/pyarrow.
    """
    if not is_official_url(url):
        raise ValueError(f"refusing non-official URL: {url}")
    table = loader(url)
    if isinstance(table, (bytes, bytearray)):
        import io

        import pandas as pd

        table = pd.read_parquet(io.BytesIO(bytes(table)))
    if hasattr(table, "to_pandas"):
        table = table.to_pandas()
    rows = table.to_dict("records") if hasattr(table, "to_dict") else list(table)
    keep = _KEEP_FIELDS + (_RATING_COLUMN, _AGENT_IPS_COLUMN, _AGENT_INDEX_COLUMN)
    return [{key: value for key, value in row.items() if key in keep} for row in rows]


def download_parquet(url: str) -> bytes:
    """Default parquet loader: GET an allow-listed URL with a hard timeout."""
    import urllib.request

    if not is_official_url(url):
        raise ValueError(f"refusing non-official URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DEFAULT_TIMEOUT) as response:  # noqa: S310 -- fixed host
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise RuntimeError(f"response larger than {MAX_RESPONSE_BYTES} bytes")
    return body


# --------------------------------------------------------------------------- #
# Parsing -- pure functions, no I/O
# --------------------------------------------------------------------------- #
def source_result(config: str, *, benchmark: str, metric: str, status: str, url: str | None = None,
                  error: str | None = None, scores: list[dict[str, Any]] | None = None,
                  details: str | None = None, name: str | None = None, **extra: Any) -> dict[str, Any]:
    """One source entry. ``benchmark`` is the matrix row name; ``metric`` the scale."""
    record = {"id": config, "benchmark": benchmark, "url": url or rows_url(config),
              "status": status, "error": error, "metric": metric,
              "release": None, "scores": list(scores or [])}
    record.update(extra)
    record["name"] = name or benchmark
    if details:
        record["details"] = details
    return record


def _score_value(value: Any) -> float | None:
    """A usable aggregate score: a finite number, never a string or a guess."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _row_date(value: Any) -> str | None:
    if isinstance(value, str) and len(value) == _PUBLISH_DATE and value[4] == "-" and value[7] == "-":
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return None
        return value
    return None


def _aggregate_scores(rows: Iterable[dict[str, Any]], *, column: str, nonnegative: bool) -> tuple[list[dict], dict]:
    """Pick the ``overall`` subset and turn it into ``model, vendor, score`` records.

    Rows whose aggregate value is missing or not a finite number are left out
    rather than imputed, and the count is reported in ``diagnostics``. Only
    aggregate fields are read; nothing per battle, prompt or session is kept.
    """
    overall, categories, dates, rejected = [], {}, set(), 0
    for row in rows:
        label = row.get("category")
        label = OVERALL_CATEGORY if label is None else str(label).strip().casefold()
        if label != OVERALL_CATEGORY:
            categories[label or "(blank)"] = categories.get(label or "(blank)", 0) + 1
            continue
        overall.append(row)
        if date := _row_date(row.get("leaderboard_publish_date")):
            dates.add(date)
    by_model: dict[str, list[dict[str, Any]]] = {}
    duplicates = 0
    for row in overall:
        model = row.get("model_name")
        value = _score_value(row.get(column))
        if not isinstance(model, str) or not model.strip() or value is None or (nonnegative and value < 0):
            rejected += 1
            continue
        key = model.strip().casefold()
        bucket = by_model.setdefault(key, [])
        if bucket:
            duplicates += 1
        bucket.append({"model": model.strip(), "vendor": row.get("organization"), "score": value,
                       "date": _row_date(row.get("leaderboard_publish_date"))})
    # One model legitimately appears once. A repeated label with the same value
    # is redundant; a label with two different published ratings is ambiguous
    # and neither value is published.
    scores, ambiguous = [], 0
    for bucket in by_model.values():
        if len({item["score"] for item in bucket}) > 1:
            ambiguous += 1
            continue
        scores.append(bucket[0])
    diagnostics = {"overall_rows": len(overall), "categories": categories, "rejected_rows": rejected,
                   "duplicate_rows": duplicates, "ambiguous_models": ambiguous,
                   "published": max(dates) if dates else None}
    return scores, diagnostics


def _record(row: dict[str, Any], column: str | None = None) -> dict[str, Any] | None:
    """One scored aggregate record from a raw row, or ``None`` when unusable."""
    value = _score_value(row.get(column or _metric_column(row)))
    if value is None or not isinstance(row.get("model_name"), str) or not row["model_name"].strip():
        return None
    return {key: row.get(key) for key in _KEEP_FIELDS if key in row} | {
        "model": row["model_name"].strip(), "score": value}


def _metric_column(row: dict[str, Any]) -> str:
    for column in (_RATING_COLUMN, _AGENT_INDEX_COLUMN, _AGENT_IPS_COLUMN):
        if _score_value(row.get(column)) is not None:
            return column
    return _RATING_COLUMN


def parse_rows(payload: Any, config: str, *, metric: str) -> dict[str, Any]:
    """Validate one ``/rows`` page; the aggregate column schema decides the metric."""
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("response has no rows list")
    if payload.get("partial"):
        raise ValueError("datasets-server flagged the response as partial")
    features = {f.get("name") for f in payload.get("features") or () if isinstance(f, dict)}
    if "model_name" not in features:
        raise ValueError(f"config {config!r} has no model_name column")
    if metric == RATINGS:
        column = _RATING_COLUMN
    elif metric == AGENT_IPS:
        column = _AGENT_IPS_COLUMN
    else:  # an index subset is announced by its schema before any value is read
        column = _AGENT_INDEX_COLUMN
    if column not in features:
        raise ValueError(f"config {config!r} has no {column!r} aggregate column")
    rows, records = [], []
    for item in payload["rows"]:
        row = item.get("row") if isinstance(item, dict) else item
        if not isinstance(row, dict):
            continue
        rows.append(row)
        value = _score_value(row.get(column))
        if value is None or not isinstance(row.get("model_name"), str) or not row["model_name"].strip():
            continue
        record = {key: row.get(key) for key in _KEEP_FIELDS if key in row}
        record.update(model=row["model_name"].strip(), score=value)
        records.append(record)
    return {"rows": rows, "records": records, "column": column,
            "num_rows_total": payload.get("num_rows_total"), "returned": len(payload["rows"])}


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def _row_key(row: dict[str, Any]) -> str:
    """Identity of an aggregate row, independent of page position."""
    return f"{str(row.get('model_name', '')).strip().casefold()}|{str(row.get('category')).strip().casefold()}"


def _collect(source: dict[str, Any], timeout: float, budget: float, deadline: float,
             fetch_json: Callable[[str, float], Any], loader: Callable[[str], Any] | None,
             files: dict[str, str] | None
             ) -> dict[str, Any]:
    """Read one split -- parquet first when possible, JSON ``/rows`` otherwise.

    Returns rows, scored records, the transport used and a status. A parquet
    table is one complete document, so it cannot be half-read; the JSON route
    pages and therefore reports ``truncated`` whenever the traversal stops
    before the advertised end.
    """
    config = source["config"]
    note = None
    if loader is not None:
        attempts = [data_url(config, files=files)] if files else known_files(config)
        for url in attempts:
            try:
                started = time.monotonic()
                rows = table_to_rows(loader, url)
            except Exception as exc:  # noqa: BLE001 -- try the next documented layout
                note = f"parquet unavailable ({type(exc).__name__}: {str(exc)[:120]}); falling back to /rows"
                continue
            return {"rows": rows, "records": [record for record in map(_record, rows) if record],
                    "transport": "parquet", "file": url, "pages": 0, "total": len(rows),
                    "status": "online", "error": None,
                    "column": _metric_column(rows[0]) if rows else None,
                    "latency_ms": round((time.monotonic() - started) * 1000, 1)}
    rows, records = [], []
    seen: set[str] = set()
    meta: dict[str, Any] = {}
    offset = pages = repeated_of = 0
    total: int | None = None
    started = time.monotonic()
    status, error, complete = "online", None, False

    def stop(new_status: str, why: str) -> None:
        nonlocal status, error
        status, error = new_status, why

    while pages < MAX_PAGES:
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            stop("truncated", f"time budget of {budget:g}s exhausted after {pages} page(s)")
            break
        try:
            page = parse_rows(fetch_json(rows_url(config, offset, PAGE_SIZE), min(timeout, remaining)),
                              config, metric=source["metric"])
        except _BudgetExceeded:
            stop("truncated", f"time budget of {budget:g}s exhausted after {pages} page(s)")
            break
        except Exception as exc:  # noqa: BLE001 -- a bad page stops one source, not the fetch
            stop("failed", f"offset {offset}: {type(exc).__name__}: {exc}")
            break
        pages += 1
        meta = {**meta, **{k: v for k, v in page.items() if k not in ("rows", "records")}, "pages": pages}
        if not page["rows"]:  # an offset past the end means the split is complete
            complete = True
            break
        # Rows are kept as served: a label published twice is resolved once, by
        # value, in _aggregate_scores. Deduplicating here would hide the
        # ambiguity the board actually contains.
        fresh_rows = [row for row in page["rows"] if _row_key(row) not in seen]
        seen.update(_row_key(row) for row in fresh_rows)
        rows.extend(fresh_rows)
        records.extend(page["records"])
        repeated_of = 0 if fresh_rows else repeated_of + 1
        offset += page["returned"]
        if isinstance(page["num_rows_total"], int):
            total = page["num_rows_total"]
        # Consecutive identical pages mean the server stopped advancing; the
        # row count alone cannot prove the traversal actually covered them.
        if repeated_of >= REPEAT_TOLERANCE:
            stop("truncated", f"page at offset {offset} repeated earlier rows; stopped to avoid a loop")
            break
        if isinstance(total, int) and offset >= total:
            complete = True
            break
        if repeated_of:  # pages stopped advancing before the advertised end
            status = "truncated"
            error = error or f"page at offset {offset} repeated earlier rows; stopped to avoid a loop"
    else:
        stop("truncated", f"page cap of {MAX_PAGES} reached after {offset} rows")

    # Only a traversal that reached the advertised end is complete. Pages that
    # stop advancing or rows that never arrive leave the board partial.
    if complete and isinstance(total, int) and offset < total:
        complete = False
    if complete and repeated_of:  # reached the count only by repeating pages
        complete = False
    if not complete and status == "online":  # e.g. pages that kept repeating
        status = "truncated"
        error = error or (f"page at offset {offset} repeated earlier rows; stopped to avoid a loop"
                          if repeated_of else
                          f"read {offset} of {total if isinstance(total, int) else '?'} rows")
    return {"rows": rows, "records": records, "transport": "rows", "pages": pages,
            "total": total if isinstance(total, int) else (len(rows) if complete else None),
            "status": "online" if complete else status,
            "error": error, "fallback": note,
            "num_rows_total": meta.get("num_rows_total"), "returned": meta.get("returned"),
            "column": meta.get("column"), "latency_ms": round((time.monotonic() - started) * 1000, 1)}


def _fetch_source(source: dict[str, Any], timeout: float, budget: float, deadline: float,
                  fetch_json: Callable[[str, float], Any], loader: Callable[[str], Any] | None,
                  files: dict[str, str] | None
                  ) -> dict[str, Any]:
    """One source entry: complete read -> values, incomplete read -> diagnostics only."""
    config, metric = source["config"], source["metric"]
    result = _collect(source, timeout, budget, deadline, fetch_json, loader, files)
    complete = result["status"] == "online"
    diagnostics: dict[str, Any] = {"config": config, "split": "latest", "transport": result["transport"],
                                   "pages": result["pages"], "rows": len(result["rows"]),
                                   "total_rows": result["total"], "latency_ms": result["latency_ms"],
                                   "budget_seconds": budget}
    for key in ("num_rows_total", "column", "fallback", "file"):
        if result.get(key) is not None:
            diagnostics[key] = result[key]
    error = result["error"]
    if metric == AGENT_IPS:
        diagnostics.update(_agent_diagnostics(result["records"]))
        diagnostics["aggregate_note"] = ("Signed IPS effects are exported here for inspection only and are "
                                         "never published as a matrix row or used in a ranking.")
        status = "skipped" if complete else result["status"]
        return source_result(config, name=source["name"], benchmark=source["benchmark"], metric=metric,
                             status=status, url=rows_url(config), error=error, scores=[],
                             details=source["details"], diagnostics=diagnostics)

    scores, aggregate = _aggregate_scores(result["rows"], column=result["column"] or _RATING_COLUMN,
                                          nonnegative=metric == AGENT_INDEX)
    diagnostics.update(aggregate)
    diagnostics["models"] = len({item["model"].casefold() for item in scores})
    if metric == AGENT_INDEX:
        status = UNVERIFIED if complete else result["status"]
        diagnostics["unverified"] = "The dataset card does not state how this index is constructed."
        return source_result(config, name=source["name"], benchmark=source["benchmark"], metric=metric,
                             status=status, url=rows_url(config), error=error, scores=[],
                             details=source["details"], release=aggregate["published"], diagnostics=diagnostics)
    if complete and not scores:
        error = f"{config}: no usable {OVERALL_CATEGORY} rating values"
        status = "failed"
        complete = False
    else:
        status = result["status"]
    if not complete:  # a partial board would silently drop the models it missed
        diagnostics["aggregate_note"] = "Ratings are not published from an incomplete source."
        diagnostics["incomplete_models"] = len(scores)
        scores = []
    return source_result(config, name=source["name"], benchmark=source["benchmark"], metric=metric,
                         status=status, url=rows_url(config), error=error, scores=scores,
                         details=source["details"], release=diagnostics["published"], diagnostics=diagnostics)


def _agent_diagnostics(records: list[dict]) -> dict[str, Any]:
    """Sign evidence for Agent IPS rows, so the exclusion is verifiable."""
    overall = [record for record in records
               if str(record.get("category", OVERALL_CATEGORY)).strip().casefold() == OVERALL_CATEGORY]
    values = [record["score"] for record in overall]
    negative = sum(1 for value in values if value < 0)
    dates = {_row_date(record.get("leaderboard_publish_date")) for record in overall}
    dates.discard(None)
    return {
        "sign": "signed" if negative else ("nonnegative_live_rows" if values else "unobserved"),
        "negative_rows": negative, "overall_rows": len(overall),
        "min": min(values) if values else None, "max": max(values) if values else None,
        "published": max(dates) if dates else None,
        "aggregate": [{"model": record["model"], "vendor": record.get("organization"),
                       "score": record["score"], "category": record.get("category")} for record in overall],
    }


def fetch_arena(timeout: float = DEFAULT_TIMEOUT, *, budget: float = DEFAULT_BUDGET,
                fetch_json: Callable[[str, float], Any] | None = None,
                parquet_loader: Any = "auto") -> list[dict[str, Any]]:
    """Fetch the official Arena boards in parallel; one entry per source.

    ``timeout`` bounds a single request, ``budget`` bounds the whole call and
    both are clamped. ``fetch_json(url, remaining)`` / ``parquet_loader(url)``
    can be injected for offline tests. Each split is read from the parquet file
    when that succeeds (one small download instead of up to 114 JSON pages) and
    falls back to the bounded ``/rows`` route otherwise.
    """
    timeout = min(max(float(timeout), 0.05), DEFAULT_TIMEOUT)
    budget = min(max(float(budget), timeout), 8 * DEFAULT_BUDGET)
    fetch = fetch_json or _http_json
    loader = download_parquet if str(parquet_loader) == "auto" else parquet_loader
    deadline = time.monotonic() + budget

    def guarded(url: str, limit: float) -> Any:
        if time.monotonic() >= deadline:
            raise _BudgetExceeded()
        return fetch(url, limit)

    files: dict[str, str] = {}
    if loader is not None:
        try:  # one small JSON document, then a single file per split
            files = parquet_files(guarded, timeout=min(timeout, max(deadline - time.monotonic(), 0.05)))
        except Exception:  # noqa: BLE001 -- the paged route is the documented fallback
            files = {}

    def run(source: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            return _fetch_source(source, timeout, budget, deadline, guarded, loader, files)
        except Exception as exc:  # noqa: BLE001 -- defensive: one source cannot sink the rest
            return source_result(source["config"], name=source["name"], benchmark=source["benchmark"],
                                 metric=source["metric"], status="failed", error=f"{type(exc).__name__}: {exc}",
                                 details=source["details"],
                                 diagnostics={"latency_ms": round((time.monotonic() - started) * 1000, 1)})

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(SOURCES))) as pool:
        results = list(pool.map(run, SOURCES))
    order = {source["config"]: index for index, source in enumerate(SOURCES)}
    return sorted(results, key=lambda item: order.get(item["id"], len(order)))


# --------------------------------------------------------------------------- #
# Reporting / matrix integration
# --------------------------------------------------------------------------- #
def rows_to_observations(results: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Publishable entries -> ``vendor_reports`` observations (no fabricated rows)."""
    from . import vendor_reports
    observations = []
    for entry in results:
        if entry.get("status") != "online" or not entry.get("scores"):
            continue
        label = entry.get("benchmark") or entry["name"]
        benchmark = f"{label}{vendor_reports.ROW_MARKER}{SCOPE}]"
        for item in entry["scores"]:
            score = float(item["score"])
            observations.append({
                "source_id": entry["id"],
                "benchmark": benchmark,
                "raw_benchmark": entry["name"],
                "model": item["model"],
                "raw_model": item["model"],
                "vendor": item.get("vendor") or "",
                "score": score,
                "raw_score": f"{score:.10g}",
                "release_date": item.get("date") or entry.get("release") or "",
                "condition": "",
                "locator": f"{entry['id']}/{OVERALL_CATEGORY}/{item['model']}",
                "url": entry["url"],
            })
    return observations


def verdicts(results: Iterable[dict[str, Any]], min_models: int = 3) -> list[dict[str, Any]]:
    """One explicit decision per source: publish, skip or report as unsupported.

    A rating board is published only when the complete ``overall`` subset was
    read, every value is a positive finite number and at least ``min_models``
    models remain; the absolute rating scale is open above, hence
    ``(no limited)``. Agent IPS and agent indexes are never published, and the
    reason travels with the decision so an aggregation layer cannot guess.
    """
    out = []
    for entry in results:
        diagnostics = entry.get("diagnostics") or {}
        scores = entry.get("scores") or []
        decision = {"id": entry.get("id"), "benchmark": entry.get("benchmark") or entry.get("name"),
                    "metric": entry.get("metric"),
                    "source_status": entry.get("status"), "published": False, "publish": [], "boundary": None,
                    "models": len(scores), "release": entry.get("release"), "reason": None}
        if entry.get("status") != "online":
            decision["reason"] = entry.get("error") or entry.get("details") or f"source is {entry.get('status')}"
        elif entry.get("metric") == RATINGS and scores:
            if len(scores) >= min_models and all(item["score"] > 0 for item in scores):
                decision.update(published=True, publish=list(scores), boundary=OPEN_TAG)
            else:
                decision["reason"] = (f"only {len(scores)} usable model(s), or a non-positive rating; "
                                      "requires at least three positive values")
        else:
            decision["reason"] = diagnostics.get("unverified") or diagnostics.get("aggregate_note") or entry.get("details")
        out.append(decision)
    return out


def observations_to_matrix(frame, results: Iterable[dict[str, Any]]):
    """Merge publishable rows into a matrix copy through ``vendor_reports``.

    Reusing :func:`vendor_reports.merge_into_matrix` keeps evidence, conflict
    handling and the cell format identical to model-card rows. With nothing
    publishable the frame comes back untouched.

    Note: that merge deliberately accepts only scores in ``[0, 100]`` (a
    percentage convention), so an open-scale Arena rating above 100 needs its
    own row. :func:`verdicts` is the authoritative publish decision; callers
    that write rows themselves must use it instead of this helper.
    """
    from . import vendor_reports
    observations = rows_to_observations(results)
    if not observations:
        return frame.copy(), {"observations": 0, "observed_cells": 0, "conflicts": 0}
    merged, info = vendor_reports.merge_into_matrix(frame, observations)
    return merged, {**info, "observations": len(observations)}


def report_conclusions(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """What the boards may be used for, and why anything was left out."""
    results = list(results)
    published = [entry for entry in results if entry.get("status") == "online" and entry.get("scores")]
    agent = [entry for entry in results if entry.get("metric") == AGENT_IPS]
    signed = [entry for entry in agent if (entry.get("diagnostics") or {}).get("sign") == "signed"]
    if signed:
        rationale = ("Agent Arena rows are signed IPS effects (τ̂) relative to the average model; the dataset "
                     "documents no nonnegative transformation, so they are excluded from rankings, matrix rows "
                     "and reports. Diagnostics are preserved for inspection.")
        skip = [entry["id"] for entry in signed]
        mode = "exclude_agent_ips"
    elif agent:
        rationale = ("Agent IPS rows were not observed negative in this fetch, but neither the dataset card nor "
                     "this adapter verifies a nonnegative index scale; they stay excluded.")
        skip = [entry["id"] for entry in agent]
        mode = "unsupported"
    else:
        rationale = "No Agent IPS source was fetched; nothing had to be excluded for sign reasons."
        skip, mode = [], "exclude_agent_ips"
    unverified = [entry["id"] for entry in results if entry.get("status") == UNVERIFIED]
    failed = [entry["id"] for entry in results if entry.get("status") == "failed"]
    truncated = [entry["id"] for entry in results if entry.get("status") == "truncated"]
    boundary = OPEN_TAG if not BOUNDED else "Bounded"
    return {
        "mode": mode,
        "use_for_ranking": bool(published),
        "boundary": boundary,
        "rationale": rationale,
        "published": {entry["id"]: len(entry["scores"]) for entry in published},
        "benchmarks": {entry["id"]: entry.get("benchmark") or entry.get("name") for entry in published},
        "published_counts": sum(len(entry["scores"]) for entry in published),
        "skipped": skip,
        "unverified": unverified,
        "failed": failed,
        "truncated": truncated,
        "diagnostics": {entry["id"]: entry.get("error") or entry.get("details") for entry in results
                        if entry.get("status") != "online"},
    }


def counts(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compact statistics; ``scores`` counts only what would be published."""
    results = list(results)
    published = [entry for entry in results if entry.get("status") == "online" and entry.get("scores")]
    return {
        "sources": len(results),
        "online": len(published),
        "scores": sum(len(entry.get("scores") or ()) for entry in published),
        "models": sum(len({item["model"].casefold() for item in entry.get("scores") or ()}) for entry in published),
        "skipped": sorted(entry["id"] for entry in results if entry.get("status") == "skipped"),
        "unverified": sorted(entry["id"] for entry in results if entry.get("status") == UNVERIFIED),
        "failed": sorted(entry["id"] for entry in results if entry.get("status") == "failed"),
        "truncated": sorted(entry["id"] for entry in results if entry.get("status") == "truncated"),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }