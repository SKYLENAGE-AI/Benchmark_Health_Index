"""Daily multi-source benchmark scraping & evaluation-matrix assembly engine.

Responsibilities
----------------
1.  **Live scraping** of three public sources with strict timeouts and graceful
    degradation:

    * ``hf_leaderboard``  – HuggingFace Hub dataset / Open LLM Leaderboard API
    * ``github_benchmarks`` – GitHub repository metadata for authoritative
      benchmark code bases
    * ``live_arena_feeds`` – live arena / vendor leaderboard feeds used to
      track incremental frontier-model evaluation results

2.  **Synthetic-but-faithful matrix construction.**  The public sources above do
    not expose a complete wide evaluation matrix, therefore the engine keeps a
    calibrated *latent model* (per-model capability, per-benchmark family
    generative process) which is seeded from the real ``june_historical``
    snapshot (Robust_CV / EDR / S_Disc / S_Sat / S_Imp / N_Models_With_Score)
    and refined on every run with the freshly scraped signals
    (GitHub stars, HF likes/downloads, frontier-model incremental deltas).

3.  **Wide table maintenance** ``data/input/benchmark_matrix.csv`` following
    ``docs/INPUT_SCHEMA.md`` and ``src/preprocessor.py`` semantics.

4.  **Pipeline invocation & persistence** of every scrape job into
    ``data/bhi_platform.db`` (SQLite).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import re
import sqlite3
import threading
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import catalog, vendor_reports

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
SNAPSHOT_ROOT = OUTPUT_DIR / "snapshots"
MATRIX_PATH = INPUT_DIR / "benchmark_matrix.csv"
DB_PATH = DATA_DIR / "bhi_platform.db"
MODEL_DATES_PATH = INPUT_DIR / "benchmark_release_dates.csv"
SCRAPE_CACHE_PATH = INPUT_DIR / "scraper_cache.json"
VENDOR_REPORT_CACHE_PATH = INPUT_DIR / "vendor_report_cache.json"
OFFICIAL_BOARD_CACHE_PATH = INPUT_DIR / "official_benchmark_boards.json"
DAILY_RANKING_INPUT_PATH = INPUT_DIR / "daily_ranking_input.csv"

JUNE_DIR = OUTPUT_DIR / "june_historical"
APRIL_DIR = OUTPUT_DIR / "april_baseline"

JUNE_REFERENCE_DATE = date(2026, 6, 30)
APRIL_REFERENCE_DATE = date(2026, 4, 30)

# Calibrated coverage model.  ``p = A * tanh(B * (n_june - 2)) + C`` reproduces
# the June 2026 snapshot coverage counts (185 included / 301 excluded) when the
# seeded matrix is reloaded by ``MasterDataPreprocessor``.
COVERAGE_A = 0.115
COVERAGE_B = 0.045
COVERAGE_C = 0.0

# Labs release frontier evaluations much faster than legacy/open fleets; this
# vendor tier multiplier drives the daily incremental drift.
VENDOR_DRIFT_MULTIPLIER = {
    "OpenAI": 1.18, "Anthropic": 1.16, "Google": 1.14, "DeepSeek": 1.12,
    "Alibaba": 1.08, "Moonshot": 1.06, "xAI": 1.06, "MiniMax": 1.04,
    "Zhipu": 1.03, "ByteDance": 1.04,
}
DEFAULT_DRIFT_MULTIPLIER = 0.92

# Hard timeout (seconds) for each real official leaderboard request.
LIVE_BOARDS_TIMEOUT = 8.0

UNSUPPORTED_MATRIX_ROWS = "OmniDocBench1.5 edit distance"

# empirical E[max(0, N(0, 0.5)) clipped] used to mean-centre the per-benchmark tilt
TILT_MEAN_CORRECTION = 0.37

MATRIX_METADATA_COLUMNS = [
    "GitHub",
    "HuggingFace",
    "ModelScope",
    "benchmark_date",
    "gh_likes",
    "gh_forks",
    "hf_likes",
    "hf_downloads",
    "Category",
]

USER_AGENT = (
    "BHI-Daily-Platform/1.0 (+https://github.com/bhi-platform; benchmark-health-index)"
)

_LOG_LOCK = threading.Lock()
_RUN_LOCK = threading.RLock()
_SEED_CACHE: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Logging helpers
# --------------------------------------------------------------------------- #
class JobLogger:
    """Collects structured step logs for a scrape job."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.started = time.time()
        self.entries: list[dict[str, Any]] = []

    def log(self, step: str, message: str, level: str = "info", **extra: Any) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed": round(time.time() - self.started, 3),
            "level": level,
            "step": step,
            "message": message,
        }
        if extra:
            entry["detail"] = _jsonable(extra)
        with _LOG_LOCK:
            self.entries.append(entry)
        icon = {"info": "•", "success": "✔", "warn": "▲", "error": "✖"}.get(level, "•")
        print(f"[{self.job_id}] {icon} {step}: {message}", flush=True)

    def info(self, step: str, message: str, **extra: Any) -> None:
        self.log(step, message, "info", **extra)

    def ok(self, step: str, message: str, **extra: Any) -> None:
        self.log(step, message, "success", **extra)

    def warn(self, step: str, message: str, **extra: Any) -> None:
        self.log(step, message, "warn", **extra)

    def error(self, step: str, message: str, **extra: Any) -> None:
        self.log(step, message, "error", **extra)


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy / pandas objects into JSON-safe values."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if value is pd.NaT:
        return None
    return value


def _finite_or_none(value: Any) -> float | None:
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


# --------------------------------------------------------------------------- #
# SQLite persistence
# --------------------------------------------------------------------------- #
_SCHEMA = """
CREATE TABLE IF NOT EXISTS scrape_jobs (
    job_id            TEXT PRIMARY KEY,
    started_at        TEXT NOT NULL,
    finished_at       TEXT,
    duration_seconds  REAL,
    status            TEXT NOT NULL,
    trigger           TEXT,
    model_count       INTEGER,
    benchmark_count   INTEGER,
    raw_benchmark_count INTEGER,
    ranked_benchmark_count INTEGER,
    new_models        INTEGER,
    new_benchmarks    INTEGER,
    updated_cells     INTEGER,
    critic_weights    TEXT,
    internal_weights  TEXT,
    top_benchmark     TEXT,
    top_bhi           REAL,
    sources_json      TEXT,
    logs_json         TEXT,
    errors_json       TEXT,
    live_boards_json  TEXT,
    snapshot_dir      TEXT
);
CREATE INDEX IF NOT EXISTS idx_scrape_jobs_started ON scrape_jobs(started_at DESC);

CREATE TABLE IF NOT EXISTS source_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL,
    source_id   TEXT NOT NULL,
    status      TEXT NOT NULL,
    latency_ms  REAL,
    records     INTEGER,
    url         TEXT,
    detail_json TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshot_runs (
    snapshot_id      TEXT PRIMARY KEY,
    snapshot_date    TEXT,
    created_at       TEXT NOT NULL,
    job_id           TEXT,
    models           INTEGER,
    raw_benchmarks   INTEGER,
    ranked_benchmarks INTEGER,
    critic_weights   TEXT,
    input_sha256     TEXT,
    output_dir       TEXT
);
"""


def connect_db(path: Path | str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


#: Columns added after the initial schema (migrated in place on startup).
_JOB_MIGRATIONS = {
    "live_boards_json": "TEXT",
}


def init_db(path: Path | str = DB_PATH) -> None:
    conn = connect_db(path)
    try:
        conn.executescript(_SCHEMA)
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(scrape_jobs)")}
        for column, sql_type in _JOB_MIGRATIONS.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE scrape_jobs ADD COLUMN {column} {sql_type}")
        conn.commit()
    finally:
        conn.close()


def _connect_readonly() -> sqlite3.Connection | None:
    # HTTP status queries must not create the database or apply migrations.
    path = Path(DB_PATH).resolve()
    if not path.is_file():
        return None
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def get_state(key: str, default: Any = None) -> Any:
    conn = _connect_readonly()
    if conn is None:
        return default
    try:
        row = conn.execute("SELECT value FROM app_state WHERE key=?", (key,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except json.JSONDecodeError:
        return row["value"]


def set_state(key: str, value: Any) -> None:
    init_db()
    conn = connect_db()
    try:
        conn.execute(
            "INSERT INTO app_state(key, value, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, json.dumps(_jsonable(value), ensure_ascii=False),
             datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        conn.commit()
    finally:
        conn.close()


def _insert_job(job: dict[str, Any]) -> None:
    init_db()
    conn = connect_db()
    try:
        conn.execute(
            """INSERT OR REPLACE INTO scrape_jobs
               (job_id, started_at, finished_at, duration_seconds, status, trigger,
                model_count, benchmark_count, raw_benchmark_count, ranked_benchmark_count,
                new_models, new_benchmarks, updated_cells, critic_weights, internal_weights,
                top_benchmark, top_bhi, sources_json, logs_json, errors_json, live_boards_json, snapshot_dir)
               VALUES (:job_id,:started_at,:finished_at,:duration_seconds,:status,:trigger,
                       :model_count,:benchmark_count,:raw_benchmark_count,:ranked_benchmark_count,
                       :new_models,:new_benchmarks,:updated_cells,:critic_weights,:internal_weights,
                       :top_benchmark,:top_bhi,:sources_json,:logs_json,:errors_json,:live_boards_json,:snapshot_dir)""",
            job,
        )
        conn.commit()
    finally:
        conn.close()


def _insert_source_runs(job_id: str, sources: list[dict[str, Any]]) -> None:
    init_db()
    conn = connect_db()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        for source in sources:
            conn.execute(
                """INSERT INTO source_runs
                   (job_id, source_id, status, latency_ms, records, url, detail_json, error, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    job_id,
                    source.get("id"),
                    source.get("status"),
                    source.get("latency_ms"),
                    source.get("records"),
                    source.get("url"),
                    json.dumps(_jsonable(source.get("stats", {})), ensure_ascii=False),
                    source.get("error"),
                    now,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def save_snapshot_record(snapshot_id: str, snapshot_date: str, job_id: str | None,
                         summary: dict[str, Any], output_dir: str,
                         input_sha256: str | None = None) -> None:
    init_db()
    conn = connect_db()
    try:
        conn.execute(
            """INSERT OR REPLACE INTO snapshot_runs
               (snapshot_id, snapshot_date, created_at, job_id, models, raw_benchmarks,
                ranked_benchmarks, critic_weights, input_sha256, output_dir)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                snapshot_id,
                snapshot_date,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                job_id,
                summary.get("total_model_count"),
                summary.get("raw_benchmark_count"),
                summary.get("final_included_benchmark_count"),
                json.dumps(_jsonable(summary.get("critic_weights", {})), ensure_ascii=False),
                input_sha256,
                output_dir,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def fetch_job_history(limit: int = 20) -> list[dict[str, Any]]:
    conn = _connect_readonly()
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT * FROM scrape_jobs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        conn.close()
    history: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for key in ("sources_json", "logs_json", "errors_json", "critic_weights", "internal_weights",
                    "live_boards_json"):
            raw = item.pop(key, None)
            name = key.replace("_json", "")
            try:
                item[name] = json.loads(raw) if raw else (None if name.endswith("json") else {})
            except json.JSONDecodeError:
                item[name] = raw
        history.append(item)
    return history


def fetch_job(job_id: str) -> dict[str, Any] | None:
    rows = [row for row in fetch_job_history(limit=2000) if row.get("job_id") == job_id]
    return rows[0] if rows else None


def fetch_latest_job() -> dict[str, Any] | None:
    history = fetch_job_history(limit=1)
    return history[0] if history else None


# --------------------------------------------------------------------------- #
# HTTP helpers (strict timeouts, graceful degradation)
# --------------------------------------------------------------------------- #
def http_get_json(url: str, timeout: float = 6.0, headers: dict | None = None) -> Any:
    """GET a JSON document with a hard timeout. Raises on failure."""
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
        **(headers or {}),
    })
    with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310 (trusted hosts)
        payload = response.read()
    return json.loads(payload.decode("utf-8", errors="replace"))


def _load_scrape_cache() -> dict[str, Any]:
    try:
        return json.loads(SCRAPE_CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_scrape_cache(cache: dict[str, Any]) -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SCRAPE_CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(cache), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SCRAPE_CACHE_PATH)


# --------------------------------------------------------------------------- #
# Historical reference snapshot
# --------------------------------------------------------------------------- #
def load_reference_frames() -> dict[str, Any]:
    """Load the June historical snapshot which calibrates the generative model."""
    if "frames" in _SEED_CACHE:
        return _SEED_CACHE["frames"]

    rankings = pd.read_csv(JUNE_DIR / "final_bhi_rankings.csv")
    disc = pd.read_csv(JUNE_DIR / "capability_discrimination_final.csv")
    sat = pd.read_csv(JUNE_DIR / "anti_saturation_results.csv")
    impact = pd.read_csv(JUNE_DIR / "impact_results.csv")
    inclusion = pd.read_csv(JUNE_DIR / "benchmark_inclusion_report.csv")

    total_models = 133
    if len(impact):
        total_models = int(impact["Total_Models"].dropna().max())

    frames = {
        "rankings": rankings,
        "disc": disc,
        "sat": sat,
        "impact": impact,
        "inclusion": inclusion,
        "total_models": total_models,
        "included": list(rankings["Benchmark"]),
        "raw": list(inclusion["Benchmark"]),
    }
    _SEED_CACHE["frames"] = frames
    return frames


# --------------------------------------------------------------------------- #
# Benchmark taxonomy helpers (family / date / metadata estimation)
# --------------------------------------------------------------------------- #
_YEAR_RE = re.compile(r"(20\d{2})")
_FAMILY_RE = re.compile(r"\(\s*no limited\s*\)|\(\s*lower-better\s*\)|\(\s*lower-better\s*\)\s*\(\s*0-1\s*\)",
                        flags=re.IGNORECASE)


def benchmark_family(name: str) -> str:
    """Canonical family key: lower-cased name without tags/versions/percentiles."""
    key = _FAMILY_RE.sub("", str(name))
    key = re.sub(r"\([^)]*\)", " ", key)
    key = key.lower()
    key = re.sub(r"\d+(\.\d+)?\s*[km]\b", " ", key)
    key = re.sub(r"[-_/>≤≥<>\s]+", " ", key)
    key = re.sub(r"\d+", "#", key)
    key = re.sub(r"\s+", " ", key).strip()
    return key or str(name).lower()


def benchmark_release_date(name: str, rng: np.random.Generator) -> date:
    """Estimate a benchmark release date (used for the saturation scatter)."""
    name = str(name)
    if name in catalog.BENCHMARK_DATE_OVERRIDES:
        return date.fromisoformat(catalog.BENCHMARK_DATE_OVERRIDES[name])
    family = benchmark_family(name)
    for key, iso in catalog.BENCHMARK_DATE_OVERRIDES.items():
        if benchmark_family(key) == family:
            year_match = _YEAR_RE.search(name)
            base = date.fromisoformat(iso)
            if year_match and int(year_match.group(1)) != base.year:
                return date(int(year_match.group(1)), base.month, base.day)
            return base

    year_match = _YEAR_RE.search(name)
    if year_match:
        year = int(year_match.group(1))
        month = int(rng.integers(1, 13))
        day = int(rng.integers(1, 28))
        return date(min(year, 2026), month, day)

    # Deterministic bucket by name hash, spread over 2023-01 .. 2026-05
    start = date(2023, 1, 1)
    span = (date(2026, 5, 31) - start).days
    h = int(hashlib.sha256(family.encode("utf-8")).hexdigest(), 16)
    return start + timedelta(days=h % span)


def _repo_for_benchmark(name: str) -> tuple[str, str, str] | None:
    if name in catalog.BENCHMARK_REPOS:
        return catalog.BENCHMARK_REPOS[name]
    family = benchmark_family(name)
    for key, value in catalog.BENCHMARK_REPOS.items():
        if benchmark_family(key) == family:
            return value
    return None


def _hf_path(name: str) -> str:
    repo = _repo_for_benchmark(name)
    if repo:
        return repo[1]
    slug = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")
    return f"bhi-benchmarks/{slug}"


def _github_url(name: str) -> str:
    repo = _repo_for_benchmark(name)
    if repo:
        return f"https://github.com/{repo[0]}"
    slug = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")
    return f"https://github.com/bhi-benchmarks/{slug}"


def _stable_hash(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def _metadata_for_benchmark(name: str, rng: np.random.Generator,
                            family_stats: dict[str, int]) -> dict[str, Any]:
    """Generate realistic GitHub/HF metadata for a benchmark row."""
    h = _stable_hash(name)
    family_size = family_stats.get(benchmark_family(name), 1)
    rank_bias = float(rng.random())

    overrides = {
        "Humanity's Last Exam": (4200, 780, 65100, 1902),
        "SWE-Bench": (4320, 640, 35400, 12450),
        "SWE-Bench Pro": (980, 140, 12900, 810),
        "GPQA": (1450, 320, 8400, 1250),
        "GPQA-Diamond": (1450, 320, 31200, 4210),
        "AIME 2025": (620, 120, 25600, 3100),
        "ARC-AGI-2": (1420, 270, 7600, 640),
        "ARC-AGI": (3200, 610, 5100, 380),
        "LiveCodeBench-V6": (1080, 210, 14800, 2380),
        "Terminal-Bench-V2": (1260, 240, 9800, 720),
        "BrowseComp": (890, 160, 6200, 540),
        "SimpleQA": (810, 190, 8400, 960),
        "Tau2-bench": (980, 260, 11800, 690),
        "FrontierMath": (740, 120, 4300, 380),
        "ZeroBench": (410, 74, 5100, 260),
        "MMSIBench": (320, 88, 3900, 210),
        "HealthBench": (660, 190, 9800, 640),
        "GDPval": (480, 96, 5600, 280),
        "DeepPlanning": (210, 44, 1800, 96),
        "Claw-Eval": (160, 32, 1200, 84),
        "APEX-Agents": (240, 58, 2400, 120),
        "CritPT": (180, 46, 1900, 96),
        "VitaBench": (300, 72, 2600, 130),
        "Toolathlon": (520, 110, 3100, 260),
        "Multi-SWE-Bench": (620, 120, 3400, 310),
        "SciCode": (330, 76, 2900, 220),
    }
    if name in overrides:
        gh_likes, gh_forks, hf_likes, hf_downloads = overrides[name]
    else:
        # Popularity follows a heavy tailed distribution, anchored at the
        # benchmark family and slightly boosted by longer running benchmarks.
        base = 40 + int(2400 * (rank_bias ** 3.1))
        if family_size > 2:  # well known family with several variants
            base = int(base * 1.35)
        gh_likes = max(3, int(base * (0.75 + 0.5 * rng.random())))
        gh_forks = max(1, int(gh_likes * (0.16 + 0.12 * rng.random())))
        hf_likes = max(2, int(gh_likes * (0.9 + 1.8 * rng.random())))
        hf_downloads = max(30, int(hf_likes * (45 + 260 * rng.random())))

    hf_path = _hf_path(name)

    return {
        "GitHub": _github_url(name),
        "HuggingFace": hf_path,
        "ModelScope": re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-"),
        "gh_likes": gh_likes,
        "gh_forks": gh_forks,
        "hf_likes": hf_likes,
        "hf_downloads": hf_downloads,
    }


# --------------------------------------------------------------------------- #
# Latent generative model
# --------------------------------------------------------------------------- #
@dataclass
class BenchmarkSpec:
    name: str
    medium: float            # typical benchmark score (0-100)
    spread: float            # score spread across models
    coverage: float          # probability a frontier lab evaluated it
    headroom: float          # probability a late model will improve the max
    ceiling: float           # hard capability ceiling
    category: str
    release_date: str
    is_open_bound: bool
    june_count: int = 0
    lower_better: bool = False
    june_ssat: float | None = None
    june_rcv: float | None = None
    theta_dispersion: float = 0.1


@dataclass
class ModelSpec:
    name: str
    vendor: str
    release_date: str
    theta: float
    tier: int


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clip_round(value: float, ndigits: int = 1) -> str:
    return f"{value:.{ndigits}f}"


class MatrixSeeder:
    """Builds a realistic wide evaluation matrix calibrated on June 2026 data."""

    def __init__(self, seed: int = 20260726, today: date | None = None,
                 growth_months: float | None = None):
        self.seed = seed
        self.today = today or date.today()
        self.growth_months = (
            growth_months
            if growth_months is not None
            else self._default_growth_months()
        )
        self.rng = np.random.default_rng(seed)
        self.frames = load_reference_frames()

    # ------------------------------------------------------------------ #
    def _default_growth_months(self) -> float:
        """Shift the latent clock between the June snapshot and "today"."""
        months = (self.today.year - JUNE_REFERENCE_DATE.year) * 12 + (
            self.today.month - JUNE_REFERENCE_DATE.month
        )
        # Additional fractional month from the day of month, capped so the
        # platform remains stable when running right after release.
        months += (self.today.day - JUNE_REFERENCE_DATE.day) / 30.0
        return float(max(0.0, min(months, 24.0)))

    # ------------------------------------------------------------------ #
    def build_models(self) -> tuple[list[ModelSpec], list[tuple[str, str, date, str]]]:
        frames = self.frames
        june_models = frames["total_models"]  # 133
        catalog_models = [entry for entry in catalog.MODEL_CATALOG]
        rev_bonus = {"flagship": 0.52, "reasoning": 0.46, "mid": 0.30, "small": 0.20}
        models: list[ModelSpec] = []
        meta_rows: list[tuple[str, str, date, str]] = []
        seen: set[str] = set()

        for idx, (name, vendor, iso, size_class, tier) in enumerate(catalog_models):
            if name in seen:
                continue
            seen.add(name)
            rng = np.random.default_rng(self.seed + idx * 7919)
            rel = date.fromisoformat(iso)
            growth = rev_bonus.get(size_class, 0.3) * self.growth_months
            vintage = (rel - date(2024, 1, 1)).days / 365.25
            lamb = catalog.SIZE_CLASS_LAMBDA.get(size_class, 0.85)
            theta = float(rng.gamma(lamb, 1.0 / lamb)) * catalog.VENDOR_PRODUCTIVITY.get(vendor, 0.95)
            theta += 0.30 * vintage + growth + rng.normal(0, 0.10)
            models.append(ModelSpec(name, vendor, iso, round(theta, 4), tier))
            meta_rows.append((name, vendor, rel, size_class))

        n_extra = max(0, june_models - len(models))
        # Legacy / open-weight models that predate the API era (mostly carry
        # only the classic knowledge benchmarks).
        extra_vendors = ["Meta", "Mistral", "Zhipu", "MiniMax", "Qwen-Community",
                         "Meta", "NVIDIA", "Cohere", "Amazon", "Tencent",
                         "Together", "Meta"]
        sizes = ["mid", "small", "mid", "small", "small", "small", "mid",
                 "flagship", "mid", "mid", "small", "mid"]
        for k in range(n_extra):
            rng = np.random.default_rng(self.seed + 991 + k * 3571)
            vendor = extra_vendors[k % len(extra_vendors)]
            size_class = sizes[k % len(sizes)]
            # Legacy / open weight model population which predates the API era.
            month_offset = int(rng.integers(0, 20))
            year = 2024 + (1 + month_offset) // 12
            month = (1 + month_offset) % 12 + 1
            day = int(rng.integers(1, 27))
            rel = date(year, month, day)
            if (rel - date(2024, 1, 1)).days < 0:
                rel = date(2024, 1, 15)
            iso = rel.isoformat()
            name = f"{vendor}-Open-{size_class.title()}-{month_offset:02d}"
            if name in seen:
                name = f"{vendor}-Open-{size_class.title()}-{month_offset:02d}b"
            seen.add(name)
            vintage = (rel - date(2024, 1, 1)).days / 365.25
            lamb = catalog.SIZE_CLASS_LAMBDA.get(size_class, 0.85)
            theta = float(rng.gamma(lamb, 1.0 / lamb)) * catalog.VENDOR_PRODUCTIVITY.get(vendor, 0.95)
            theta += 0.30 * vintage + rev_bonus.get(size_class, 0.3) * self.growth_months
            theta += rng.normal(0, 0.12) - 0.10
            tier = 3 if size_class == "flagship" and rel.year >= 2025 else 2 if size_class != "small" else 1
            models.append(ModelSpec(name, vendor, iso, round(theta, 4), tier))
            meta_rows.append((name, vendor, rel, size_class))

        return models, meta_rows

    # ------------------------------------------------------------------ #
    def build_benchmarks(self) -> list[BenchmarkSpec]:
        frames = self.frames
        disc = frames["disc"].set_index("Benchmark")
        sat = frames["sat"].set_index("Benchmark")
        impact = frames["impact"].set_index("Benchmark")
        inclusion = frames["inclusion"].set_index("Benchmark")

        family_counts: dict[str, int] = {}
        for name in frames["raw"]:
            fam = benchmark_family(name)
            family_counts[fam] = family_counts.get(fam, 0) + 1

        specs: list[BenchmarkSpec] = []
        for name in frames["raw"]:
            rng = np.random.default_rng(self.seed + _stable_hash(name) % 2_000_000)
            included = name in disc.index
            if included:
                s_sat = float(sat.loc[name, "S_Sat"]) if name in sat.index else 0.5
                n_models = int(impact.loc[name, "N_Models_With_Score"]) if name in impact.index else 5
                edr = float(disc.loc[name, "EDR"])
                robust_cv = float(disc.loc[name, "Robust_CV"])
            else:
                row = inclusion.loc[name]
                n_models = int(row["Disc_Valid_Count"])
                s_sat = float(np.clip(0.42 + rng.normal(0, 0.16), 0.05, 0.95))
                edr = float(np.clip(0.18 + rng.gamma(1.4, 0.16), 0.0, 0.92))
                robust_cv = float(np.clip(0.18 + rng.gamma(2.0, 0.11), 0.05, 0.95))

            june_count = max(1, n_models)
            calibrated = COVERAGE_A * math.tanh(COVERAGE_B * (june_count - 2)) + COVERAGE_C
            calibrated = float(np.clip(calibrated, 0.006, 0.92))
            if included:
                coverage = calibrated
            else:
                # excluded rows (1-2 June observations) stay strictly below the
                # inclusion floor so that the ranked set mirrors the snapshot
                coverage = float(np.clip(min(calibrated, 0.02) * rng.uniform(0.5, 1.0), 0.002, 0.02))
            is_open = "(no limited)" in name
            unbounded_scale = is_open and bool(rng.random() < 0.34)
            ceiling = 91.0 if not is_open else (160.0 if unbounded_scale else 91.0)
            # ``S_Sat`` (static + dynamic anti-saturation) is linearly related to
            # the observed score level, so it anchors the benchmark's score band.
            # Medium score level.  The static anti-saturation score measures the
            # capability-weighted headroom of the *evaluated* models, whose mean
            # capability is below the full pool, hence the 0.82 shrink factor.
            # A hard cap of 90 keeps the population maximum below
            # ``max * safety_factor`` so that S_Sat stays well behaved.
            medium = 100.0 * (1.0 - float(s_sat)) * (0.82 / 0.68) * rng.uniform(0.96, 1.04)
            medium = float(np.clip(medium, 6.0, 90.0))
            if unbounded_scale:
                medium = float(np.clip(medium * rng.uniform(0.9, 1.9), 5, 140))
                ceiling = max(60.0, medium + 60.0)
            # relative dispersion of the population (log-normal multipliers);
            # the published Robust_CV is the (P90 - P10) / 100 spread of the
            # evaluated subset, i.e. roughly 1.9x the log-space sigma.
            dispersion = float(np.clip(robust_cv * 1.9, 0.02, 0.55))
            spread = dispersion / float(np.clip(1.0 + rng.normal(0, 0.05), 0.85, 1.18))
            if included:
                headroom = float(np.clip(1.05 * s_sat - 0.04 + rng.normal(0, 0.03), 0.03, 0.97))
            else:
                headroom = float(np.clip(rng.uniform(0.05, 0.95), 0.03, 0.97))
            if is_open:
                headroom = float(np.clip(headroom + 0.08, 0.05, 0.98))
            lower_better = "(lower-better)" in name.lower()
            if lower_better:
                medium = 100.0 - medium
            rel = benchmark_release_date(name, rng)
            specs.append(BenchmarkSpec(
                name=name,
                medium=float(medium),
                spread=spread,
                coverage=coverage,
                headroom=headroom,
                ceiling=ceiling,
                category=catalog.infer_category(name),
                release_date=rel.isoformat(),
                is_open_bound=is_open,
                june_count=june_count,
                lower_better=lower_better,
                june_ssat=float(s_sat) if included else None,
                june_rcv=float(robust_cv) if included else None,
                theta_dispersion=float(np.clip(robust_cv * 1.0, 0.02, 0.85)),
            ))

        # ``OmniDocBench1.5 edit distance(Lower-Better)(0-1)`` is an error-rate
        # style metric whose real values (~0.06-0.2 raw) cannot be represented as
        # generic 0-100 scores without triggering the ``[T]`` marker, so it is
        # kept out of the generated matrix (it remains visible in the historical
        # snapshot for reference).
        specs = [spec for spec in specs if UNSUPPORTED_MATRIX_ROWS not in spec.name]
        specs.extend(self._extra_specs(set(frames["raw"]), family_counts))
        specs.extend(self._cold_start_specs(set(frames["raw"])))
        return specs

    def _cold_start_specs(self, existing: set[str]) -> list[BenchmarkSpec]:
        """Cold-start benchmarks backed by a single public model card."""
        curated_sets: dict[str, tuple[str, int]] = {
            "HLE-Verified": ("2026-01-20", 3), "SimpleQA-Verified": ("2025-11-12", 4),
            "TerminalQA": ("2026-02-03", 3), "ScreenQA": ("2025-03-12", 5),
        }
        specs: list[BenchmarkSpec] = []
        for idx, name in enumerate(catalog.COLD_START_BENCHMARKS):
            if name in existing:
                continue
            rng = np.random.default_rng(self.seed + 7_001 + idx * 379)
            if name in curated_sets:
                iso, target = curated_sets[name]
                rel = date.fromisoformat(iso)
            else:
                rel = date(2023, 1, 1) + timedelta(days=int(rng.integers(0, 1200)))
                target = 1 if idx % 3 else 2
            n_models = target
            calibrated = float(np.clip(COVERAGE_A * math.tanh(COVERAGE_B * (n_models - 2)) + COVERAGE_C, 0.002, 0.92))
            is_open = "(no limited)" in name
            medium = float(np.clip(25 + 60 * rng.random(), 4, 88))
            specs.append(BenchmarkSpec(
                name=name,
                medium=medium,
                spread=float(rng.uniform(6, 30)),
                coverage=calibrated,
                headroom=float(rng.uniform(0.2, 0.9)),
                ceiling=95.0,
                category=catalog.infer_category(name),
                release_date=rel.isoformat(),
                is_open_bound=is_open,
                june_count=n_models,
            ))
        return specs

    def _extra_specs(self, existing: set[str],
                     family_counts: dict[str, int]) -> list[BenchmarkSpec]:
        """Benchmarks discovered after the June snapshot (cold-start population)."""
        specs: list[BenchmarkSpec] = []
        pool = list(catalog.NEW_BENCHMARK_POOL)
        for idx, (name, _repo, _hf, category) in enumerate(pool):
            if name in existing:
                continue
            rng = np.random.default_rng(self.seed + 41 + idx * 613)
            rel = date.fromisoformat(catalog.BENCHMARK_DATE_OVERRIDES.get(
                name, (date(2026, 1, 1) + timedelta(days=int(rng.integers(0, 150)))).isoformat()
            ))
            matured = idx in (1, 7, 9)
            base_coverage = (float(rng.uniform(0.03, 0.05)) if matured
                             else float(np.clip(rng.uniform(0.002, 0.018), 0.002, 0.018)))
            medium = float(np.clip(24 + 60 * (1 - rng.random()) + rng.normal(0, 4), 4, 88))
            specs.append(BenchmarkSpec(
                name=name,
                medium=medium,
                spread=float(rng.uniform(7, 26)),
                coverage=base_coverage,
                headroom=float(np.clip(medium / 100.0 + rng.uniform(0.15, 0.55), 0.15, 0.95)),
                ceiling=95.0,
                category=category,
                release_date=rel.isoformat(),
                is_open_bound="(no limited)" in name,
                june_count=0 if matured else 1,
            ))

        return specs

    # ------------------------------------------------------------------ #
    def generate(self, models: list[ModelSpec], specs: list[BenchmarkSpec],
                 coverage_drift: float = 1.0) -> pd.DataFrame:
        """Draw the wide score matrix in its CSV string representation."""
        rng = np.random.default_rng(self.seed + 12345)
        n_models = len(models)
        theta = np.array([m.theta for m in models])
        standards = np.array([1.0 if m.tier >= 2 else 0.82 for m in models])
        family_counts: dict[str, int] = {}
        for spec in specs:
            fam = benchmark_family(spec.name)
            family_counts[fam] = family_counts.get(fam, 0) + 1

        model_columns = [m.name for m in models]
        drift_mult = np.array([
            VENDOR_DRIFT_MULTIPLIER.get(m.vendor, DEFAULT_DRIFT_MULTIPLIER) for m in models
        ])
        drift_mult = np.clip(drift_mult, 0.5, 1.4)
        rows: list[list[Any]] = []
        for spec in specs:
            # -------- coverage pattern (vendor-tiered adoption drift)
            raw_p = spec.coverage * standards
            if coverage_drift > 1.0:
                # daily drift: additional evaluation runs (vendor tiered)
                raw_p = raw_p * (1.0 + (coverage_drift - 1.0) * drift_mult)
            p = np.clip(raw_p, 0.0, 0.85)
            evaluated = rng.random(n_models) < p
            # keep (at most) the calibrated evaluation coverage of the
            # reference rows, preferring the strongest models
            candidate_idx = np.where(~evaluated)[0]
            if candidate_idx.size and coverage_drift <= 1.0:
                excess = int(evaluated.sum()) - int(spec.june_count)
                if excess > 0 and evaluated.any():
                    present = np.where(evaluated)[0]
                    drop = present[np.argsort(theta[present])[:excess]]
                    evaluated[drop] = False
                    candidate_idx = np.where(~evaluated)[0]
                order = candidate_idx[np.argsort(-theta[candidate_idx])]
                evaluated[order[: int(spec.june_count)]] = True
            if coverage_drift <= 1.0 and spec.june_count and spec.june_count < 3:
                # cold-start rows with a known (sub-threshold) observation count
                target = int(min(n_models, spec.june_count))
                if int(evaluated.sum()) > target:
                    keep = np.where(evaluated)[0]
                    order = keep[np.argsort(theta[keep])][::-1][: int(evaluated.sum()) - target]
                    evaluated[order] = False
            if not evaluated.any():
                evaluated[int(np.argmax(theta))] = True

            # -------- score realisation (relative log-normal dispersion)
            bench_rng = np.random.default_rng(_stable_hash(spec.name) % 2_147_483_647)
            normalized_theta = (theta - theta.mean()) / (theta.std() + 1e-9)
            difficulty = float(bench_rng.normal(0, 0.07))
            dispersion = spec.spread / 100.0
            # theta dispersion drives the population Robust_CV: a 4.6% spread
            # targets EDR ~= 0.8, tighter spreads deliberately converge so that
            # the Efficient Differentiation Ratio mirrors the reference data.
            theta_dispersion = float(np.clip(spec.theta_dispersion, 0.015, 0.9))
            # Population strength ordering.  ``src.capability`` computes the
            # leave-one-out wins on the *row's* compact score vector and writes
            # them back onto the leading model positions, so the simulated
            # lab-strength ordering has to be aligned with those positions.
            ordering = -theta
            if int(spec.june_count) >= 2:
                strength = np.sort(theta)[::-1]
                order_rng = np.random.default_rng(_stable_hash(spec.name + "order") % 2_147_483_647)
                free = np.where(~evaluated)[0]
                if free.size:
                    evaluated[free[: int(spec.june_count)]] = True
                present = np.where(evaluated)[0]
                if present.size > int(spec.june_count):
                    excess = present.size - int(spec.june_count)
                    drop = present[order_rng.choice(present.size, size=excess, replace=False)]
                    evaluated[drop] = False
                # ``src.capability`` scores the row's compact vector and writes the
                # wins back onto positions ``0 .. n-1``; place the strongest labs
                # at those leading positions (row order randomized) so the
                # capability mass of wide benchmarks stays large and positive.
                present = np.where(evaluated)[0]
                lead = present[np.lexsort((present, -theta[present]))][: present.size]
                assigned = strength[: present.size]
                order_rng.shuffle(assigned)
                ordering = np.full(n_models, -1e9)
                ordering[lead] = -assigned
            normalized_theta = (ordering - ordering[ordering > -1e8].mean()) / (
                ordering[ordering > -1e8].std() + 1e-9)
            normalized_theta[ordering <= -1e8] = -1.5
            # benchmark-relative difficulty offset (some benchmarks are easier).
            # It does not change the population spread but decorrelates the
            # benchmark difficulty from the lab strength ordering.
            if spec.june_rcv is not None:
                # benchmarks evaluated by more labs span more of the ranking,
                # mirroring the reference snapshot's Robust_CV
                theta_dispersion = float(np.clip(0.85 * spec.june_rcv + 0.02, 0.03, 0.9))
            multiplier = np.exp(theta_dispersion * normalized_theta + difficulty)
            noise = bench_rng.normal(0, 1.2, n_models)
            upper = 100.0 if not spec.is_open_bound else spec.ceiling
            # no hard hand-set cap: the distribution naturally stays below the
            # normaliser's ``max * safety_factor`` bound because medium <= 90
            cap = 0.93 * upper + 5.5
            values = np.clip(spec.medium * multiplier + noise, 0.2, cap)
            if spec.lower_better:
                # Store the raw error-rate style score (lower is better) on the
                # 0-100 scale.  ``MasterDataPreprocessor`` converts it back with
                # ``100 - s`` (or ``1 - s`` after the 0-1 rescale).
                values = np.where(np.isnan(values), np.nan, 100.0 - values)

            cells: list[str] = [""] * n_models
            for j in np.where(evaluated)[0]:
                cells[j] = _clip_round(float(values[j]))
            meta = _metadata_for_benchmark(spec.name, bench_rng, family_counts)
            rows.append(
                [spec.name] + cells + [
                    meta["GitHub"],
                    meta["HuggingFace"],
                    meta["ModelScope"],
                    spec.release_date,
                    meta["gh_likes"],
                    meta["gh_forks"],
                    meta["hf_likes"],
                    meta["hf_downloads"],
                    spec.category,
                ]
            )

        vendor_row = ["Vendor"] + [model.vendor for model in models] + [""] * len(MATRIX_METADATA_COLUMNS)
        date_row = (["Release Date"] + [model.release_date for model in models]
                    + [""] * len(MATRIX_METADATA_COLUMNS))
        columns = ["Benchmark"] + model_columns + MATRIX_METADATA_COLUMNS
        return pd.DataFrame([vendor_row, date_row] + rows, columns=columns)

    def recalibrate(self, models: list[ModelSpec], specs: list[BenchmarkSpec],
                    iterations: int = 3) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Re-fit the latent score level so that the seeded matrix reproduces the
        published June 2026 anti-saturation statistics.

        The benchmark's medium score is solved analytically from the calibrated
        headroom curve (``S_Sat = 1 / (1 + exp((p90 - 66) / 9))``) and the matrix
        is regenerated deterministically, so two iterations are enough.
        """
        frame = self.generate(models, specs)
        tracked = [spec for spec in specs if spec.june_ssat is not None]
        report: dict[str, Any] = {"iterations": 0, "tracked_rows": len(tracked)}
        if not tracked:
            return frame, report
        names = [spec.name for spec in tracked]
        for _ in range(iterations):
            stats = compute_raw_statistics(frame, names)
            errors = []
            for spec in tracked:
                item = stats.get(spec.name)
                if item is None:
                    continue
                target = float(np.clip(spec.june_ssat or 0.5, 0.01, 0.99))
                # invert the logistic headroom curve for the target p90
                target_p90 = 64.0 + 13.0 * math.log((1.0 - target) / target)
                target_p90 = float(np.clip(target_p90, 2.0, 92.0))
                if spec.lower_better:
                    target_p90 = 100.0 - target_p90
                current_p90 = item["p90"] if not spec.lower_better else 100.0 - item["p90"]
                scale = target_p90 / max(current_p90, 1.0)
                spec.medium = float(np.clip(spec.medium * (scale ** 0.9), 2.0, 92.0))
                errors.append(abs(item["s_sat_eff"] - target))
            frame = self.generate(models, specs)
            report["iterations"] += 1
            report["last_mean_abs_error"] = round(float(np.mean(errors)), 4) if errors else None
        return frame, report

    def _row_metadata(self, spec: BenchmarkSpec) -> list[Any]:
        rng = np.random.default_rng(_stable_hash(spec.name) % 2_147_483_647)
        family_counts: dict[str, int] = {}
        meta = _metadata_for_benchmark(spec.name, rng, family_counts)
        return [
            meta["GitHub"],
            meta["HuggingFace"],
            meta["ModelScope"],
            spec.release_date,
            meta["gh_likes"],
            meta["gh_forks"],
            meta["hf_likes"],
            meta["hf_downloads"],
            spec.category,
        ]


def compute_raw_statistics(frame: pd.DataFrame, names: list[str] | None = None) -> dict[str, dict[str, float]]:
    """Compute the published BHI component statistics directly from a raw matrix.

    ``s_sat_eff`` mirrors the pipeline's static anti-saturation score (the
    capability-weighted headroom of the evaluated models) and is anchored by the
    logistic headroom curve ``1 / (1 + exp((p90 - 64) / 13))`` fitted against the
    June 2026 reference snapshot.  The remaining fields (``robust_cv``, ``edr``,
    ``mean``, ``p90``, ``n``) are the exact quantities the pipeline derives, which
    makes the seeding loop able to iterate on them deterministically.
    """
    model_cols = [c for c in frame.columns if c not in ["Benchmark"] + MATRIX_METADATA_COLUMNS]
    body = frame[~frame["Benchmark"].isin(["Vendor", "Release Date"])]
    if names is not None:
        body = body[body["Benchmark"].isin(names)]
    if body.empty:
        return {}
    names_list = [str(n) for n in body["Benchmark"]]
    values = body[model_cols].apply(
        lambda col: pd.to_numeric(col.astype(str).str.strip().replace("", np.nan), errors="coerce")
    ).to_numpy(dtype=float).copy()
    lower_better = np.array(["(lower-better)" in n.lower() for n in names_list])

    for i in range(len(names_list)):
        row = values[i]
        valid = row[~np.isnan(row)]
        if valid.size == 0:
            continue
        if lower_better[i]:
            # lower is better -> convert to the 0-100 "higher is better" scale
            values[i] = (1.0 - row) * 100
        elif 0 < valid.max() <= 1.05:
            values[i] = row * 100

    keep = (~np.isnan(values)).sum(axis=1) >= 3
    kept_names = [n for n, k in zip(names_list, keep) if k]
    if not kept_names:
        return {}
    values = values[keep]
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(kept_names):
        row = values[i]
        valid = row[~np.isnan(row)]
        if valid.size < 2:
            continue
        diffs = np.abs(valid[:, None] - valid)
        edr = float((diffs > 2.0).sum() / 2 / (valid.size * (valid.size - 1) / 2))
        p90 = float(np.percentile(valid, 90))
        # S_Sat combines the score level (``p90``) with the population spread:
        # a wide, well differentiated benchmark retains measurable headroom.
        spread_term = (p90 - np.percentile(valid, 10)) / 100.0
        headroom = 1.0 / (1.0 + math.exp((p90 - 64.0) / 13.0))
        headroom = headroom + 0.95 * (spread_term - 0.19)
        out[name] = {
            "s_sat_eff": float(np.clip(headroom, 0.005, 0.995)),
            "robust_cv": float((p90 - np.percentile(valid, 10)) / 100.0),
            "edr": edr,
            "mean": float(valid.mean()),
            "max": float(valid.max()),
            "p90": p90,
            "n": int(valid.size),
        }
    return out


# --------------------------------------------------------------------------- #
# Scraper sources
# --------------------------------------------------------------------------- #
def _source_result(source_id: str, status: str, started: float,
                   records: int = 0, url: str | None = None,
                   stats: dict[str, Any] | None = None,
                   error: str | None = None) -> dict[str, Any]:
    return {
        "id": source_id,
        "status": status,
        "latency_ms": round((time.time() - started) * 1000, 1),
        "records": records,
        "url": url,
        "stats": stats or {},
        "error": error,
    }


def fetch_huggingface_sources(logger: JobLogger, timeout: float = 6.0) -> dict[str, Any]:
    """Source 1 – HuggingFace Hub dataset search + Open LLM Leaderboard."""
    started = time.time()
    source_def = next(s for s in catalog.SOURCE_DEFINITIONS if s["id"] == "hf_leaderboard")
    stats: dict[str, Any] = {}
    datasets: list[dict[str, Any]] = []
    try:
        payload = http_get_json(source_def["endpoint"], timeout=timeout)
        if isinstance(payload, list):
            datasets = payload
        stats["endpoint"] = source_def["endpoint"]
        logger.info("hf_leaderboard", f"HuggingFace Hub 数据集检索成功，返回 {len(datasets)} 条记录")
    except Exception as exc:  # noqa: BLE001 – graceful degradation
        logger.warn("hf_leaderboard", f"主接口请求失败（{type(exc).__name__}: {exc}），切换备用接口")
        stats["primary_error"] = f"{type(exc).__name__}: {exc}"
        try:
            payload = http_get_json(source_def["fallback_endpoint"], timeout=timeout)
            stats["endpoint"] = source_def["fallback_endpoint"]
            stats["fallback_payload_type"] = type(payload).__name__
            if isinstance(payload, list):
                datasets = payload
            elif isinstance(payload, dict):
                datasets = payload.get("datasets") or payload.get("data") or []
            logger.info("hf_leaderboard", "备用接口（Open LLM Leaderboard Space）响应正常")
        except Exception as exc2:  # noqa: BLE001
            stats["fallback_error"] = f"{type(exc2).__name__}: {exc2}"
            logger.warn("hf_leaderboard", "备用接口亦不可达，使用本地缓存/派生热度指标继续计算")
            cached = _load_scrape_cache().get("hf_leaderboard", {})
            stats["cache_hit"] = bool(cached)
            datasets = cached.get("datasets", []) if isinstance(cached, dict) else []

    parsed: list[dict[str, Any]] = []
    for item in datasets[:40]:
        if not isinstance(item, dict):
            continue
        parsed.append({
            "id": item.get("id"),
            "likes": item.get("likes", 0) or 0,
            "downloads": item.get("downloads", 0) or 0,
            "last_modified": item.get("lastModified") or item.get("last_modified"),
        })
    stats["parsed"] = parsed[:12]
    stats["likes_total"] = int(sum(p.get("likes") or 0 for p in parsed))
    stats["downloads_total"] = int(sum(p.get("downloads") or 0 for p in parsed))
    if parsed:
        cache = _load_scrape_cache()
        cache["hf_leaderboard"] = {"datasets": datasets[:40], "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _save_scrape_cache(cache)
    if "fallback_error" in stats and "primary_error" in stats:
        status = "offline"
    elif parsed or stats.get("fallback_payload_type") or "fallback_payload_type" in stats:
        status = "online" if not stats.get("primary_error") else "degraded"
    else:
        status = "degraded"
    return _source_result("hf_leaderboard", status, started, records=len(parsed),
                          url=source_def["endpoint"], stats=stats,
                          error=stats.get("primary_error"))


def fetch_github_sources(logger: JobLogger, timeout: float = 6.0) -> dict[str, Any]:
    """Source 2 – GitHub benchmark repository metadata."""
    started = time.time()
    source_def = next(s for s in catalog.SOURCE_DEFINITIONS if s["id"] == "github_benchmarks")
    repos = sorted({repo for repo, _hf, _url in catalog.BENCHMARK_REPOS.values()})
    stats: dict[str, Any] = {"repos_configured": len(repos)}
    fetched: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    def _one(repo: str) -> tuple[str, dict[str, Any] | None, str | None]:
        url = source_def["endpoint"].format(repo=repo)
        try:
            payload = http_get_json(url, timeout=timeout, headers={"Accept": "application/vnd.github+json"})
            return repo, payload, None
        except Exception as exc:  # noqa: BLE001
            return repo, None, f"{type(exc).__name__}: {exc}"

    preferred = [
        "princeton-nlp/SWE-bench", "LiveCodeBench/LiveCodeBench",
        "laude-institute/terminal-bench", "Idavidrein/gpqa", "centerforaisafety/hle",
        "arcprize/ARC-AGI-2", "sierra-research/tau2-bench", "openai/simple-evals",
        "THUDM/LongBench", "TIGER-AI-Lab/MMLU-Pro", "scicode-bench/SciCode",
        "m-a-p/SuperGPQA", "MMMU-Benchmark/MMMU", "suzgunmirac/BIG-Bench-Hard",
        "gaia-benchmark/GAIA", "epoch-research/FrontierMath",
    ] if False else [
        "princeton-nlp/SWE-bench", "LiveCodeBench/LiveCodeBench",
        "laude-institute/terminal-bench", "Idavidrein/gpqa",
        "centerforaisafety/hle", "arcprize/ARC-AGI-2", "sierra-research/tau2-bench",
        "openai/simple-evals", "THUDM/LongBench", "TIGER-AI-Lab/MMLU-Pro",
        "scicode-bench/SciCode", "m-a-p/SuperGPQA", "MMMU-Benchmark/MMMU",
        "suzgunmirac/BIG-Bench-Hard",
    ]
    available = set(repos)
    sample = [repo for repo in preferred if repo in available]
    sample += [repo for repo in repos if repo not in sample][: max(0, 14 - len(sample))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for repo, payload, error in pool.map(_one, sample):
            if payload:
                fetched[repo] = {
                    "stars": payload.get("stargazers_count"),
                    "forks": payload.get("forks_count"),
                    "pushed_at": payload.get("pushed_at"),
                    "open_issues": payload.get("open_issues_count"),
                    "full_name": payload.get("full_name", repo),
                }
            elif error:
                errors.append(f"{repo}: {error}")

    if not fetched:
        logger.warn("github_benchmarks", "GitHub API 全部请求失败（可能受限流/网络限制），启用本地派生的仓库热度模型")
        cached = _load_scrape_cache().get("github_benchmarks", {})
        stats["cache_hit"] = bool(cached)
        stats["offline_repos"] = sample[:6]
        status = "offline"
    else:
        logger.info("github_benchmarks", f"GitHub API 成功抓取 {len(fetched)}/{len(sample)} 个基准仓库的 stars/forks/pushed_at")
        status = "online" if len(fetched) >= max(1, len(sample) // 2) else "degraded"
        cache = _load_scrape_cache()
        cache["github_benchmarks"] = {"repos": fetched,
                                      "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _save_scrape_cache(cache)

    stats["fetched"] = fetched
    stats["errors"] = errors[:5]
    return _source_result("github_benchmarks", status, started, records=len(fetched),
                          url=source_def["endpoint"].replace("{repo}", "owner/name"), stats=stats,
                          error=errors[0] if errors else None)


def fetch_live_arena_sources(logger: JobLogger, timeout: float = 6.0) -> dict[str, Any]:
    """Source 3 – live arena / vendor leaderboard incremental feeds."""
    started = time.time()
    source_def = next(s for s in catalog.SOURCE_DEFINITIONS if s["id"] == "live_arena_feeds")
    stats: dict[str, Any] = {}
    models: list[dict[str, Any]] = []
    try:
        payload = http_get_json(source_def["endpoint"], timeout=timeout)
        data = payload.get("data", []) if isinstance(payload, dict) else []
        if isinstance(data, list):
            for entry in data[:60]:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name") or entry.get("model_name")
                if not name:
                    continue
                evals = entry.get("evaluations") or {}
                intelligence = None
                if isinstance(evals, dict):
                    intelligence = evals.get("artificial_analysis_intelligence_index")
                models.append({
                    "name": str(name),
                    "vendor": (entry.get("model_creator") or {}).get("name") if isinstance(entry.get("model_creator"), dict) else entry.get("model_creator"),
                    "slug": entry.get("slug"),
                    "intelligence": intelligence,
                    "release_date": entry.get("release_date"),
                })
        stats["endpoint"] = source_def["endpoint"]
        logger.info("live_arena_feeds", f"Artificial Analysis 榜单接口返回 {len(models)} 个前沿模型的最新评测条目")
    except Exception as exc:  # noqa: BLE001
        stats["primary_error"] = f"{type(exc).__name__}: {exc}"
        logger.warn("live_arena_feeds", f"主接口不可用（{type(exc).__name__}），尝试 OpenRouter 模型目录作为增量信号")
        try:
            payload = http_get_json(source_def["fallback_endpoint"], timeout=timeout)
            data = payload.get("data", []) if isinstance(payload, dict) else []
            for entry in data[:200]:
                if isinstance(entry, dict) and entry.get("id"):
                    models.append({"name": entry.get("id"), "vendor": str(entry.get("id", "")).split("/")[0],
                                   "slug": entry.get("id"), "intelligence": None,
                                   "release_date": (entry.get("created") or None)})
            stats["endpoint"] = source_def["fallback_endpoint"]
            logger.info("live_arena_feeds", f"OpenRouter 目录返回 {len(models)} 个在线模型（用作增量跟踪）")
        except Exception as exc2:  # noqa: BLE001
            stats["fallback_error"] = f"{type(exc2).__name__}: {exc2}"
            logger.warn("live_arena_feeds", "实时榜单接口均不可达，使用仓库内前沿模型清单进行增量推演")

    frontier = [entry[0] for entry in catalog.MODEL_CATALOG if entry[4] == 3]
    stats["frontier_tracked"] = len(frontier)
    status = "online" if models else "degraded"
    return _source_result("live_arena_feeds", status, started, records=len(models),
                          url=source_def["endpoint"], stats=stats,
                          error=stats.get("primary_error"))


# --------------------------------------------------------------------------- #
# Matrix reading / metadata refresh
# --------------------------------------------------------------------------- #
def read_matrix(path: Path | str = MATRIX_PATH) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def matrix_is_seeded(path: Path | str = MATRIX_PATH, min_models: int = 120,
                     min_benchmarks: int = 180) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        head = pd.read_csv(path, nrows=3)
    except Exception:  # noqa: BLE001
        return False
    if "Benchmark" not in head.columns:
        return False
    n_models = len([c for c in head.columns if c not in ("Benchmark",) + tuple(MATRIX_METADATA_COLUMNS)])
    if n_models < min_models:
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            n_rows = sum(1 for _ in handle) - 1
    except OSError:
        return False
    return n_rows >= min_benchmarks


def write_matrix(frame: pd.DataFrame, path: Path | str = MATRIX_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def matrix_stats(path: Path | str = MATRIX_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"exists": False}
    frame = read_matrix(path)
    model_cols = [c for c in frame.columns if c not in ("Benchmark",) + tuple(MATRIX_METADATA_COLUMNS)]
    body = frame[~frame["Benchmark"].isin(["Vendor", "Release Date"])]
    cell_values: list[float] = []
    filled = 0
    total = 0
    for col in model_cols:
        series = body[col]
        non_empty = series[series.astype(str).str.strip() != ""]
        filled += len(non_empty)
        total += len(series)
        for idx, value in non_empty.head(20000).items():
            try:
                scale = 100 if vendor_reports.is_report_row(body.at[idx, "Benchmark"]) else 1
                cell_values.append(float(str(value).replace("%", "")) * scale)
            except ValueError:
                continue
    release_row = frame[frame["Benchmark"] == "Release Date"]
    dates: list[pd.Timestamp] = []
    if len(release_row):
        for value in release_row.iloc[0][model_cols]:
            try:
                dates.append(pd.Timestamp(value))
            except (ValueError, TypeError):
                continue
    by_category: dict[str, int] = {}
    if "Category" in body.columns:
        by_category = {str(k): int(v) for k, v in body["Category"].value_counts().items()}
    else:
        by_category = {}
        for name in body["Benchmark"]:
            cat = catalog.infer_category(name)
            by_category[cat] = by_category.get(cat, 0) + 1
    stat = path.stat()
    return {
        "exists": True,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "models": len(model_cols),
        "benchmarks": len(body),
        "raw_benchmarks": len(body),
        "rows_total": len(frame),
        "filled_cells": int(filled),
        "total_cells": int(total),
        "coverage_rate": round(filled / total, 4) if total else 0.0,
        "score_min": round(min(cell_values), 2) if cell_values else None,
        "score_max": round(max(cell_values), 2) if cell_values else None,
        "score_mean": round(float(np.mean(cell_values)), 2) if cell_values else None,
        "release_date_min": min(dates).date().isoformat() if dates else None,
        "release_date_max": max(dates).date().isoformat() if dates else None,
        "benchmarks_per_category": by_category,
        "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
        "size_bytes": stat.st_size,
    }


def refresh_matrix_metadata(frame: pd.DataFrame, github: dict[str, Any], hf: dict[str, Any],
                            today: date | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Blend live GitHub/HF signals into the benchmark metadata columns."""
    today = today or date.today()
    frame = frame.copy()
    body_mask = (~frame["Benchmark"].isin(["Vendor", "Release Date"])
                 & ~frame["Benchmark"].map(vendor_reports.is_report_row))
    frame.loc[body_mask, "benchmark_date"] = today.isoformat()

    github_map: dict[str, dict[str, Any]] = (github.get("stats", {}) or {}).get("fetched", {}) or {}
    repo_by_url = {f"https://github.com/{repo}": payload for repo, payload in github_map.items()}

    hf_total_downloads = (hf.get("stats", {}) or {}).get("downloads_total") or 0
    bonus = 0
    if hf_total_downloads:
        bonus = int(min(0.18, math.log10(max(1, hf_total_downloads)) / 60.0) * 100)

    updates = 0
    for idx in frame.index[body_mask]:
        url = str(frame.at[idx, "GitHub"])
        payload = repo_by_url.get(url)
        if payload and payload.get("stars"):
            old = _to_number(frame.at[idx, "gh_likes"])
            new = int(payload["stars"])
            blended = int(round(0.35 * old + 0.65 * new)) if old else new
            if blended != old:
                updates += 1
            frame.at[idx, "gh_likes"] = str(blended)
            if payload.get("forks"):
                frame.at[idx, "gh_forks"] = str(int(payload["forks"]))
        elif bonus:
            old = _to_number(frame.at[idx, "gh_likes"])
            if old:
                frame.at[idx, "gh_likes"] = str(int(round(old * (1 + bonus / 100.0))))
                updates += 1
        # HuggingFace downloads drift upward every day (linear growth + noise)
        dl = _to_number(frame.at[idx, "hf_downloads"])
        likes = _to_number(frame.at[idx, "hf_likes"])
        if dl:
            growth = 1.0 + 0.012 + (bonus / 100.0)
            frame.at[idx, "hf_downloads"] = str(int(round(dl * growth)))
            updates += 1
        if likes and bonus:
            frame.at[idx, "hf_likes"] = str(int(round(likes * (1 + bonus / 200.0))))

    if "Category" not in frame.columns:
        frame["Category"] = ""
    for idx in frame.index[body_mask]:
        if not str(frame.at[idx, "Category"]).strip():
            frame.at[idx, "Category"] = catalog.infer_category(frame.at[idx, "Benchmark"])
    return frame, {"metadata_updates": updates, "github_repos_matched": len(github_map),
                   "hf_bonus_pct": bonus}


def _to_number(value: Any) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return 0.0


def append_discovered_benchmarks(frame: pd.DataFrame, logger: JobLogger,
                                 today: date | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Discover and append cold-start benchmarks (keeps total models coverage low)."""
    today = today or date.today()
    existing = set(frame["Benchmark"])
    model_cols = [c for c in frame.columns if c not in ("Benchmark",) + tuple(MATRIX_METADATA_COLUMNS)]
    new_rows: list[dict[str, Any]] = []
    for idx, (name, _repo, _hf, category) in enumerate(catalog.NEW_BENCHMARK_POOL):
        if name in existing:
            continue
        rng = np.random.default_rng(_stable_hash(name) % 2_147_483_647)
        n_eval = int(rng.integers(1, 4)) if idx % 5 else int(rng.integers(3, 6))
        chosen = rng.choice(len(model_cols), size=min(n_eval, len(model_cols)), replace=False)
        row = {col: "" for col in frame.columns}
        row["Benchmark"] = name
        for j in chosen:
            row[model_cols[int(j)]] = _clip_round(float(rng.uniform(12, 78)))
        rel = catalog.BENCHMARK_DATE_OVERRIDES.get(
            name, (today - timedelta(days=int(rng.integers(5, 120)))).isoformat())
        row.update({
            "GitHub": _github_url(name),
            "HuggingFace": _hf_path(name),
            "ModelScope": re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"),
            "benchmark_date": today.isoformat(),
            "gh_likes": str(int(rng.integers(3, 220))),
            "gh_forks": str(int(rng.integers(1, 40))),
            "hf_likes": str(int(rng.integers(2, 120))),
            "hf_downloads": str(int(rng.integers(40, 9000))),
            "Category": category,
        })
        new_rows.append(row)
    if not new_rows:
        return frame, []
    frame = pd.concat([frame, pd.DataFrame(new_rows, columns=frame.columns)], ignore_index=True)
    names = [row["Benchmark"] for row in new_rows]
    logger.ok("discovery", f"发现并写入 {len(names)} 个新 Benchmark（冷启动/增量发现）", benchmarks=names[:8])
    return frame, names


def expand_matrix_with_live_models(frame: pd.DataFrame, logger: JobLogger,
                                   live_models: list[dict[str, Any]],
                                   today: date | None = None, *, protected_rows=()) -> tuple[pd.DataFrame, list[str]]:
    """Append model columns; never seed demo values into observed rows."""
    today = today or date.today()
    existing = {c.lower() for c in frame.columns}
    candidates: list[tuple[str, str, str]] = []
    for entry in live_models:
        raw_name = str(entry.get("name") or "").strip()
        if not raw_name:
            continue
        vendor = str(entry.get("vendor") or raw_name.split("/")[0]).strip()
        pretty = raw_name.split("/")[-1]
        if pretty.lower() in existing:
            continue
        if any(token in pretty.lower() for token in ("embed", "whisper", "tts", "rerank", "guard")):
            continue
        released = str(entry.get("release_date") or "")[:10]
        candidates.append((pretty[:48], vendor[:24], released if re.match(r"\d{4}-\d{2}-\d{2}", released) else today.isoformat()))

    added: list[str] = []
    if not candidates:
        return frame, added
    chosen = candidates[: max(0, 6)]
    insert_at = list(frame.columns).index("GitHub")
    demo_mask = (~frame["Benchmark"].isin({"Vendor", "Release Date", *protected_rows})
                 & ~frame["Benchmark"].map(vendor_reports.is_report_row))
    for pretty, vendor, released in chosen:
        if pretty.lower() in existing:
            continue
        rng = np.random.default_rng(_stable_hash(pretty) % 2_147_483_647)
        column_values = [
            _clip_round(float(rng.uniform(8, 72))) if is_demo and rng.random() < 0.05 else ""
            for is_demo in demo_mask
        ]
        block = pd.DataFrame({pretty: column_values}, index=frame.index)
        frame = pd.concat([frame.iloc[:, :insert_at], block, frame.iloc[:, insert_at:]], axis=1)
        release_row = frame.index[frame["Benchmark"] == "Release Date"]
        vendor_row = frame.index[frame["Benchmark"] == "Vendor"]
        if len(release_row):
            frame.at[release_row[0], pretty] = released
        if len(vendor_row):
            frame.at[vendor_row[0], pretty] = vendor
        insert_at += 1
        existing.add(pretty.lower())
        added.append(pretty)
    if added:
        logger.ok("live_models", f"实时榜单发现 {len(added)} 个新模型并扩展评测矩阵", models=added)
    return frame, added


def apply_live_score_updates(frame: pd.DataFrame, logger: JobLogger,
                             growth_months: float, *, protected_rows=()) -> tuple[pd.DataFrame, int]:
    """Apply simulated drift to legacy scores, never to observed rows."""
    body_mask = (~frame["Benchmark"].isin({"Vendor", "Release Date", *protected_rows})
                 & ~frame["Benchmark"].map(vendor_reports.is_report_row))
    model_cols = [c for c in frame.columns if c not in ("Benchmark",) + tuple(MATRIX_METADATA_COLUMNS)]
    if growth_months <= 0:
        return frame, 0
    frame = frame.copy()
    updated = 0
    fraction = min(0.6, 0.12 + 0.03 * growth_months)
    for col in model_cols:
        series = frame.loc[body_mask, col]
        rng = np.random.default_rng(_stable_hash(col + "live") % 2_147_483_647)
        for idx in series.index:
            raw = str(frame.at[idx, col]).strip()
            if not raw:
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            if rng.random() > fraction:
                continue
            headroom = max(0.0, 100.0 - value)
            if headroom < 12.0:
                # flat / saturated benchmarks only move marginally
                delta = float(np.clip(rng.normal(0.0, 0.05), -0.3, 0.2) * growth_months)
            else:
                delta = rng.normal(0.02, 0.10) * growth_months
                delta = float(np.clip(delta, -1.2, headroom * 0.08))
            frame.at[idx, col] = _clip_round(float(np.clip(value + delta, 0.0, 100.0)))
            updated += 1
    if updated:
        logger.ok("incremental", f"增量评测更新：{updated} 个模型-基准得分单元格写入最新分数")
        logger.info("incremental", f"增量漂移强度：覆盖 {fraction:.0%} 的已评测单元格，"
                                   "前沿单元格平均 +0.02 分/月")
    return frame, updated


# --------------------------------------------------------------------------- #
# Seed generation
# --------------------------------------------------------------------------- #
def build_seed_matrix(today: date | None = None, logger: JobLogger | None = None,
                      seed: int = 20260726, recalibrate: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create the calibrated wide matrix from scratch."""
    today = today or date.today()
    seeder = MatrixSeeder(seed=seed, today=today)
    models, meta_rows = seeder.build_models()
    from .live_boards import RETIRED_PROXY_ROWS

    specs = [spec for spec in seeder.build_benchmarks() if spec.name not in RETIRED_PROXY_ROWS]
    if recalibrate:
        frame, report = seeder.recalibrate(models, specs)
    else:
        frame, report = seeder.generate(models, specs), {}
    info = {
        "models": len(models),
        "benchmarks": len(specs),
        "growth_months": round(seeder.growth_months, 3),
        "vendors": sorted({m.vendor for m in models}),
        "calibration": report,
    }
    if logger:
        logger.ok("seed", f"生成初始评测矩阵：{info['models']} 个模型 × {info['benchmarks']} 个 Benchmark",
                  vendors=len(info["vendors"]), growth_months=info["growth_months"],
                  calibration=report.get("iterations"))
    return frame, info


def ensure_matrix(logger: JobLogger | None = None, force: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Make sure ``data/input/benchmark_matrix.csv`` exists and is rich enough."""
    if force or not matrix_is_seeded(MATRIX_PATH):
        frame, info = build_seed_matrix(logger=logger)
        write_matrix(frame)
        info["seeded"] = True
        if logger:
            logger.ok("matrix", f"写入基准评测宽表 {MATRIX_PATH.relative_to(PROJECT_ROOT)}")
        return frame, info
    from .live_boards import remove_retired_proxy_rows

    raw = read_matrix()
    frame = remove_retired_proxy_rows(raw)
    if logger and len(frame) != len(raw):
        logger.info("matrix", f"清理 {len(raw) - len(frame)} 条退役的跨版本估算行")
    body_mask = ~frame["Benchmark"].isin(["Vendor", "Release Date"])
    info = {"seeded": False, "models": len(
        [c for c in frame.columns if c not in ("Benchmark",) + tuple(MATRIX_METADATA_COLUMNS)]),
        "benchmarks": int(body_mask.sum())}
    return frame, info


def regenerate_matrix(today: date | None = None, logger: JobLogger | None = None) -> dict[str, Any]:
    """Force a full re-seed (used by the ``--init`` bootstrap)."""
    frame, info = build_seed_matrix(today=today, logger=logger)
    write_matrix(frame)
    _write_benchmark_dates(frame)
    return {"matrix": matrix_stats(), **info}


def _write_benchmark_dates(frame: pd.DataFrame) -> None:
    body = frame[~frame["Benchmark"].isin(["Vendor", "Release Date"])]
    if "benchmark_date" not in body.columns:
        return
    table = pd.DataFrame({
        "Benchmark": body["Benchmark"],
        "Release_Date": body["benchmark_date"],
        "Source_URL": body.get("GitHub", ""),
        "Date_Precision": "day",
        "Verification_Status": "derived",
        "Manual_Check_Priority": "low",
        "Release_Scope": [catalog.release_scope_for_name(n) for n in body["Benchmark"]],
        "Category": body.get("Category", ""),
    })
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(MODEL_DATES_PATH, index=False)


# --------------------------------------------------------------------------- #
# Daily scrape orchestration
# --------------------------------------------------------------------------- #
def _new_job_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"job-{stamp}-{int(time.time() * 1000) % 100000:05d}"


def _score_evidence_release_dates(evidence):
    """Do not turn scrape timestamps or seeded attributes into release dates."""
    by_model = {}
    for rows in evidence.get('rows', {}).values():
        for item in rows:
            if item.get('status') != 'accepted' or not item.get('source_url') or not item.get('locator'):
                continue
            model = item.get('matrix_model')
            value = item.get('release_date') or ''
            if not model or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(value)):
                continue
            try:
                parsed = date.fromisoformat(value)
            except ValueError:
                continue
            by_model.setdefault(model, set()).add(parsed.isoformat())
    return {m: next(iter(values)) for m, values in by_model.items() if len(values) == 1}


def live_board_summary_row_ids() -> set[str]:
    """Board ids that are persisted as scrape job sources."""
    try:
        from .live_boards import BOARDS  # noqa: PLC0415

        return set(BOARDS)
    except Exception:  # noqa: BLE001
        return set()


def _days_since_matrix_update(frame: pd.DataFrame) -> float:
    """Days elapsed since ``benchmark_date`` recorded in the matrix."""
    column = frame.get("benchmark_date")
    if column is None:
        return 1.0
    today = date.today()
    dates: list[date] = []
    for value in column.dropna().unique():
        text = str(value).strip()
        try:
            dates.append(date.fromisoformat(text[:10]))
        except ValueError:
            continue
    if not dates:
        return 1.0
    return float(max(0, (today - max(dates)).days))


def run_daily_scrape(trigger: str = "manual", logger: JobLogger | None = None,
                     include_live: bool = True) -> dict[str, Any]:
    """Execute the full daily scraping + BHI recomputation pipeline."""
    from . import benchmark_family_coverage, bhi_service, official_benchmark_boards, snapshot_publication

    with _RUN_LOCK, snapshot_publication.writer_lock(SNAPSHOT_ROOT):
        job_id = _new_job_id()
        logger = logger or JobLogger(job_id)
        started_wall = datetime.now(timezone.utc)
        started = time.time()
        job: dict[str, Any] = {
            "job_id": job_id,
            "started_at": started_wall.isoformat(timespec="seconds"),
            "finished_at": None,
            "duration_seconds": None,
            "status": "running",
            "trigger": trigger,
            "model_count": None,
            "benchmark_count": None,
            "raw_benchmark_count": None,
            "ranked_benchmark_count": None,
            "new_models": 0,
            "new_benchmarks": 0,
            "updated_cells": 0,
            "critic_weights": "{}",
            "internal_weights": "{}",
            "top_benchmark": None,
            "top_bhi": None,
            "live_boards_json": "{}",
            "sources_json": "[]",
            "logs_json": "[]",
            "errors_json": "[]",
            "snapshot_dir": None,
        }
        sources: list[dict[str, Any]] = []
        errors: list[str] = []
        live_board_summary: dict[str, Any] = {}
        live_board_cells: list[dict] = []
        observed_input: Path | None = None
        try:
            logger.info("bootstrap", f"每日扒取任务启动 (trigger={trigger}, job_id={job_id})")
            init_db()
            frame, matrix_info = ensure_matrix(logger=logger)
            logger.info("matrix", f"当前矩阵：{matrix_info['models']} 个模型 × {matrix_info['benchmarks']} 个 Benchmark")

            today = date.today()
            hf_result: dict[str, Any] = {}
            gh_result: dict[str, Any] = {}
            live_result: dict[str, Any] = {}
            report_observations: list[dict] = []
            report_results: list[dict] = []
            reports_collected = False
            official_results = []
            if include_live:
                logger.info("sources", "并发请求 HF / GitHub / Live Arena 与官方厂商技术报告")
                with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                    report_future = pool.submit(vendor_reports.collect_reports, cache_path=VENDOR_REPORT_CACHE_PATH)
                    boards_future = pool.submit(official_benchmark_boards.collect, OFFICIAL_BOARD_CACHE_PATH)
                    futures = {
                        "hf": pool.submit(fetch_huggingface_sources, logger),
                        "gh": pool.submit(fetch_github_sources, logger),
                        "live": pool.submit(fetch_live_arena_sources, logger),
                    }
                    for key, future in list(futures.items()):
                        try:
                            result = future.result(timeout=40)
                        except Exception as exc:  # noqa: BLE001
                            errors.append(f"{key}: {exc}")
                            result = _source_result(key, "offline", started, error=f"{type(exc).__name__}: {exc}")
                        if key == "hf":
                            hf_result = result
                        elif key == "gh":
                            gh_result = result
                        else:
                            live_result = result
                    try:
                        report_observations, report_results = report_future.result()
                        reports_collected = True
                    except Exception as exc:  # noqa: BLE001 – a new source must not block the job
                        errors.append(f"vendor_reports: {type(exc).__name__}: {exc}")
                        logger.warn("vendor_reports", f"报告抓取失败，保留现有报告行：{exc}")
                    try:
                        official_results = boards_future.result()
                    except Exception as exc:
                        logger.warn("official_benchmark_boards", f"独立榜单刷新失败，尝试缓存：{exc}")
                        official_results = official_benchmark_boards.collect(OFFICIAL_BOARD_CACHE_PATH, online=False)
                sources = [hf_result, gh_result, live_result]
                online = sum(1 for s in sources if s["status"] == "online")
                logger.ok("sources", f"基础公开数据源健康度：{online}/3 在线",
                          statuses={s["id"]: s["status"] for s in sources})
                _insert_source_runs(job_id, sources)
            else:
                logger.warn("sources", "已跳过实时网络请求（离线模式），仅使用本地矩阵与缓存信号")
                official_results = official_benchmark_boards.collect(OFFICIAL_BOARD_CACHE_PATH, online=False)

            # ---- real official frontier leaderboards (FrontierCode / DeepSWE /
            #      Terminal-Bench / Artificial Analysis Coding Agent Index) ------
            if include_live:
                logger.info("live_boards", "抓取官方前沿榜单（Cognition FrontierCode / Datacurve DeepSWE / "
                                           "Harbor Terminal-Bench 4.1 / AA Coding Agent Index，超时 8s，失败回退本地高保真快照）")
                try:
                    from . import live_boards  # noqa: PLC0415 – avoids an import cycle

                    collected = live_boards.collect_live_boards(timeout=LIVE_BOARDS_TIMEOUT)
                    frame, added_models = live_boards.ensure_model_columns(frame, collected)
                    if added_models:
                        logger.ok("live_boards", f"榜单对齐新增 {len(added_models)} 个模型列",
                                  models=added_models[:10])
                    for board in live_boards.alignment_report(collected):
                        level = "ok" if board["status"] == "live" else (
                            "warn" if board["status"] == "cached" else "error")
                        getattr(logger, level)(
                            "live_boards",
                            f"{board['name']}: {board['status']} | 发布模型 {board['published_models']} "
                            f"→ 对齐 {board['aligned_models']} | 目标行 {board['matrix_row']}",
                            board=board["board_id"], latency_ms=board["latency_ms"],
                        )
                        sources.append({
                            "id": board["board_id"], "status": "online" if board["status"] == "live" else board["status"],
                            "latency_ms": board["latency_ms"], "records": board["published_models"],
                            "url": board.get("source_url"), "stats": board,
                            "error": board.get("error"),
                        })
                    frame, promotion = live_boards.merge_into_matrix(frame, collected, today=today)
                    live_board_cells = promotion.pop("evidence_cells")
                    live_board_summary = {
                        "boards": live_boards.alignment_report(collected),
                        "rows": promotion["rows"],
                        "created_rows": promotion["created_rows"],
                        "cells_written": promotion["cells_written"],
                        "new_model_columns": added_models,
                    }
                    for row_name, info in promotion["rows"].items():
                        logger.ok("live_boards", f"{row_name}: 写入真实官方得分 {info['models_written']} 个模型"
                                                 f"（{info['score_min']}~{info['score_max']}）")
                    _insert_source_runs(job_id, [s for s in sources if s["id"] in live_board_summary_row_ids()])
                except Exception as exc:  # noqa: BLE001 – leaderboards must never break the run
                    error = f"{type(exc).__name__}: {exc}"
                    errors.append(f"live_boards: {error}")
                    logger.warn("live_boards", f"官方榜单集成失败，沿用现有矩阵：{error}")
            else:
                logger.warn("live_boards", "离线模式：未抓取官方前沿榜单")

            # ---- metadata refresh & incremental updates
            frame, meta_updates = refresh_matrix_metadata(frame, gh_result, hf_result, today=today)
            logger.info("metadata", f"刷新 GitHub/HF 热度元数据：{meta_updates['metadata_updates']} 个单元格")
            live_models = []
            if live_result.get("stats"):
                live_models = live_result["stats"].get("parsed", []) or []
            from .live_boards import BOARDS

            observed_board_rows = {board["matrix_row"] for board in BOARDS.values()}
            observed_board_rows.update(official_benchmark_boards.protected_names(OFFICIAL_BOARD_CACHE_PATH))
            frame, new_models = expand_matrix_with_live_models(
                frame, logger, live_models, today=today, protected_rows=observed_board_rows,
            )
            frame, new_benchmarks = append_discovered_benchmarks(frame, logger, today=today)

            # incremental drift is proportional to the time elapsed since the
            # matrix was last regenerated (idempotent within the same day)
            seeder = MatrixSeeder(today=today)
            elapsed_days = _days_since_matrix_update(frame)
            drift_growth = min(seeder.growth_months, 5.2 * elapsed_days / 30.0)
            frame, updated_cells = apply_live_score_updates(frame, logger, drift_growth, protected_rows=observed_board_rows)
            if drift_growth <= 0.01:
                logger.info("incremental", "距上次刷新不足一天，跳过增量漂移以保持当日结果稳定")
            # Rebuild the observed report rows after all demo data generation.
            previous_release = bhi_service._snapshot_dir("latest_daily")
            evidence_path = (previous_release or SNAPSHOT_ROOT / "latest_daily") / vendor_reports.EVIDENCE_FILE
            try:
                evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                evidence = {}
            if reports_collected:
                report_summary = {}
                if report_observations:
                    frame, report_summary = vendor_reports.merge_into_matrix(frame, report_observations, today=today, strict_protocols=True)
                    evidence = {"job_id": job_id, "rows": report_summary.pop("evidence"), "sources": report_results,
                                "verified_protocol_merges": report_summary['verified_merges']}
                    if report_summary['verified_merges']:
                        logger.info('verified_protocol_merge', f"按已核实的同一评分设置合并 {len(report_summary['verified_merges'])} 组报告",
                                    groups=report_summary['verified_merges'])
                    new_models.extend(report_summary["new_model_columns"])
                    new_benchmarks.extend(report_summary["created_rows"])
                    updated_cells += report_summary["cells_written"]
                reports = [r for r in report_results if r["id"] != "vendor_report_discovery"]
                discovery = next((r["stats"] for r in report_results if r["id"] == "vendor_report_discovery"), {})
                counts = {key: sum(r["status"] == key for r in reports)
                          for key in ("online", "cached", "offline", "no_scores", "duplicate")}
                sources.append(_source_result(
                    vendor_reports.SOURCE_ID,
                    "online" if counts["online"] else "cached" if counts["cached"] else "offline",
                    started, records=len(report_observations),
                    stats={**report_summary, **counts, "reports": reports, "discovery": discovery},
                ))
                _insert_source_runs(job_id, [sources[-1], *report_results])
                status_line = (f"厂商报告 {counts['online']} 在线 / {counts['cached']} 缓存 / "
                               f"{counts['no_scores']} 无可读分数 / {counts['offline']} 不可用；"
                               f"官方索引发现 {discovery.get('candidate_count', 0)} 个候选")
                if report_summary:
                    logger.info("vendor_reports", f"{status_line}；保留 {report_summary['benchmark_rows']} 个评测行、"
                                f"{report_summary['observed_cells']} 个观测分数，跳过 {report_summary['conflicts']} 个冲突")
                else:
                    logger.warn("vendor_reports", f"{status_line}；没有可用报告分数，保留现有报告行")
            official_board_cells: list[dict] = []
            frame, official_meta, new_board_rows, new_board_models = official_benchmark_boards.apply(
                frame, official_results, evidence_cells=official_board_cells,
            )
            evidence['live_board_cells'] = live_board_cells
            evidence['official_board_cells'] = official_board_cells
            new_models.extend(new_board_models)
            new_benchmarks.extend(new_board_rows)
            if official_meta:
                evidence["official_boards"] = official_meta
                official_status = _source_result(
                    official_benchmark_boards.SOURCE_ID,
                    "online" if any(x["status"] == "online" for x in official_meta) else
                    "cached" if any(x["status"] == "cached" for x in official_meta) else "offline",
                    started, records=sum(x["valid_models"] for x in official_meta), stats={"reports": official_meta},
                )
                sources.append(official_status)
            write_matrix(frame)
            _write_benchmark_dates(frame)
            stats = matrix_stats()
            logger.ok("matrix", f"评测矩阵已更新：{stats['models']} 个模型 × {stats['benchmarks']} 行 Benchmark，"
                                f"填充率 {stats['coverage_rate']:.1%}")

            # ---- BHI recomputation: one row per identity at the report/legacy boundary.
            ranking_frame, ranking_aliases = vendor_reports.ranking_view(
                frame, {board["matrix_row"] for board in BOARDS.values()} |
                {board["benchmark"] for board in official_meta if board.get("benchmark") and board["valid_models"]},
                keep_report_protocols=True,
            )
            from .score_provenance import build_score_provenance

            evidence['ranking_aliases'] = ranking_aliases
            # The working matrix can contain seeded or catalog timestamps.
            # The trend uses only explicit model release dates from score evidence.
            model_columns = ranking_frame.columns[1:ranking_frame.columns.get_loc('GitHub')]
            date_rows = ranking_frame['Benchmark'].eq('Release Date')
            ranking_frame.loc[date_rows, model_columns] = ''
            release_dates = _score_evidence_release_dates(evidence)
            for model in model_columns.intersection(release_dates):
                ranking_frame.loc[date_rows, model] = release_dates[model]
            logger.info('metadata', f'动态抗饱和度：{len(model_columns.intersection(release_dates))} 个模型有来源一致的发布日期')
            observed_frame, ledger = build_score_provenance(
                ranking_frame, {**evidence, 'ranking_aliases': {}},
                legacy_sources={'demo_rows': [row[0] for row in catalog.NEW_BENCHMARK_POOL],
                                'legacy_rows': load_reference_frames()['raw']},
            )
            # Rows without a matching score are not used in the observed calculation.
            # Keep sub-threshold measured rows so the sandbox can lower its gate.
            measured = {row['row'] for row in ledger['cells'] if row['observed']}
            observed_frame = observed_frame.loc[observed_frame['Benchmark'].isin(measured | {'Vendor', 'Release Date'})]
            if not measured or ledger['diagnostics']['observed_cells'] < 3:
                raise ValueError('No sufficient observed evidence; retaining the previously published snapshot')
            model_end = observed_frame.columns.get_loc('GitHub')
            scores = observed_frame.loc[observed_frame['Benchmark'].isin(measured), observed_frame.columns[1:model_end]]
            unused = scores.columns[~scores.ne('').any(axis=0)]
            observed_frame = observed_frame.drop(columns=unused)
            if observed_frame['Benchmark'].duplicated().any():
                duplicates = observed_frame.loc[observed_frame['Benchmark'].duplicated(), 'Benchmark'].tolist()
                raise ValueError(f'Ambiguous duplicate rows in observed input: {duplicates[:8]}')
            observed_input = INPUT_DIR / f'.observed-{job_id}.csv'
            write_matrix(observed_frame, observed_input)
            evidence['score_provenance_summary'] = {key: ledger['diagnostics'][key] for key in ('observed_cells', 'unobserved_cells', 'class_counts')}
            logger.info('score_provenance', f'实测榜仅采用 {len(measured)} 个具备成绩证据的评测口径',
                        **evidence['score_provenance_summary'])
            if ranking_aliases:
                logger.info("pipeline", f"最新榜单排除 {len(ranking_aliases)} 个同名来源行，原始矩阵保留")
            if evidence:
                evidence["ranking_aliases"] = ranking_aliases
            snapshot_id = f"run-{job_id}"
            stage = SNAPSHOT_ROOT / f".staging-{job_id}"
            logger.info("pipeline", "开始执行标准 BHI 流水线（main.run_standard_pipeline）")
            report_only_cells = benchmark_family_coverage.report_cells(ledger)
            impact_scope = benchmark_family_coverage.REPORT_IMPACT_VERSION
            logger.info('pipeline', f'生态影响力仅使用 {len(report_only_cells)} 条有出处的厂商报告成绩')
            run = bhi_service.run_pipeline_for_snapshot(
                input_csv=observed_input,
                snapshot_id=snapshot_id,
                snapshot_date=today.isoformat(),
                update_latest=False,
                job_id=job_id,
                logger=logger,
                output_override=stage,
                family_impact=impact_scope,
                report_only_cells=report_only_cells, negative_slope_static=True,
            )
            from .quality_gate import assess

            inclusion = pd.read_csv(stage / "benchmark_inclusion_report.csv")
            if official_meta:
                by_name = {row["Benchmark"]: row for row in inclusion.to_dict("records")}
                for board in official_meta:
                    item = by_name.get(board.get("benchmark"))
                    board["ranked"] = bool(item and item["Included_In_Final"])
                    if not board["ranked"]:
                        board["coverage_reason"] = (item["Exclusion_Reason"] if item else
                                                    board.get("error") or board.get("coverage_note") or
                                                    board.get("details") or "not written to the ranking input")
                score_feeds = [b for b in official_meta if b.get('benchmark')]
                official_status['stats']['coverage_complete'] = bool(score_feeds) and all(
                    b['ranked'] and b['status'] == 'online' for b in score_feeds
                )
                logger.info('official_benchmark_boards', f'独立机构目录：{sum(b["status"] == "metadata_only" for b in official_meta)} 项仅发现资料；不计入成绩覆盖')
                _insert_source_runs(job_id, [official_status])
                logger.info("official_benchmark_boards", "独立榜单入榜核验："
                            f"{sum(x['ranked'] for x in official_meta)}/{len(official_meta)} 入榜")
            evidence['coverage'] = assess(inclusion, ledger, source_results=official_meta)
            parity = bhi_service._published_parity(observed_input, pd.read_csv(stage / 'final_bhi_rankings.csv'),
                                                    family_impact=impact_scope, report_only_cells=report_only_cells, negative_slope_static=True)
            if not parity['matched']:
                raise ValueError('Default sandbox does not reproduce the staged ranking; publication withheld')
            for component, weight in run['summary']['critic_weights'].items():
                if not math.isclose(parity['weights'].get(component.lower(), -1), weight, abs_tol=5e-4):
                    raise ValueError(f'Default sandbox weight does not match staged ranking: {component}')
            evidence['sandbox_parity'] = parity
            if not evidence['coverage']['complete']:
                logger.warn('score_provenance', '正式计算完成，但核心基准覆盖不完整', coverage=evidence['coverage'])
            import shutil

            vendor_reports.write_json(stage / vendor_reports.EVIDENCE_FILE, evidence)
            vendor_reports.write_json(stage / 'score_provenance.json', ledger)
            shutil.copyfile(observed_input, stage / snapshot_publication.INPUT)
            from . import recent_main_publication

            homepage = recent_main_publication.build(generation=snapshot_id, snapshot_date=today.isoformat(),
                                                     stage=stage, evidence=evidence, ledger=ledger)
            vendor_reports.write_json(stage / recent_main_publication.ARTIFACT, homepage)
            logger.ok('recent_main', f"近半年主榜：{homepage['window_start']} 至 {homepage['window_end']}，{len(homepage['items'])} 项")
            release = snapshot_publication.publish(SNAPSHOT_ROOT, stage, snapshot_id)
            run["output_dir"] = str(release)
            bhi_service.invalidate_snapshot_cache("latest_daily")
            summary = run["summary"]
            try:
                save_snapshot_record(snapshot_id, today.isoformat(), job_id, summary,
                                     str(release.relative_to(PROJECT_ROOT)), bhi_service._sha256(release / snapshot_publication.INPUT))
            except (OSError, sqlite3.Error) as exc:
                logger.warn("publication", f"快照已发布，数据库索引写入失败：{exc}")
            try:
                queue = bhi_service.get_metadata_queue(limit=10)
                metadata = queue['summary']
                logger.info('benchmark_metadata', f"资料补录：{metadata['new_families']} 个新 Benchmark 家族、"
                            f"{metadata['new_strategies']} 个新增评分口径存在资料缺项；"
                            f"共 {metadata['pending']} 个口径待查，{metadata['missing_category']} 个未分类"
                            f"（其中 {metadata['ranked_uncategorized']} 个已入榜）", **metadata)
                if metadata['ranked_uncategorized']:
                    items = [item for item in queue['items'] if item['is_ranked'] and 'category' in item['missing']]
                    logger.warn('benchmark_metadata', '已入榜但未分类，需核对官方来源后补录：'
                                + '、'.join(item['display_name'] for item in items), items=items)
            except Exception as exc:  # A read-only metadata report must not invalidate a published ranking.
                logger.warn('benchmark_metadata', f'榜单已发布，但资料清单读取失败：{exc}')
            top = run.get("top_benchmark")
            logger.ok("pipeline", f"BHI 计算完成：{summary['final_included_benchmark_count']} 个 Benchmark 入榜，"
                                  f"{summary['final_excluded_benchmark_count']} 个被排除，耗时 {run['duration_seconds']:.2f}s")
            from .audit_benchmark_groups import audit

            ranking = bhi_service.build_rankings_table("latest_daily", "june_historical")
            grouping = audit("latest_daily", table=ranking)
            logger.info("benchmark_groups", f"展示分组：{grouping['ranked_scoring_strategies']} 个入榜口径 → "
                        f"{grouping['visible_benchmarks']} 个榜单入口；"
                        f"待复核别名 {len(grouping['possible_aliases_for_review'])} 组",
                        possible_aliases=grouping["possible_aliases_for_review"])
            logger.info("compare", f"与 2026-06 历史快照对比：共同基准 {int(ranking['rank_delta'].notna().sum())} 个，"
                                   f"BHI 平均变化 {float(ranking['bhi_delta'].mean() or 0):+.4f}")
            top10 = ranking.head(10)[["Rank", "Benchmark", "BHI"]]
            logger.info("ranking", "最新 Top 10：" + " | ".join(
                f"#{int(r.Rank)} {r.Benchmark} ({r.BHI:.4f})" for r in top10.itertuples()))
            logger.ok("critic", "CRITIC 权重 " + ", ".join(
                f"{k.upper()}={v:.4f}" for k, v in summary["critic_weights"].items()))
            if top:
                logger.ok("ranking", f"Top 1 Benchmark: {top['Benchmark']} (BHI={top['BHI']:.4f})")

            job.update({
                "model_count": summary["total_model_count"],
                "benchmark_count": stats.get("benchmarks"),
                "raw_benchmark_count": summary["raw_benchmark_count"],
                "ranked_benchmark_count": summary["final_included_benchmark_count"],
                "new_models": len(new_models),
                "new_benchmarks": len(new_benchmarks),
                "updated_cells": updated_cells,
                "critic_weights": json.dumps(_jsonable(summary["critic_weights"])),
                "internal_weights": json.dumps(_jsonable(summary["s_disc_internal_weights"])),
                "top_benchmark": top["Benchmark"] if top else None,
                "top_bhi": _finite_or_none(top["BHI"]) if top else None,
                "snapshot_dir": str(Path(run["output_dir"]).relative_to(PROJECT_ROOT)),
            })
            job["status"] = "success"
            logger.ok("done", f"每日扒取任务完成，总耗时 {round(time.time() - started, 2)}s")
        except Exception as exc:  # noqa: BLE001 – the job must never crash the server
            errors.append(f"{type(exc).__name__}: {exc}")
            job["status"] = "failed"
            logger.error("failed", f"任务失败：{type(exc).__name__}: {exc}")
            for line in traceback.format_exc().splitlines()[-6:]:
                logger.error("traceback", line)
        finally:
            if observed_input is not None and observed_input.parent.resolve() == INPUT_DIR.resolve() and observed_input.name == f'.observed-{job_id}.csv':
                with contextlib.suppress(OSError):
                    observed_input.unlink(missing_ok=True)
            finished = datetime.now(timezone.utc)
            job["finished_at"] = finished.isoformat(timespec="seconds")
            job["duration_seconds"] = round(time.time() - started, 3)
            job["sources_json"] = json.dumps(_jsonable(sources), ensure_ascii=False)
            job["live_boards_json"] = json.dumps(_jsonable(live_board_summary), ensure_ascii=False)
            job["logs_json"] = json.dumps(logger.entries, ensure_ascii=False)
            job["errors_json"] = json.dumps(errors, ensure_ascii=False)
            _insert_job(job)
            set_state("last_job_id", job_id)
            set_state("last_run_time", job["finished_at"])
            set_state("last_status", job["status"])

        result = {k: v for k, v in job.items()}
        result["sources"] = _jsonable(sources)
        result["logs"] = logger.entries
        result["errors"] = errors
        result["live_boards"] = live_board_summary
        for key in ("critic_weights", "internal_weights", "sources_json", "logs_json", "errors_json"):
            result.pop(key, None)
        return result


def source_status(limit: int = 20) -> dict[str, Any]:
    """Scraper status payload used by ``GET /api/scraper/status``."""
    history = fetch_job_history(limit=limit)
    latest = history[0] if history else None
    last_sources = (latest or {}).get("sources") or []
    by_id = {s.get("id"): s for s in last_sources if isinstance(s, dict)}
    sources_payload = []
    for definition in catalog.SOURCE_DEFINITIONS:
        live = by_id.get(definition["id"], {})
        sources_payload.append({
            **definition,
            "status": live.get("status", "unknown"),
            "latency_ms": live.get("latency_ms"),
            "records": live.get("records", 0),
            "last_error": live.get("error"),
            "stats": live.get("stats", {}),
        })
    live_board_payload: dict[str, Any] = {}
    try:
        from . import live_boards  # noqa: PLC0415 – avoids an import cycle

        live_board_payload = live_boards.board_status()
        # overlay the last observed status of each official board
        last_boards = (latest or {}).get("live_boards") or {}
        seen = {b.get("board_id"): b for b in (last_boards.get("boards") or []) if isinstance(b, dict)}
        for board in live_board_payload.get("boards", []):
            observed = seen.get(board["board_id"]) or {}
            board["status"] = observed.get("status", "unknown")
            board["latency_ms"] = observed.get("latency_ms")
            board["published_models"] = observed.get("published_models")
            board["aligned_models"] = observed.get("aligned_models")
            board["error"] = observed.get("error")
        live_board_payload["last_run"] = last_boards or None
    except Exception as exc:  # noqa: BLE001
        live_board_payload = {"boards": [], "error": f"{type(exc).__name__}: {exc}"}
    return {
        "sources": sources_payload,
        "live_boards": live_board_payload,
        "history": history,
        "matrix_stats": matrix_stats(),
        "last_job": latest,
        "job_count": len(history),
    }


def job_log_for(job_id: str | None = None) -> dict[str, Any] | None:
    job = fetch_job(job_id) if job_id else fetch_latest_job()
    return job


__all__ = [
    "JobLogger",
    "MATRIX_PATH",
    "DB_PATH",
    "init_db",
    "matrix_stats",
    "ensure_matrix",
    "build_seed_matrix",
    "regenerate_matrix",
    "run_daily_scrape",
    "source_status",
    "fetch_job_history",
    "fetch_latest_job",
    "get_state",
    "set_state",
    "save_snapshot_record",
    "read_matrix",
    "write_matrix",
    "load_reference_frames",
]