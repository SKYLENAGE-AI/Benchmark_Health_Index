"""BHI computation & multi-snapshot data service.

The service wraps the untouched research pipeline (``main.run_standard_pipeline``
and the ``src/`` algorithm modules) and exposes everything the web platform
needs:

* standard pipeline execution per snapshot (``run_pipeline_for_snapshot``)
* snapshot discovery / loading / comparison (``list_snapshots`` …)
* benchmark taxonomy (``infer_category``)
* interactive parameter sandbox (``run_custom_sandbox``)
* single benchmark deep diagnostics (``get_benchmark_detail``)
* experiment & robustness aggregation (``get_experiments_data``)
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
import shutil
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from . import (benchmark_audit, benchmark_facts, benchmark_family_coverage, benchmark_groups,
               benchmark_links, benchmark_metadata_queue, benchmark_rank_history,
               catalog, scraper, snapshot_publication)
from .scraper import (
    APRIL_DIR,
    JUNE_DIR,
    MATRIX_METADATA_COLUMNS,
    MATRIX_PATH,
    PROJECT_ROOT,
    SNAPSHOT_ROOT,
    JobLogger,
)

OUTPUT_DIR = scraper.OUTPUT_DIR
EXPERIMENTS_DIR = OUTPUT_DIR / "experiments"
CAPABILITIES_DIR_NAME = "capabilities"

RESULT_FILES = [
    "final_bhi_rankings.csv",
    "capability_discrimination_final.csv",
    "anti_saturation_results.csv",
    "impact_results.csv",
    "benchmark_inclusion_report.csv",
]

SNAPSHOT_DATES = {
    "june_historical": "2026-06-30",
    "april_baseline": "2026-04-30",
}

SNAPSHOT_LABELS = {
    "latest_daily": "最新每日自动扒取快照",
    "june_historical": "2026-06 历史快照（133 模型 / 185 Benchmarks）",
    "april_baseline": "2026-04 基线快照（117 模型 / 158 Benchmarks）",
}

MODEL_COUNT_APRIL = 117
MODEL_COUNT_JUNE = 133

_SNAPSHOT_CACHE: dict[str, dict[str, Any]] = {}
_CACHE_LOCK = threading.RLock()
_MATRIX_CACHE: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _finite(value: Any) -> float | None:
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _round(value: Any, ndigits: int = 4) -> float | None:
    fv = _finite(value)
    return None if fv is None else round(fv, ndigits)


def _to_builtin(value: Any) -> Any:
    """Recursively convert numpy/pandas objects into JSON-safe builtins."""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _finite(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if value is pd.NaT or value is None:
        return None
    if isinstance(value, (str, int, bool)):
        return value
    return value


def _json_safe(payload: Any) -> Any:
    """Last-chance sanitiser: no NaN / Infinity may escape to the API."""
    payload = _to_builtin(payload)
    if isinstance(payload, float) and not math.isfinite(payload):
        return None
    return payload


def _spearman(a: pd.Series, b: pd.Series) -> float | None:
    joined = pd.concat([a, b], axis=1).dropna()
    if len(joined) < 3:
        return None
    if joined.iloc[:, 0].nunique() < 2 or joined.iloc[:, 1].nunique() < 2:
        return None
    rho = scipy_stats.spearmanr(joined.iloc[:, 0], joined.iloc[:, 1]).statistic
    return _finite(rho)


def _kendall(a: pd.Series, b: pd.Series) -> float | None:
    joined = pd.concat([a, b], axis=1).dropna()
    if len(joined) < 3:
        return None
    tau = scipy_stats.kendalltau(joined.iloc[:, 0], joined.iloc[:, 1]).statistic
    return _finite(tau)


def infer_category(benchmark_name: str) -> str:
    """Domain classifier for benchmarks (see ``web_app.catalog``)."""
    return catalog.infer_category(benchmark_name)


def tier_for_bhi(bhi: float | None) -> str:
    return catalog.tier_for_bhi(bhi)


# --------------------------------------------------------------------------- #
# Snapshot registry
# --------------------------------------------------------------------------- #
def normalize_snapshot_id(snapshot: str | None) -> str:
    if not snapshot:
        return "latest_daily"
    key = str(snapshot).strip()
    if key in ("latest", "today", "latest_daily", "daily"):
        return "latest_daily"
    if key in ("june", "june_2026", "historical"):
        return "june_historical"
    if key in ("april", "april_2026", "baseline"):
        return "april_baseline"
    return key


def _snapshot_dir(snapshot_id: str) -> Path | None:
    snapshot_id = normalize_snapshot_id(snapshot_id)
    if snapshot_id == "june_historical":
        return JUNE_DIR
    if snapshot_id == "april_baseline":
        return APRIL_DIR
    if snapshot_id == "latest_daily":
        if published := snapshot_publication.current(SNAPSHOT_ROOT):
            return published
        latest = SNAPSHOT_ROOT / "latest_daily"
        if (latest / "final_bhi_rankings.csv").exists():
            return latest
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", snapshot_id):
        return None
    candidate = SNAPSHOT_ROOT / snapshot_id
    if snapshot_id.startswith(snapshot_publication.ARCHIVE_PREFIX) and not (candidate / "release_manifest.json").is_file():
        return None
    if (candidate / "final_bhi_rankings.csv").exists():
        return candidate
    return None


def snapshot_matrix_path(snapshot_id: str = "latest_daily", *, directory: Path | None = None) -> Path | None:
    directory = directory if directory is not None else _snapshot_dir(snapshot_id)
    if directory and (directory / snapshot_publication.INPUT).is_file():
        return directory / snapshot_publication.INPUT
    if normalize_snapshot_id(snapshot_id) == "latest_daily" and directory == SNAPSHOT_ROOT / "latest_daily":
        path = scraper.DAILY_RANKING_INPUT_PATH
        return path if path.is_file() else None
    return None


@lru_cache(maxsize=64)
def _snapshot_ranking_summary(path, _mtime_ns, _size):
    frame = pd.read_csv(path)
    frame, _, grouped = _group_rankings(frame, frame['Benchmark'])
    if frame.empty:
        return 0, None
    best = frame.iloc[0]
    name = str(best['Benchmark'])
    return len(frame), {'benchmark': name, 'display_benchmark': (
        grouped[name][1]['label'] if name in grouped else benchmark_groups.display_name(name)), 'bhi': _round(best['BHI'])}


def discover_snapshots(*, summary_only: bool = False) -> list[dict[str, Any]]:
    """List every available snapshot with lightweight metadata."""
    items: list[dict[str, Any]] = []

    def _describe(snapshot_id: str, path: Path, kind: str) -> dict[str, Any]:
        meta_path = path / "run_metadata.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        rankings = path / "final_bhi_rankings.csv"
        ranked = None if summary_only else 0
        top = None
        if not summary_only and rankings.exists():
            stamp = rankings.stat()
            ranked, top = _snapshot_ranking_summary(rankings, stamp.st_mtime_ns, stamp.st_size)
        stat = meta_path.stat() if meta_path.exists() else path.stat()
        snapshot_date = meta.get("snapshot_date")
        if snapshot_id in SNAPSHOT_DATES:
            snapshot_date = SNAPSHOT_DATES[snapshot_id]
        elif not snapshot_date and re.match(r"\d{4}-\d{2}-\d{2}", snapshot_id):
            snapshot_date = snapshot_id
        if not snapshot_date:
            snapshot_date = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).date().isoformat()
        return {
            "snapshot_id": snapshot_id,
            "label": SNAPSHOT_LABELS.get(snapshot_id, f"每日快照 {snapshot_date}"),
            "kind": kind,
            "snapshot_date": snapshot_date,
            "total_models": int(meta.get("total_model_count")
                                or (MODEL_COUNT_JUNE if "june" in snapshot_id
                                    else MODEL_COUNT_APRIL if "april" in snapshot_id else 0)),
            "raw_benchmarks": int(meta.get("raw_benchmark_count") or 0),
            "ranked_benchmarks": ranked,
            "critic_weights": meta.get("critic_weights") or {},
            "s_disc_internal_weights": meta.get("s_disc_internal_weights") or {},
            "top_benchmark": top,
            "created_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
            "is_daily": kind in {"latest", "observed_daily"},
            "generation": path.name if kind in {"latest", "observed_daily"} else None,
        }

    latest = _snapshot_dir("latest_daily")
    if latest:
        items.append(_describe("latest_daily", latest, "latest"))
    for path in sorted(SNAPSHOT_ROOT.glob("run-*"), reverse=True):
        if path != latest and _snapshot_dir(path.name):
            items.append(_describe(path.name, path, "observed_daily"))
    if JUNE_DIR.exists():
        items.append(_describe("june_historical", JUNE_DIR, "historical"))
    if APRIL_DIR.exists():
        items.append(_describe("april_baseline", APRIL_DIR, "baseline"))
    if SNAPSHOT_ROOT.exists():
        legacy = [p for pattern in ("20*", "manual-*") for p in SNAPSHOT_ROOT.glob(pattern) if p.is_dir()]
        for path in sorted(legacy, reverse=True):
            if not (path / "final_bhi_rankings.csv").exists():
                continue
            items.append(_describe(path.name, path, "daily"))
    return items


def snapshot_created_order() -> list[str]:
    order = []
    if APRIL_DIR.exists():
        order.append("april_baseline")
    if JUNE_DIR.exists():
        order.append("june_historical")
    order.append("latest_daily")
    return order


# --------------------------------------------------------------------------- #
# Snapshot loading
# --------------------------------------------------------------------------- #
@dataclass
class SnapshotData:
    snapshot_id: str
    snapshot_date: str
    label: str
    directory: Path
    frame: pd.DataFrame                       # merged ranking table
    rankings: pd.DataFrame
    disc: pd.DataFrame
    sat: pd.DataFrame
    impact: pd.DataFrame
    inclusion: pd.DataFrame
    critic_weights: dict[str, float]
    internal_weights: dict[str, float]
    total_models: int
    raw_benchmarks: int
    metadata: dict[str, Any]
    loaded_at: float


def _path_stamp(path: Path) -> tuple[float, float]:
    files = [path / name for name in RESULT_FILES if (path / name).exists()]
    if not files:
        return (0.0, 0.0)
    mtimes = [f.stat().st_mtime for f in files]
    return (max(mtimes), sum(mtimes))


def load_snapshot(snapshot_id: str = "latest_daily", use_cache: bool = True) -> SnapshotData:
    snapshot_id = normalize_snapshot_id(snapshot_id)
    path = _snapshot_dir(snapshot_id)
    if path is None:
        raise FileNotFoundError(f"Unknown or unavailable snapshot: {snapshot_id}")
    stamp = _path_stamp(path)
    with _CACHE_LOCK:
        cached = _SNAPSHOT_CACHE.get(snapshot_id)
        if cached and use_cache and cached["stamp"] == stamp:
            return cached["data"]

    rankings = pd.read_csv(path / "final_bhi_rankings.csv")
    disc = pd.read_csv(path / "capability_discrimination_final.csv")
    sat = pd.read_csv(path / "anti_saturation_results.csv")
    impact = pd.read_csv(path / "impact_results.csv")
    inclusion = pd.read_csv(path / "benchmark_inclusion_report.csv")

    metadata: dict[str, Any] = {}
    meta_path = path / "run_metadata.json"
    if meta_path.exists():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}

    merged = rankings.copy().set_index("Benchmark")
    for extra in (disc, sat, impact):
        columns = [c for c in extra.columns if c != "Benchmark" and c not in merged.columns]
        if columns:
            merged = merged.join(extra.set_index("Benchmark")[columns], how="left")
    merged = merged.reset_index()

    merged["Category"] = [infer_category(name) for name in merged["Benchmark"]]
    merged = merged.sort_values(["BHI", "S_Imp"], ascending=False, kind="mergesort").reset_index(drop=True)
    merged["Rank"] = np.arange(1, len(merged) + 1)
    merged["Tier"] = [tier_for_bhi(v) for v in merged["BHI"]]

    total_models = int(metadata.get("total_model_count")
                       or (impact["Total_Models"].dropna().max() if len(impact) else 0)
                       or (MODEL_COUNT_JUNE if "june" in snapshot_id else MODEL_COUNT_APRIL))
    merged["Total_Models"] = merged.get("Total_Models", total_models).fillna(total_models).astype(int)
    if "N_Models" in merged.columns:
        merged["Coverage_Rate"] = (merged["N_Models"].fillna(0) / max(total_models, 1)).clip(0, 1)
    else:
        merged["N_Models"] = merged.get("N_Models_With_Score", 0)
        merged["Coverage_Rate"] = (merged["N_Models"].fillna(0) / max(total_models, 1)).clip(0, 1)

    critic_weights = metadata.get("critic_weights") or _derive_critic_weights(merged)
    internal_weights = metadata.get("s_disc_internal_weights") or _derive_internal_weights(disc)

    snapshot_date = metadata.get("snapshot_date") or (
        snapshot_id if re.match(r"\d{4}-\d{2}-\d{2}", snapshot_id)
        else "2026-06-30" if snapshot_id == "june_historical"
        else "2026-04-30" if snapshot_id == "april_baseline"
        else datetime.fromtimestamp(stamp[0], tz=timezone.utc).date().isoformat()
    )
    if snapshot_id in ("june_historical", "april_baseline"):
        # historical provenance dates from the paper
        snapshot_date = SNAPSHOT_DATES[snapshot_id]
    data = SnapshotData(
        snapshot_id=snapshot_id,
        snapshot_date=snapshot_date,
        label=SNAPSHOT_LABELS.get(snapshot_id, f"每日快照 {snapshot_id}"),
        directory=path,
        frame=merged,
        rankings=rankings,
        disc=disc,
        sat=sat,
        impact=impact,
        inclusion=inclusion,
        critic_weights={k: float(v) for k, v in critic_weights.items()},
        internal_weights={k: float(v) for k, v in internal_weights.items()},
        total_models=total_models,
        raw_benchmarks=int(metadata.get("raw_benchmark_count") or len(inclusion)),
        metadata=metadata,
        loaded_at=time.time(),
    )
    with _CACHE_LOCK:
        _SNAPSHOT_CACHE[snapshot_id] = {"stamp": stamp, "data": data}
    return data


def invalidate_snapshot_cache(snapshot_id: str | None = None) -> None:
    with _CACHE_LOCK:
        if snapshot_id is None:
            _SNAPSHOT_CACHE.clear()
        else:
            _SNAPSHOT_CACHE.pop(normalize_snapshot_id(snapshot_id), None)


def _derive_critic_weights(merged: pd.DataFrame) -> dict[str, float]:
    subset = merged[["S_Disc", "S_Sat", "S_Imp"]].dropna()
    if subset.empty:
        return {"s_disc": 1 / 3, "s_sat": 1 / 3, "s_imp": 1 / 3}
    std = subset.std()
    conflict = (1 - subset.corr()).sum()
    c_metric = std * conflict
    weights = c_metric / c_metric.sum()
    return {"s_disc": float(weights["S_Disc"]), "s_sat": float(weights["S_Sat"]),
            "s_imp": float(weights["S_Imp"])}


def _derive_internal_weights(disc: pd.DataFrame) -> dict[str, float]:
    if {"Robust_CV", "EDR"}.issubset(disc.columns) and len(disc) > 2:
        sub = disc[["Robust_CV", "EDR"]]
        norm = (sub - sub.min()) / (sub.max() - sub.min() + 1e-9)
        std = norm.std()
        if std.sum() > 0:
            w = std / std.sum()
            return {"robust_cv": float(w["Robust_CV"]), "edr": float(w["EDR"])}
    return {"robust_cv": 0.5, "edr": 0.5}


def _previous_snapshot_for(snapshot_id: str) -> str | None:
    snapshot_id = normalize_snapshot_id(snapshot_id)
    if snapshot_id == "latest_daily" or snapshot_id.startswith(snapshot_publication.ARCHIVE_PREFIX):
        current = _snapshot_dir(snapshot_id)
        predecessors = [path for path in SNAPSHOT_ROOT.glob('run-*') if (path / 'release_manifest.json').is_file()
                        and current is not None and path.name < current.name]
        return max(predecessors).name if predecessors else ("june_historical" if JUNE_DIR.exists() else None)
    if snapshot_id == "june_historical":
        return "april_baseline" if APRIL_DIR.exists() else None
    if snapshot_id == "april_baseline":
        return None
    daily = sorted([p.name for p in SNAPSHOT_ROOT.glob("20*") if p.is_dir()])
    if snapshot_id in daily:
        idx = daily.index(snapshot_id)
        if idx > 0:
            return daily[idx - 1]
        return "june_historical" if JUNE_DIR.exists() else None
    return None


# --------------------------------------------------------------------------- #
# Rankings
# --------------------------------------------------------------------------- #
def build_rankings_table(snapshot_id: str = "latest_daily",
                         compare_to: str | None = None) -> pd.DataFrame:
    """Merged leaderboard with rank / BHI delta versus a reference snapshot."""
    snapshot_id = normalize_snapshot_id(snapshot_id)
    data = load_snapshot(snapshot_id)
    frame = data.frame.copy()
    frame["Category"] = [infer_category(name) for name in frame["Benchmark"]]

    compare_id = normalize_snapshot_id(compare_to) if compare_to else _previous_snapshot_for(snapshot_id)
    if compare_id and compare_id != snapshot_id:
        try:
            ref = load_snapshot(compare_id)
        except FileNotFoundError:
            ref = None
        if ref is not None:
            ref_frame = ref.frame[["Benchmark", "Rank", "BHI"]].rename(
                columns={"Rank": "Ref_Rank", "BHI": "Ref_BHI"})
            frame = frame.merge(ref_frame, on="Benchmark", how="left")
            frame["rank_delta"] = frame["Ref_Rank"] - frame["Rank"]
            frame["bhi_delta"] = (frame["BHI"] - frame["Ref_BHI"] if
                                  (data.directory / 'score_provenance.json').is_file() ==
                                  (ref.directory / 'score_provenance.json').is_file() and
                                  _impact_scope(data.metadata) == _impact_scope(ref.metadata) and
                                   _saturation_rule(data.metadata) == _saturation_rule(ref.metadata) else np.nan)
            frame["is_new"] = frame["Ref_Rank"].isna()
        else:
            frame["rank_delta"] = np.nan
            frame["bhi_delta"] = np.nan
            frame["is_new"] = False
    else:
        frame["rank_delta"] = np.nan
        frame["bhi_delta"] = np.nan
        frame["is_new"] = False

    def _norm_tag(value: Any) -> str:
        bhi = _finite(value)
        if bhi is None:
            return "Standard"
        return "Open-bound" if bhi > 0.98 else "Standard"

    frame["norm_tag"] = [_norm_tag(v) for v in frame["S_Disc"]]
    frame.attrs["compare_to"] = compare_id
    frame.attrs["snapshot_id"] = snapshot_id
    return frame


def _strategy_order(name, item):
    return benchmark_groups.strategy_order(name, item)


def _group_rankings(table, inclusion_names, *, positive_impact=False):
    if positive_impact:
        table = table.loc[table['S_Imp'] > 0]
    groups = benchmark_groups.index(inclusion_names)
    grouped_names = {name: (group_id, item) for group_id, group in groups.items() if len(group) > 1
                     for name, item in group.items()}
    # Choose the declared representative metric, not the best BHI score.
    primary = {}
    for name in table["Benchmark"]:
        if name in grouped_names:
            group_id, item = grouped_names[name]
            key = _strategy_order(name, item)
            if group_id not in primary or key < primary[group_id][0]:
                primary[group_id] = (key, name)
    visible = table.loc[table["Benchmark"].map(lambda name: name not in grouped_names or
                        primary[grouped_names[name][0]][1] == name)].drop_duplicates("Benchmark").copy()
    if "Rank" in visible:
        visible = visible.sort_values("Rank", kind="stable")
        visible["strategy_rank"] = visible["Rank"]
        visible["Rank"] = np.arange(1, len(visible) + 1)
    return visible, groups, grouped_names


def _excluded_groups(inclusion, ranked_names):
    ranked_keys = {benchmark_groups.family_key(name) for name in ranked_names}
    groups = {}
    for row in inclusion.to_dict('records'):
        name = row['Benchmark']
        key = benchmark_groups.family_key(name)
        if key in ranked_keys or row.get('Included_In_Final'):
            continue
        groups.setdefault(key, []).append(row)
    return groups


def _benchmark_evidence(snapshot_id, *, directory=None):
    directory = directory if directory is not None else _snapshot_dir(snapshot_id)
    if directory is None:
        return {}
    try:
        return json.loads((directory / scraper.vendor_reports.EVIDENCE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _benchmark_link(name, family, board_url=None):
    if not board_url:
        from .live_boards import BOARDS
        board_url = next((board.get("page") for board in BOARDS.values() if board.get("matrix_row") == name), None)
    return benchmark_links.project_link(name, family, board_url)


def _benchmark_source_fields(name, family=None, board_url=None):
    return {"benchmark_link": _benchmark_link(name, family, board_url),
            "benchmark_visibility": benchmark_links.benchmark_visibility(name)}


def _facts_with_board(name, family, board_metadata=None, *, sources=()):
    from .benchmark_facts_catalog import apply_count_review

    facts = apply_count_review(benchmark_facts.get_benchmark_facts(name, family), name, sources)
    if board_metadata:
        url = board_metadata['source_url']
        facts['benchmark'] = dict(facts.get('benchmark') or {}, description=board_metadata['description'],
                                  description_source_url=url)
        added = {'benchmark': url}
        if board_metadata.get('task_count') and not facts.get('task_count_review'):
            fact = board_metadata['task_count']
            facts['task_count'], facts['task_count_reason'] = fact, None
            added['task_count'] = fact['source_url']
        facts['unresolved'] = [row for row in facts['unresolved'] if row['field'] not in added]
        facts['verified'] = [row for row in facts['verified'] if row['field'] not in added]
        facts['verified'].extend({'field': k, 'source_url': v} for k, v in added.items())
    return facts


def get_metadata_queue(*, limit: int = 20, offset: int = 0, new_only: bool = False):
    data = load_snapshot('latest_daily')
    generation = data.directory.name
    previous = _previous_snapshot_for(generation if generation.startswith(snapshot_publication.ARCHIVE_PREFIX) else data.snapshot_id)
    try:
        before = load_snapshot(previous) if previous and previous.startswith(snapshot_publication.ARCHIVE_PREFIX) else None
    except FileNotFoundError:
        before = None
    evidence = _benchmark_evidence(data.snapshot_id, directory=data.directory)
    boards = {row.get('benchmark'): row for row in evidence.get('official_boards', []) if row.get('valid_models')}
    board_sources = {}
    for key in ('official_board_cells', 'live_board_cells'):
        for cell in evidence.get(key, ()):
            board_sources.setdefault(cell.get('benchmark'), set()).add(cell.get('source_id'))
    items, summary = benchmark_metadata_queue.build_queue(
        data.inclusion['Benchmark'], before.inclusion['Benchmark'] if before is not None else None,
        fact_lookup=lambda name, family: _facts_with_board(name, family, boards.get(name, {}).get('benchmark_metadata'),
                                                          sources=board_sources.get(name, ())),
        project_lookup=lambda name: _benchmark_link(name, benchmark_groups.descriptor(name), boards.get(name, {}).get('url')),
        evidence=evidence, ranked_names=data.frame['Benchmark'],
    )
    if new_only:
        items = [item for item in items if item['new']]
    return {'generation': generation, 'snapshot_date': data.snapshot_date,
            'previous_generation': before.directory.name if before is not None else None,
            'summary': summary, 'total': len(items), 'items': items[offset:offset + limit]}


def _first_ranked_for(data):
    """Exclude uploads and future generations from the published rank history."""
    if not data.directory.name.startswith(snapshot_publication.ARCHIVE_PREFIX):
        return {}, set()
    daily = []
    for path in sorted(SNAPSHOT_ROOT.glob('run-*')):
        if path.name > data.directory.name or not (path / 'release_manifest.json').is_file():
            continue
        try:
            date_text = json.loads((path / 'run_metadata.json').read_text(encoding='utf-8'))['snapshot_date']
            daily.append((date.fromisoformat(date_text), benchmark_rank_history.ranked_families(path / 'final_bhi_rankings.csv')))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    known = []
    for sid, path in (('april_baseline', APRIL_DIR), ('june_historical', JUNE_DIR), ('latest_daily', SNAPSHOT_ROOT / 'latest_daily')):
        try:
            day = SNAPSHOT_DATES.get(sid)
            if not day:
                day = json.loads((path / 'run_metadata.json').read_text(encoding='utf-8'))['snapshot_date']
            day = date.fromisoformat(day)
            if daily and day <= daily[0][0]:
                known.append((day, benchmark_rank_history.ranked_families(path / 'final_bhi_rankings.csv')))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return benchmark_rank_history.collect_first_ranked(known, daily)


def _impact_scope(metadata):
    return (metadata.get('configuration') or {}).get('impact_scope', 'strategy')


def _normalize_impact(scope):
    return benchmark_family_coverage.IMPACT_VERSION if scope is True else scope


def _saturation_rule(metadata):
    return bool((metadata.get('configuration') or {}).get('negative_slope_static'))


def _archived_saturation_rule(matrix_path):
    if matrix_path.name != snapshot_publication.INPUT:
        return False
    try:
        return _saturation_rule(json.loads((matrix_path.parent / 'run_metadata.json').read_text(encoding='utf-8')))
    except (OSError, ValueError):
        return False


def _archived_family_impact(directory):
    if directory is None:
        return False
    try:
        scope = _impact_scope(json.loads((directory / 'run_metadata.json').read_text(encoding='utf-8')))
        return scope if scope in benchmark_family_coverage.FAMILY_SCOPES else False
    except (OSError, ValueError):
        return False


def _coverage_by_source(data):
    if (data.directory / 'release_manifest.json').is_file() and (data.directory / 'score_provenance.json').is_file():
        return benchmark_family_coverage.coverage_by_source(data.directory)
    return {}


def _positive_impact(data):
    return _impact_scope(data.metadata) == benchmark_family_coverage.REPORT_IMPACT_VERSION


def get_potential_rankings(snapshot):
    from .potential_benchmarks import rank_candidates

    data = load_snapshot(snapshot)
    if _impact_scope(data.metadata) != benchmark_family_coverage.REPORT_IMPACT_VERSION:
        return {'generation': data.directory.name, 'items': [], 'available': False}
    rankings = get_rankings(data.directory.name, compare_to=None, include_zero_impact=True)
    return rank_candidates(rankings['items'], _coverage_by_source(data), data.critic_weights,
                           generation=data.directory.name, snapshot_date=data.snapshot_date)


def _published_family_coverage(data, evidence):
    path = data.directory
    if (evidence.get('score_provenance_summary') and (path / 'release_manifest.json').is_file()
            and (path / snapshot_publication.INPUT).is_file()):
        return benchmark_family_coverage.for_generation(path, display_groups=True)
    return {}


def get_rankings(snapshot: str = "latest_daily", compare_to: str | None = "june_historical",
                 category: str = "all", tier: str = "all", search: str = "",
                 sort_by: str = "BHI", order: str = "desc", *, include_zero_impact=False) -> dict[str, Any]:
    table = build_rankings_table(snapshot, compare_to)
    data = load_snapshot(snapshot)
    filtered, groups, grouped_names = _group_rankings(table, data.inclusion["Benchmark"],
                                                    positive_impact=_positive_impact(data) and not include_zero_impact)
    displayed_total = len(filtered)
    first_ranked, confirmed_first = _first_ranked_for(data)
    today = datetime.now(timezone.utc).date()
    compare_id = table.attrs.get("compare_to")
    if compare_id and compare_id != data.snapshot_id:
        try:
            ref = load_snapshot(compare_id)
        except FileNotFoundError:
            pass
        else:
            ref_visible, _, _ = _group_rankings(ref.frame, ref.inclusion["Benchmark"], positive_impact=_positive_impact(ref))
            ref_ranks = ref_visible.set_index(ref_visible["Benchmark"].map(benchmark_groups.family_key))["Rank"]
            matched = filtered["Benchmark"].map(benchmark_groups.family_key).map(ref_ranks)
            filtered["rank_delta"] = matched - filtered["Rank"]
    evidence = _benchmark_evidence(data.snapshot_id, directory=data.directory)
    board_urls = {b.get("benchmark"): b.get("url") for b in evidence.get("official_boards", [])}
    impact_scope = _impact_scope(data.metadata)
    uses_family_impact = impact_scope in benchmark_family_coverage.FAMILY_SCOPES
    family_coverage = _published_family_coverage(data, evidence) if uses_family_impact else {}
    if family_coverage:
        shown = filtered['Benchmark'].map(lambda name: family_coverage.get(benchmark_groups.family_key(name), {}))
        filtered = filtered.assign(
            display_coverage=shown.map(lambda c: c['distinct_models'] / c['snapshot_models'] if c.get('snapshot_models') else None)
                                .fillna(filtered['Coverage_Rate']),
        )
    if category and category.lower() not in ("all", ""):
        filtered = filtered[filtered["Category"].str.lower() == category.strip().lower()]
    if tier and tier.lower() not in ("all", ""):
        filtered = filtered[filtered["Tier"].str.lower() == tier.strip().lower()]
    if search:
        needle = search.strip().lower()
        filtered = filtered[filtered["Benchmark"].map(lambda name: needle in name.casefold() or (
            name in grouped_names and any(needle in variant.casefold() for variant in groups[grouped_names[name][0]])
        ))]

    sort_column = {
        "bhi": "BHI", "rank": "Rank", "s_disc": "S_Disc", "s_sat": "S_Sat", "s_imp": "S_Imp",
        "robust_cv": "Robust_CV", "edr": "EDR", "s_static": "S_Static", "s_dynamic": "S_Dynamic",
        "n_models": "N_Models", "coverage_rate": "Coverage_Rate", "benchmark": "Benchmark",
        "category": "Category", "rank_delta": "rank_delta", "bhi_delta": "bhi_delta",
    }.get(str(sort_by).lower(), "BHI")
    if family_coverage and sort_column == 'Coverage_Rate':
        sort_column = 'display_coverage'
    if sort_column in filtered.columns:
        ascending = str(order).lower() == "asc"
        filtered = filtered.sort_values(sort_column, ascending=ascending, kind="mergesort")

    channel_coverage = _coverage_by_source(data)
    items = []
    for _, row in filtered.iterrows():
        rank_delta = row.get("rank_delta")
        bhi_delta = row.get("bhi_delta")
        n_models_with_score = row.get("N_Models_With_Score")
        name = row["Benchmark"]
        key = benchmark_rank_history.rank_history_key(name)
        first_day = first_ranked.get(key)
        is_new = key in confirmed_first and benchmark_rank_history.is_recent_ranked(first_day, as_of=today)
        group = None
        adoption = family_coverage.get(benchmark_groups.family_key(name))
        if name in grouped_names:
            group_id, item = grouped_names[name]
            group = dict(item, title=benchmark_groups.strategy_title(name, item),
                         strategy_count=len(groups[group_id]), search_terms=list(groups[group_id]))
        items.append({
            "rank": int(row["Rank"]),
            "strategy_rank": int(row["strategy_rank"]),
            "benchmark": str(name),
            "benchmark_group": group,
            **_benchmark_source_fields(name, group, board_urls.get(name)),
            "category": str(row["Category"]),
            "bhi": _round(row["BHI"]),
            "s_disc": _round(row["S_Disc"]),
            "s_sat": _round(row["S_Sat"]),
            "s_imp": _round(row["S_Imp"]),
            "robust_cv": _round(row.get("Robust_CV")),
            "edr": _round(row.get("EDR")),
            "s_static": _round(row.get("S_Static")),
            "s_dynamic": _round(row.get("S_Dynamic")),
            "n_models": int(n_models_with_score) if _finite(n_models_with_score) is not None
            else int(_finite(row.get("N_Models")) or 0),
            "total_models": int(row.get("Total_Models") or data.total_models),
            "coverage_rate": _round(row.get("Coverage_Rate")),
            "tier": str(row["Tier"]),
            'family_coverage': adoption,
            'source_coverage': {k: v for k, v in channel_coverage.get(benchmark_groups.family_key(name), {}).items() if k != 'board_sources'},
            'impact_scope': impact_scope,
            "rank_delta": None if pd.isna(rank_delta) else int(rank_delta),
            "bhi_delta": None if pd.isna(bhi_delta) else _round(bhi_delta),
            "is_new": is_new,
            "first_ranked_date": first_day.isoformat() if first_day and key in confirmed_first else None,
            "norm_tag": str(row.get("norm_tag")),
        })

    inclusion = data.inclusion
    excluded = _excluded_groups(inclusion, table["Benchmark"])
    excluded_samples = []
    for strategies in list(excluded.values())[:50]:
        row = max(strategies, key=lambda x: int(x.get("Disc_Valid_Count") or 0))
        excluded_samples.append({
            "benchmark": str(row["Benchmark"]),
            **_benchmark_source_fields(row["Benchmark"], board_url=board_urls.get(row["Benchmark"])),
            "display_benchmark": benchmark_groups.family_label(row["Benchmark"]) if len(strategies) > 1 else benchmark_groups.display_name(row["Benchmark"]),
            "strategy_count": len(strategies),
            "category": infer_category(row["Benchmark"]),
            "disc_valid_count": int(row.get("Disc_Valid_Count") or 0),
            "sat_valid_count": int(row.get("Sat_Valid_Count") or 0),
            "impact_evaluated_count": int(row.get("Impact_Evaluated_Count") or 0),
            "reason": str(row.get("Exclusion_Reason") or ""),
        })

    return {
        "snapshot_id": data.snapshot_id,
        "snapshot_label": data.label,
        "snapshot_date": data.snapshot_date,
        "generation": data.directory.name,
        "data_scope": ('observed_only' if evidence.get('score_provenance_summary') else
                       'historical' if data.snapshot_id in {'april_baseline', 'june_historical'} else 'legacy_or_custom'),
        "coverage": evidence.get('coverage'),
        'impact_scope': impact_scope,
        "compare_to": table.attrs.get("compare_to"),
        "critic_weights": {
            "s_disc": _round(data.critic_weights.get("s_disc")),
            "s_sat": _round(data.critic_weights.get("s_sat")),
            "s_imp": _round(data.critic_weights.get("s_imp")),
        },
        "total": int(len(filtered)),
        "total_unfiltered": int(displayed_total),
        "items": items,
        "inclusion_report_summary": {
            "included": int(displayed_total),
            "included_strategies": int(len(table)),
            "excluded": int(len(excluded)),
            "excluded_samples": excluded_samples,
        },
    }


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
def _tier_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = {"Excellent": 0, "Healthy": 0, "Moderate": 0, "Saturated": 0}
    for value in frame["BHI"]:
        tier = tier_for_bhi(_finite(value))
        key = "Saturated" if tier == "Saturated" else tier
        counts[key] = counts.get(key, 0) + 1
    return counts


def get_overview(snapshot: str = "latest_daily") -> dict[str, Any]:
    data = load_snapshot(snapshot)
    all_rows = build_rankings_table(snapshot, None)
    table, _, grouped_names = _group_rankings(all_rows, data.inclusion["Benchmark"], positive_impact=_positive_impact(data))
    evidence = _benchmark_evidence(data.snapshot_id, directory=data.directory)
    board_urls = {b.get("benchmark"): b.get("url") for b in evidence.get("official_boards", []) if b.get("valid_models")}
    critic = {
        "s_disc": _round(data.critic_weights.get("s_disc")),
        "s_sat": _round(data.critic_weights.get("s_sat")),
        "s_imp": _round(data.critic_weights.get("s_imp")),
    }
    internal = {
        "robust_cv": _round(data.internal_weights.get("robust_cv")),
        "edr": _round(data.internal_weights.get("edr")),
    }
    category_counts: dict[str, int] = {}
    for value in table["Category"]:
        category_counts[value] = category_counts.get(value, 0) + 1
    ordered_categories = {name: category_counts[name] for name in catalog.CATEGORY_ORDER
                          if name in category_counts}
    for name, value in sorted(category_counts.items()):
        if name not in ordered_categories:
            ordered_categories[name] = value

    top = []
    for _, row in table.head(10).iterrows():
        name = str(row["Benchmark"])
        top.append({
            "rank": int(row["Rank"]),
            "benchmark": name,
            "display_benchmark": grouped_names[name][1]["label"] if name in grouped_names else benchmark_groups.display_name(name),
            **_benchmark_source_fields(name, board_url=board_urls.get(name)),
            "category": str(row["Category"]),
            "bhi": _round(row["BHI"]),
            "s_disc": _round(row["S_Disc"]),
            "s_sat": _round(row["S_Sat"]),
            "s_imp": _round(row["S_Imp"]),
            "tier": str(row["Tier"]),
            "n_models": int(_finite(row.get("N_Models_With_Score")) or 0),
        })

    tier_counts = _tier_counts(table)
    inclusion = data.inclusion
    excluded = len(_excluded_groups(inclusion, all_rows["Benchmark"]))

    return {
        "snapshot_id": data.snapshot_id,
        "snapshot_label": data.label,
        "snapshot_date": data.snapshot_date,
        "total_models": int(data.total_models),
        "raw_benchmarks": int(data.raw_benchmarks),
        "ranked_benchmarks": int(len(table)),
        "ranked_scoring_strategies": int(len(all_rows)),
        "excluded_benchmarks": excluded,
        "critic_weights": critic,
        "s_disc_internal_weights": internal,
        "tier_counts": tier_counts,
        "category_counts": ordered_categories,
        "top_benchmarks": top,
        "mean_bhi": _round(table["BHI"].mean()),
        "median_bhi": _round(table["BHI"].median()),
        "available_snapshots": [item['snapshot_id'] for item in discover_snapshots(summary_only=True)],
    }


# --------------------------------------------------------------------------- #
# Benchmark detail
# --------------------------------------------------------------------------- #
def _resolve_benchmark_name(name: str) -> str | None:
    target = str(name or "").strip()
    if not target:
        return None
    snapshots = discover_snapshots(summary_only=True)
    for snapshot in snapshots:
        try:
            data = load_snapshot(snapshot["snapshot_id"])
        except FileNotFoundError:
            continue
        if target in set(data.frame["Benchmark"]) or target in set(data.inclusion["Benchmark"]):
            return target
    lower = target.lower()
    for snapshot in snapshots:
        try:
            data = load_snapshot(snapshot["snapshot_id"])
        except FileNotFoundError:
            continue
        for candidate in data.inclusion["Benchmark"]:
            if str(candidate).lower() == lower:
                return str(candidate)
    for candidate in catalog.COLD_START_BENCHMARKS:
        if candidate.lower() == lower:
            return candidate
    return None


def _percentile_rank(series: pd.Series, value: float) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty or _finite(value) is None:
        return None
    return float((clean < value).mean())


def _matrix_role_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    metadata = [c for c in frame.columns if c in MATRIX_METADATA_COLUMNS]
    model_cols = [c for c in frame.columns if c not in ["Benchmark"] + metadata]
    return model_cols, metadata


def load_matrix_cached() -> tuple[pd.DataFrame, float]:
    stat = MATRIX_PATH.stat() if MATRIX_PATH.exists() else None
    stamp = stat.st_mtime if stat else 0.0
    if _MATRIX_CACHE.get("stamp") == stamp and "frame" in _MATRIX_CACHE:
        return _MATRIX_CACHE["frame"], stamp
    frame = scraper.read_matrix(MATRIX_PATH)
    _MATRIX_CACHE.update({"stamp": stamp, "frame": frame})
    return frame, stamp


@lru_cache(maxsize=3)
def _detail_input_matrix(path, _mtime_ns, _size):
    return scraper.read_matrix(path)


def _benchmark_model_scores(benchmark: str, top_n: int = 40, *, official_fraction=False,
                            matrix_path: Path | None = None) -> dict[str, Any]:
    """Read model scores only from the selected snapshot's own input."""
    if matrix_path is None or not matrix_path.is_file():
        return {"models": [], "scatter": [], "release_dates": {}, "metadata": {}}
    stamp = matrix_path.stat()
    frame = _detail_input_matrix(matrix_path, stamp.st_mtime_ns, stamp.st_size)
    model_cols, metadata = _matrix_role_columns(frame)
    body = frame[~frame["Benchmark"].isin(["Vendor", "Release Date"])]
    row = body[body["Benchmark"] == benchmark]
    if row.empty:
        return {"models": [], "scatter": [], "release_dates": {}}
    vendor_row = frame[frame["Benchmark"] == "Vendor"]
    date_row = frame[frame["Benchmark"] == "Release Date"]
    vendors = vendor_row.iloc[0][model_cols].to_dict() if len(vendor_row) else {}
    dates = date_row.iloc[0][model_cols].to_dict() if len(date_row) else {}
    meta = row.iloc[0]

    records = []
    for model in model_cols:
        raw = str(meta[model]).strip()
        if not raw:
            continue
        value = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue
        records.append({
            "model": model,
            "vendor": str(vendors.get(model) or "Unknown"),
            "release_date": str(dates.get(model) or ""),
            "score": float(value) * 100 if '(no limited)' not in benchmark.casefold() and
                     (official_fraction or scraper.vendor_reports.is_report_row(benchmark)) else float(value),
        })
    records.sort(key=lambda item: item["score"], reverse=True)
    scatter = [{"release_date": r["release_date"], "score": round(r["score"], 2),
                "model": r["model"], "vendor": r["vendor"]} for r in records]
    return {
        "models": [{**r, "score": round(r["score"], 2)} for r in records[:top_n]],
        "scatter": scatter,
        "release_dates": {k: str(v) for k, v in dates.items()},
        "count": len(records),
        "metadata": {
            "github": str(meta.get("GitHub") or ""),
            "huggingface": str(meta.get("HuggingFace") or ""),
            "modelscope": str(meta.get("ModelScope") or ""),
            "benchmark_date": str(meta.get("benchmark_date") or ""),
            "gh_likes": _finite(meta.get("gh_likes")),
            "gh_forks": _finite(meta.get("gh_forks")),
            "hf_likes": _finite(meta.get("hf_likes")),
            "hf_downloads": _finite(meta.get("hf_downloads")),
        },
    }


def _fit_saturation_line(scatter: list[dict[str, Any]]) -> dict[str, Any] | None:
    points = []
    for item in scatter:
        try:
            ts = pd.Timestamp(item["release_date"])
            if pd.isna(ts):
                continue
            points.append((ts.year + (ts.dayofyear - 1) / 365.25, float(item["score"])))
        except (ValueError, TypeError, KeyError):
            continue
    if len(points) < 3:
        return None
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    if np.ptp(xs) == 0:
        return None
    slope, intercept = np.polyfit(xs, ys, 1)
    return {
        "slope_per_year": _round(slope, 3),
        "intercept": _round(intercept, 3),
        "x_mean": _round(float(xs.mean()), 4),
        "y_mean": _round(float(ys.mean()), 3),
        "x_min": _round(float(xs.min()), 4),
        "x_max": _round(float(xs.max()), 4),
        "n_points": int(len(points)),
        "r_value": _round(_pearson(xs, ys), 4),
    }


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return _finite(np.corrcoef(a, b)[0, 1])


def _diagnose(row: pd.Series | None, model_stats: dict[str, Any],
              trend: list[dict[str, Any]], regression: dict[str, Any] | None) -> dict[str, Any]:
    """Generate a bilingual health diagnosis for one benchmark."""
    if row is None:
        return {
            "status": "excluded",
            "severity": "info",
            "zh": "该基准在所选快照中未进入 BHI 排行榜（有效评测模型数不足或当前快照未收录），属于冷启动 / 未达标基准。",
            "en": "This benchmark is not eligible for the selected BHI snapshot (insufficient evaluated models or not covered yet).",
            "signals": [],
            "recommendations": [
                "补充独立评测模型以跨过最少 3 个有效模型的门槛",
                "关注社区新增的第三方复现与榜单收录情况",
            ],
        }

    s_disc = _finite(row.get("S_Disc")) or 0.0
    s_sat = _finite(row.get("S_Sat")) or 0.0
    s_imp = _finite(row.get("S_Imp")) or 0.0
    bhi = _finite(row.get("BHI")) or 0.0
    edr = _finite(row.get("EDR"))
    rcv = _finite(row.get("Robust_CV"))
    coverage = _finite(row.get("Coverage_Rate"))
    n_models = model_stats.get("count", 0)

    signals: list[tuple[str, str, str, str]] = []
    if s_sat < 0.30 and s_disc >= 0.50:
        signals.append((
            "saturation_risk",
            "warning",
            f"天花板接近饱和：S_Sat={s_sat:.3f} 表明最新模型已接近该基准上限，新增分数空间有限。",
            f"Ceiling saturation risk: S_Sat={s_sat:.3f} indicates frontier models are approaching the benchmark ceiling.",
        ))
    if s_sat >= 0.60 and s_disc < 0.50:
        signals.append((
            "differentiation_gap",
            "warning",
            f"天花板充足但区分度不足：S_Sat={s_sat:.3f} 而 S_Disc={s_disc:.3f}，模型得分高度重叠。",
            f"Headroom available but weak discrimination: S_Sat={s_sat:.3f} vs S_Disc={s_disc:.3f}.",
        ))
    if coverage is not None and coverage < 0.10:
        signals.append((
            "adoption_gap",
            "warning",
            f"采用率偏低：当前仅约 {coverage:.1%} 的模型参与评测，S_Imp 受覆盖度制约。",
            f"Low adoption: only about {coverage:.1%} of the tracked model population reported a score.",
        ))
    if edr is not None and edr >= 0.7 and s_sat < 0.4:
        signals.append((
            "high_divergence_saturated",
            "critical",
            f"区分度高（EDR={edr:.2f}）但天花板不足：基准容易区分模型，却已难以提供新增信息量。",
            f"High effective discrimination (EDR={edr:.2f}) paired with limited headroom.",
        ))
    if regression and _finite(regression.get("slope_per_year")) is not None:
        slope = float(regression["slope_per_year"])
        if slope > 1.5:
            signals.append((
                "rising_trend",
                "info",
                f"新模型仍在持续推高得分（约 {slope:+.2f} 分/年），基准尚未饱和。",
                f"Newer models keep raising the score (about {slope:+.2f} points per year).",
            ))
        elif slope < -0.5:
            signals.append((
                "declining_trend",
                "warning",
                f"得分随时间下降（约 {slope:+.2f} 分/年），可能反映难度提升或评测口径变化。",
                f"Scores decline over time (about {slope:+.2f} points per year); difficulty or harness may have changed.",
            ))
    if rcv is not None and rcv < 0.15:
        signals.append((
            "low_robust_cv",
            "warning",
            f"Robust_CV={rcv:.3f} 偏低，前 90% 与后 10% 模型的分数差距很小。",
            f"Robust_CV={rcv:.3f} is low: the P90-P10 spread is narrow.",
        ))

    if not signals:
        signals.append((
            "healthy",
            "ok",
            f"综合健康度良好（BHI={bhi:.3f}），区分度、抗饱和与影响力三项均衡。",
            f"Overall health is good (BHI={bhi:.3f}) with balanced components.",
        ))

    severity = "critical" if any(s[1] == "critical" for s in signals) else (
        "warning" if any(s[1] == "warning" for s in signals) else "ok")

    recommendations: list[str] = []
    if s_sat < 0.30:
        recommendations.append("引入更难的新题型或动态更新的测试集版本以恢复天花板")
    if s_disc < 0.50:
        recommendations.append("补充弱/强模型混合评测，扩大得分分布以提升区分度")
    if coverage is not None and coverage < 0.10:
        recommendations.append("推动更多模型厂商提交官方评测结果，提高覆盖度")
    if edr is not None and edr >= 0.7 and s_sat < 0.4:
        recommendations.append("考虑将基准拆分或升级为新版本（V2/Pro），避免信息量衰减")
    if not recommendations:
        recommendations.append("保持现有评测口径，持续按季度更新榜单以监测趋势漂移")

    trend_change = None
    if len(trend) >= 2 and trend[-2].get("bhi") is not None and row is not None:
        trend_change = _round(bhi - float(trend[-2]["bhi"] or 0.0))

    zh = "；".join(s[2] for s in signals)
    en = " ".join(s[3] for s in signals)
    if trend_change is not None:
        direction = "上升" if trend_change >= 0 else "下降"
        zh += f" 相对上一快照 BHI {direction} {abs(trend_change):.4f}。"
        en += f" BHI changed by {trend_change:+.4f} versus the previous snapshot."
    return {
        "status": "ranked",
        "severity": severity,
        "signals": [{"code": s[0], "level": s[1], "zh": s[2], "en": s[3]} for s in signals],
        "recommendations": recommendations,
        "zh": zh,
        "en": en,
        "trend_change": trend_change,
        "n_models_with_score": n_models,
    }


def get_benchmark_detail(benchmark_name: str, snapshot_id: str = "latest_daily") -> dict[str, Any]:
    data = load_snapshot(snapshot_id)
    if family := benchmark_groups.descriptor(benchmark_name):
        group = benchmark_groups.index(data.inclusion["Benchmark"]).get(family["id"], {})
        if group and (benchmark_name.casefold() == family["label"].casefold()
                      and benchmark_name not in group):
            ranked = set(data.frame["Benchmark"])
            preferred = min(group, key=lambda name: (name not in ranked, *_strategy_order(name, group[name])))
            benchmark_name = preferred
    resolved = _resolve_benchmark_name(benchmark_name)
    if resolved is None:
        raise KeyError(benchmark_name)
    evidence = _benchmark_evidence(data.snapshot_id, directory=data.directory)
    aliases = evidence.get("ranking_aliases", {})
    name = aliases.get(resolved, resolved)
    row_df = data.frame[data.frame["Benchmark"] == name]
    row = row_df.iloc[0] if len(row_df) else None

    # component percentiles within the snapshot
    percentiles: dict[str, float | None] = {}
    for column, key in (("S_Disc", "s_disc"), ("S_Sat", "s_sat"), ("S_Imp", "s_imp"),
                        ("BHI", "bhi"), ("Robust_CV", "robust_cv"), ("EDR", "edr"),
                        ("S_Static", "s_static"), ("S_Dynamic", "s_dynamic")):
        if column in data.frame.columns and row is not None:
            percentiles[key] = _round(_percentile_rank(data.frame[column], row[column]))

    # cross-snapshot history
    history = []
    for snapshot in discover_snapshots(summary_only=True):
        sid = snapshot["snapshot_id"]
        try:
            snap = load_snapshot(sid)
        except FileNotFoundError:
            continue
        match = snap.frame[snap.frame["Benchmark"] == name]
        if len(match):
            item = match.iloc[0]
            history.append({
                "snapshot_id": sid,
                "label": snap.label,
                "snapshot_date": snap.snapshot_date,
                "rank": int(item["Rank"]),
                "bhi": _round(item["BHI"]),
                "s_disc": _round(item["S_Disc"]),
                "s_sat": _round(item["S_Sat"]),
                "s_imp": _round(item["S_Imp"]),
                "n_models": int(_finite(item.get("N_Models_With_Score")) or 0),
                "status": "ranked",
            })
        else:
            inc_row = snap.inclusion[snap.inclusion["Benchmark"] == name]
            history.append({
                "snapshot_id": sid,
                "label": snap.label,
                "snapshot_date": snap.snapshot_date,
                "rank": None,
                "bhi": None,
                "status": "excluded",
                "valid_counts": (
                    {"disc": int(inc_row.iloc[0]["Disc_Valid_Count"]),
                     "sat": int(inc_row.iloc[0]["Sat_Valid_Count"]),
                     "impact": int(inc_row.iloc[0]["Impact_Evaluated_Count"])}
                    if len(inc_row) else None
                ),
            })
    order = {"april_baseline": 0, "june_historical": 1, "latest_daily": 99}
    history.sort(key=lambda item: (order.get(item["snapshot_id"], 2), item["snapshot_date"]))

    official = next((board for board in evidence.get("official_boards", [])
                     if board.get("benchmark") == name and board.get("valid_models")), None)
    is_fraction = bool(official and "(no limited)" not in name)
    matrix_path = snapshot_matrix_path(data.snapshot_id, directory=data.directory)
    model_stats = _benchmark_model_scores(name, official_fraction=is_fraction, matrix_path=matrix_path)
    regression = _fit_saturation_line(model_stats["scatter"])
    diagnosis = _diagnose(row, model_stats, history, regression)

    inclusion_row = data.inclusion[data.inclusion["Benchmark"] == name]
    inclusion_info = None
    if len(inclusion_row):
        ir = inclusion_row.iloc[0]
        inclusion_info = {
            "included": bool(ir.get("Included_In_Final", False)),
            "disc_valid_count": int(ir.get("Disc_Valid_Count") or 0),
            "sat_valid_count": int(ir.get("Sat_Valid_Count") or 0),
            "impact_evaluated_count": int(ir.get("Impact_Evaluated_Count") or 0),
            "exclusion_reason": str(ir.get("Exclusion_Reason") or ""),
        }

    distinct_vendors = sorted({item['vendor'] for item in model_stats['scatter']})
    report_rows = evidence.get("rows", {})
    official_boards = {board.get("benchmark"): board for board in evidence.get("official_boards", [])
                       if board.get("valid_models") and board.get("benchmark")}
    report_evidence = [*report_rows.get(name, [])]
    for alias, winner in aliases.items():
        if winner == name:
            report_evidence.extend(report_rows.get(alias, []))

    family = benchmark_groups.descriptor(name)
    board_cells = [cell for key in ('live_board_cells', 'official_board_cells')
                   for cell in evidence.get(key, []) if cell.get('benchmark') == name]
    observed_only = bool(evidence.get('score_provenance_summary'))
    archived_input = (data.directory / snapshot_publication.INPUT).is_file()
    details = benchmark_audit.describe(name, row, evidence, board_cells, official, inclusion_info,
                                       observed_only=observed_only, archived_input=archived_input)
    details['impact_scope'] = _impact_scope(data.metadata)
    details['family_coverage'] = _published_family_coverage(data, evidence).get(benchmark_groups.family_key(name))
    details['source_coverage'] = _coverage_by_source(data).get(benchmark_groups.family_key(name))
    if details['impact_scope'] == benchmark_family_coverage.REPORT_IMPACT_VERSION:
        details['reported_coverage'] = benchmark_family_coverage.for_generation(data.directory, report_only=True).get(benchmark_groups.archived_scoring_family(name))
    strategies = []
    group_explanation = None
    if family:
        candidates = benchmark_groups.index(data.inclusion["Benchmark"]).get(family["id"], {})
        ranked_rows = data.frame.set_index("Benchmark")
        inclusion_rows = data.inclusion.set_index("Benchmark")
        if len(candidates) > 1:
            eligible = {n: spec for n, spec in candidates.items() if n in ranked_rows.index}
            primary = min(eligible, key=lambda n: _strategy_order(n, eligible[n]), default=None)
            group_explanation = {
                'merge_notes': benchmark_groups.merge_notes(candidates),
                'primary_title': benchmark_groups.strategy_title(primary, eligible[primary]) if primary else None,
                'primary_reason': benchmark_groups.primary_reason(primary, eligible) if primary else '当前快照没有口径满足入榜条件，因此没有主榜口径。',
            }
            live_sources = {}
            for cell in evidence.get('live_board_cells', []):
                live_sources.setdefault(cell.get('benchmark'), (cell.get('publisher', ''), cell.get('source_url', '')))
            for variant, spec in sorted(candidates.items(), key=lambda entry: (entry[0] != primary, *_strategy_order(*entry))):
                if variant not in inclusion_rows.index:
                    continue
                rank = ranked_rows.loc[variant] if variant in ranked_rows.index else None
                inc = inclusion_rows.loc[variant]
                if isinstance(inc, pd.DataFrame):
                    inc = inc.iloc[0]
                if isinstance(rank, pd.DataFrame):
                    rank = rank.iloc[0]
                sources = [*report_rows.get(variant, [])]
                for alias, winner in aliases.items():
                    if winner == variant:
                        sources.extend(report_rows.get(alias, []))
                strategies.append({
                    **spec, "title": benchmark_groups.strategy_title(variant, spec),
                    "benchmark": variant, "selected": variant == name, "primary": variant == primary,
                    "source_kind": benchmark_groups.source_kind(variant, spec),
                    "source_kind_label": benchmark_groups.SOURCE_KIND_LABELS[benchmark_groups.source_kind(variant, spec)],
                    **_benchmark_source_fields(variant, spec, official_boards.get(variant, {}).get("url")),
                    "rank": int(rank["Rank"]) if rank is not None else None,
                    "bhi": _round(rank["BHI"]) if rank is not None else None,
                    "n_models": int(_finite(inc.get("Disc_Valid_Count")) or 0),
                    "exclusion_reason": str(inc.get("Exclusion_Reason", "")) if rank is None else None,
                    "sources": ([{"publisher": official_boards[variant]["name"],
                                  "url": official_boards[variant].get("url"),
                                  "raw_benchmark": official_boards[variant].get("metric")}]
                                if variant in official_boards else
                                [{"publisher": live_sources[variant][0], "url": live_sources[variant][1]}]
                                if variant in live_sources else []) +
                               [{"publisher": publisher, "url": url, "raw_benchmark": raw}
                                for publisher, url, raw in sorted({(r.get("publisher") or r.get("source_id") or "",
                                    r.get("source_url") or "", r.get("raw_benchmark") or "") for r in sources})],
                })

    facts = _facts_with_board(name, family.get('label') if family else None,
                              (official or {}).get('benchmark_metadata'),
                              sources={r.get('source_id') for r in board_cells})
    return {
        "benchmark": name,
        "snapshot_id": data.snapshot_id,
        "snapshot_label": data.label,
        "snapshot_date": data.snapshot_date,
        "category": infer_category(name),
        "category_description": catalog.CATEGORY_DESCRIPTIONS.get(infer_category(name), ""),
        "scores": None if row is None else {
            "rank": int(row["Rank"]),
            "bhi": _round(row["BHI"]),
            "s_disc": _round(row["S_Disc"]),
            "s_sat": _round(row["S_Sat"]),
            "s_imp": _round(row["S_Imp"]),
            "robust_cv": _round(row.get("Robust_CV")),
            "edr": _round(row.get("EDR")),
            "s_static": _round(row.get("S_Static")),
            "s_dynamic": _round(row.get("S_Dynamic")),
            "n_models": int(_finite(row.get("N_Models_With_Score")) or 0),
            "total_models": int(row.get("Total_Models") or data.total_models),
            "coverage_rate": _round(row.get("Coverage_Rate")),
            "tier": str(row["Tier"]),
        },
        "tier": str(row["Tier"]) if row is not None else "Excluded",
        "percentiles": percentiles,
        "critic_weights": {
            "s_disc": _round(data.critic_weights.get("s_disc")),
            "s_sat": _round(data.critic_weights.get("s_sat")),
            "s_imp": _round(data.critic_weights.get("s_imp")),
        },
        "history": history,
        "model_scores": model_stats["models"],
        "vendor_report_evidence": report_evidence,
        "score_evidence": board_cells,
        "data_audit": details,
        "benchmark_facts": facts,
        "generation": data.directory.name,
        "benchmark_group": family if strategies else None,
        "scoring_strategies": strategies,
        "scoring_group_explanation": group_explanation,
        "official_board": official,
        **_benchmark_source_fields(name, family, official.get("url") if official else None),
        "scatter": model_stats["scatter"],
        "model_stats": {
            "evaluated_models": model_stats.get("count", 0),
            "vendors": distinct_vendors,
            "vendor_count": len(distinct_vendors),
            "score_min": _round(min([m["score"] for m in model_stats["scatter"]], default=None)),
            "score_max": _round(max([m["score"] for m in model_stats["scatter"]], default=None)),
            "score_mean": _round(np.mean([m["score"] for m in model_stats["scatter"]])
                                 if model_stats["scatter"] else None),
            "snapshot_input_available": matrix_path is not None,
        },
        "regression": regression,
        "metadata": model_stats["metadata"],
        "inclusion": inclusion_info,
        "diagnosis": diagnosis,
    }


# --------------------------------------------------------------------------- #
# Pipeline execution
# --------------------------------------------------------------------------- #
_PIPELINE_LOCK = threading.RLock()


def _import_pipeline() -> Any:
    import main as pipeline_main  # noqa: PLC0415 – research entry point, imported lazily
    return pipeline_main


def _snapshot_output_dir(snapshot_id: str, snapshot_date: str | None) -> Path:
    snapshot_id = normalize_snapshot_id(snapshot_id)
    if snapshot_id == "latest_daily":
        return SNAPSHOT_ROOT / "latest_daily"
    if snapshot_id.startswith("manual"):
        return SNAPSHOT_ROOT / snapshot_id
    if re.match(r"\d{4}-\d{2}-\d{2}", snapshot_id):
        return SNAPSHOT_ROOT / snapshot_id
    return SNAPSHOT_ROOT / (snapshot_date or date.today().isoformat())


def run_pipeline_for_snapshot(input_csv: str | Path = MATRIX_PATH,
                              snapshot_id: str = "latest_daily",
                              snapshot_date: str | None = None,
                              update_latest: bool = True,
                              job_id: str | None = None,
                              logger: JobLogger | None = None,
                              save_metadata: bool = True,
                              output_override: Path | None = None,
                              family_impact: bool | str = False,
                              report_only_cells=None, negative_slope_static=False) -> dict[str, Any]:
    """Run ``main.run_standard_pipeline`` into a snapshot directory."""
    pipeline = _import_pipeline()
    started = time.time()
    input_path = Path(input_csv)
    if not input_path.is_absolute():
        input_path = (PROJECT_ROOT / input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input matrix not found: {input_path}")

    output_dir = output_override if output_override is not None else _snapshot_output_dir(snapshot_id, snapshot_date)
    SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
    if output_override is None:
        if snapshot_id == 'latest_daily':
            raise ValueError('Daily releases require staging and evidence validation')
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(output_dir)
    elif output_dir.parent.resolve() != SNAPSHOT_ROOT.resolve() or not output_dir.name.startswith('.staging-'):
        raise ValueError('Invalid snapshot staging path')
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Snapshot staging directory is not empty')
    output_dir.mkdir(parents=True, exist_ok=True)

    buffer = io.StringIO()
    with _PIPELINE_LOCK:
        with contextlib.redirect_stdout(buffer):
            summary = pipeline.run_standard_pipeline(
                input_path=input_path,
                output_dir=output_dir,
                snapshot_date=snapshot_date,
                save_metadata=save_metadata,
                command=f"web_app.run_pipeline_for_snapshot snapshot={snapshot_id}",
                config={**pipeline.CONFIG, 'impact_scope': _normalize_impact(family_impact),
                         'negative_slope_static': negative_slope_static},
                report_only_cells=report_only_cells,
            )
    for line in buffer.getvalue().splitlines():
        if line.strip():
            (logger.info if logger else print)("pipeline_stdout", line.strip()) if logger else None

    rankings = pd.read_csv(output_dir / "final_bhi_rankings.csv")
    top = rankings.iloc[0].to_dict() if len(rankings) else None
    if output_override is None and snapshot_id.startswith("manual-"):
        shutil.copyfile(input_path, output_dir / snapshot_publication.INPUT)

    duration = round(time.time() - started, 3)
    if output_override is not None:
        # The caller will publish after source evidence and input are staged.
        return {"snapshot_id": snapshot_id, "output_dir": str(output_dir), "duration_seconds": duration,
                "summary": _json_safe(summary), "top_benchmark": _json_safe(top),
                "stdout": buffer.getvalue().splitlines()[-40:]}
    try:
        scraper.save_snapshot_record(
            snapshot_id=str(Path(output_dir).name),
            snapshot_date=snapshot_date or output_dir.name,
            job_id=job_id,
            summary=summary,
            output_dir=str(output_dir.relative_to(PROJECT_ROOT)),
            input_sha256=_sha256(input_path),
        )
    except Exception:  # noqa: BLE001 – persistence must never break the pipeline
        pass
    invalidate_snapshot_cache("latest_daily")
    if str(Path(output_dir).name) != snapshot_id:
        invalidate_snapshot_cache(str(Path(output_dir).name))
    invalidate_snapshot_cache(snapshot_id)

    return {
        "snapshot_id": snapshot_id,
        "output_dir": str(output_dir),
        "duration_seconds": duration,
        "summary": _json_safe(summary),
        "top_benchmark": None if top is None else {
            "Benchmark": str(top["Benchmark"]),
            "BHI": float(top["BHI"]),
            "S_Disc": float(top["S_Disc"]),
            "S_Sat": float(top["S_Sat"]),
            "S_Imp": float(top["S_Imp"]),
        },
        "stdout": buffer.getvalue().splitlines()[-40:],
    }


def _sha256(path: Path) -> str:
    import hashlib  # noqa: PLC0415 – only needed for provenance

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def instantiate_core(config: dict[str, Any], input_csv: str | Path) -> dict[str, Any]:
    """Load the research matrices with a custom ``CONFIG``."""
    from src.preprocessor import MasterDataPreprocessor  # noqa: PLC0415

    pre = MasterDataPreprocessor(config)
    master = pre.load_and_process_master(str(input_csv))
    return {"master": master}


# --------------------------------------------------------------------------- #
# Snapshot comparison
# --------------------------------------------------------------------------- #
def compare_snapshots(base: str = "april_baseline", target: str = "latest_daily") -> dict[str, Any]:
    base_data = load_snapshot(base)
    target_data = load_snapshot(target)
    left_view = _group_rankings(base_data.frame, base_data.inclusion["Benchmark"], positive_impact=_positive_impact(base_data))[0]
    right_view = _group_rankings(target_data.frame, target_data.inclusion["Benchmark"], positive_impact=_positive_impact(target_data))[0]
    left = left_view.set_index(left_view["Benchmark"].map(benchmark_groups.family_key))
    right = right_view.set_index(right_view["Benchmark"].map(benchmark_groups.family_key))
    common = left.index.intersection(right.index)
    same_scope = ((base_data.directory / 'score_provenance.json').is_file() ==
                  (target_data.directory / 'score_provenance.json').is_file())
    same_impact = _impact_scope(base_data.metadata) == _impact_scope(target_data.metadata)
    imported = base_data.snapshot_id.startswith('manual-') or target_data.snapshot_id.startswith('manual-')
    base_evidence = _benchmark_evidence(base_data.snapshot_id, directory=base_data.directory)
    target_evidence = _benchmark_evidence(target_data.snapshot_id, directory=target_data.directory)

    def protocols(evidence):
        result = {}
        for key in ('live_board_cells', 'official_board_cells'):
            for cell in evidence.get(key, []):
                result.setdefault(cell['benchmark'], set()).add((cell.get('source_id'), cell.get('protocol')))
        for name, cells in evidence.get('rows', {}).items():
            for cell in cells:
                if cell.get('status') == 'accepted':
                    if cell.get('verified_protocol_id'):
                        result.setdefault(name, set()).add(('verified', cell['verified_protocol_id'], cell.get('protocol'), cell.get('score_unit')))
                    else:
                        result.setdefault(name, set()).add((cell.get('source_id'), cell.get('protocol'), cell.get('condition'), cell.get('score_unit')))
        return result

    old_protocols, new_protocols = protocols(base_evidence), protocols(target_evidence)
    same_saturation = _saturation_rule(base_data.metadata) == _saturation_rule(target_data.metadata)
    same_strategy = {key for key in common if same_scope and same_impact and same_saturation and not imported and
                     left.at[key, "Benchmark"] == right.at[key, "Benchmark"] and
                     old_protocols.get(left.at[key, "Benchmark"]) == new_protocols.get(right.at[key, "Benchmark"])}
    added = [benchmark_groups.family_label(name) for name in right.loc[~right.index.isin(left.index), "Benchmark"]]
    removed = [benchmark_groups.family_label(name) for name in left.loc[~left.index.isin(right.index), "Benchmark"]]

    spearman = _spearman(left.loc[common, "Rank"], right.loc[common, "Rank"])
    kendall = _kendall(left.loc[common, "Rank"], right.loc[common, "Rank"])

    target_boards = {row.get("benchmark"): row.get("url") for row in target_evidence.get("official_boards", [])
                     if row.get("valid_models")}
    movers = []
    for name in common:
        lrow = left.loc[name]
        rrow = right.loc[name]
        target_name = str(rrow["Benchmark"])
        changed = name not in same_strategy
        movers.append({
            "benchmark": target_name,
            "display_benchmark": benchmark_groups.family_label(target_name),
            **_benchmark_source_fields(target_name, board_url=target_boards.get(target_name)),
            "strategy_changed": bool(changed),
            "comparison_reason": ('数据来源范围不同' if not same_scope else '生态影响力计算口径不同' if not same_impact
                                  else '抗饱和度计算口径不同' if not same_saturation else '自定义数据不可直接对比' if imported
                                  else '主口径或来源协议已切换') if changed else None,
            "category": infer_category(target_name),
            "base_rank": int(lrow["Rank"]),
            "target_rank": int(rrow["Rank"]),
            "rank_change": int(lrow["Rank"] - rrow["Rank"]),
            "base_bhi": _round(lrow["BHI"]) if not changed else None,
            "target_bhi": _round(rrow["BHI"]),
            "bhi_change": _round(rrow["BHI"] - lrow["BHI"]) if not changed else None,
            "s_disc_change": _round(rrow["S_Disc"] - lrow["S_Disc"]) if not changed else None,
            "s_sat_change": _round(rrow["S_Sat"] - lrow["S_Sat"]) if not changed else None,
            "s_imp_change": _round(rrow["S_Imp"] - lrow["S_Imp"]) if not changed else None,
        })
    gainers = sorted(movers, key=lambda item: item["rank_change"], reverse=True)[:15]
    losers = sorted(movers, key=lambda item: item["rank_change"])[:15]
    saturations = sorted([m for m in movers if m["s_sat_change"] is not None],
                         key=lambda item: item["s_sat_change"])[:10]

    base_w = base_data.critic_weights
    target_w = target_data.critic_weights
    weight_drift = {
        key: {
            "base": _round(base_w.get(key)),
            "target": _round(target_w.get(key)),
            "change": _round((target_w.get(key) or 0) - (base_w.get(key) or 0)),
            "change_pp": _round(((target_w.get(key) or 0) - (base_w.get(key) or 0)) * 100, 3),
        }
        for key in ("s_disc", "s_sat", "s_imp")
    }
    total_variation = 0.5 * sum(abs((target_w.get(k) or 0) - (base_w.get(k) or 0))
                                for k in ("s_disc", "s_sat", "s_imp"))
    base_internal = base_data.internal_weights
    target_internal = target_data.internal_weights
    internal_drift = {
        key: {
            "base": _round(base_internal.get(key)),
            "target": _round(target_internal.get(key)),
            "change": _round((target_internal.get(key) or 0) - (base_internal.get(key) or 0)),
        }
        for key in ("robust_cv", "edr")
    }

    top10_base = set(left.sort_values("BHI", ascending=False).head(10).index)
    top10_target = set(right.sort_values("BHI", ascending=False).head(10).index)
    comparable = common[common.isin(same_strategy)]
    bhi_join = pd.concat([left.loc[comparable, "BHI"], right.loc[comparable, "BHI"]], axis=1).dropna()

    return {
        "base": {"snapshot_id": base_data.snapshot_id, "label": base_data.label,
                 "snapshot_date": base_data.snapshot_date, "ranked": int(len(left)),
                 "models": base_data.total_models},
        "target": {"snapshot_id": target_data.snapshot_id, "label": target_data.label,
                   "snapshot_date": target_data.snapshot_date, "ranked": int(len(right)),
                   "models": target_data.total_models},
        "common_benchmarks": int(len(common)),
        "added_benchmarks": added,
        "removed_benchmarks": removed,
        "spearman": _round(spearman),
        "kendall": _round(kendall),
        "bhi_mean_change": _round(bhi_join.iloc[:, 1].mean() - bhi_join.iloc[:, 0].mean())
        if len(bhi_join) else None,
        "bhi_mean_abs_change": _round((bhi_join.iloc[:, 1] - bhi_join.iloc[:, 0]).abs().mean())
        if len(bhi_join) else None,
        "critic_weight_drift": weight_drift,
        "internal_weight_drift": internal_drift,
        "critic_total_variation_distance": _round(total_variation),
        "top10_overlap": int(len(top10_base & top10_target)),
        "top_movers_up": gainers,
        "top_movers_down": losers,
        "benchmark_diffs": movers,
        "saturation_worsened": saturations,
    }


# --------------------------------------------------------------------------- #
# Parameter sandbox
# --------------------------------------------------------------------------- #
# The sandbox must answer one question: "what happens to the published ranking
# if I change parameter X?"  It therefore runs the *published* algorithm
# (``main.run_standard_pipeline`` -> ``src.bhi_indicators``) on the *published*
# input matrix.  No reduced, approximated or re-derived formula is used here:
#
# * the default parameters reproduce the published scores, ranks, weights and
#   eligibility decisions exactly (see ``web_app/test_scoring_parity.py``);
# * a custom parameter run writes its artefacts into a private temporary
#   directory (``tempfile.TemporaryDirectory``) and removes it afterwards, so a
#   sandbox request can never touch a published snapshot, the daily input or any
#   other repository path.
SANDBOX_DEFAULTS = {
    "edr_threshold": 2.0,
    "safety_factor": 1.25,
    "weight_static": 0.8,
    "weight_dynamic": 0.2,
    "min_model_count": 3,
    "weighting_mode": "critic",
}

SANDBOX_BOUNDS = {
    "edr_threshold": (0.5, 5.0),
    "safety_factor": (1.05, 2.0),
    "weight_static": (0.0, 1.0),
    "weight_dynamic": (0.0, 1.0),
    "min_model_count": (2, 20),
}

#: Parameter keys accepted from an HTTP client besides the snapshot selector.
#: A matrix path is deliberately *not* accepted here: scoring files are only
#: reachable through the trusted ``matrix_path`` keyword argument (uploads).
SANDBOX_PARAM_KEYS = tuple(SANDBOX_DEFAULTS) + ("snapshot", "snapshot_id")

_RESULT_READ_COLUMNS = {
    "final_bhi_rankings.csv": None,
    "capability_discrimination_final.csv": None,
    "anti_saturation_results.csv": None,
    "impact_results.csv": None,
    "benchmark_inclusion_report.csv": None,
}

_SANDBOX_CACHE: dict[str, Any] = {}
_SANDBOX_LOCK = threading.RLock()


class SandboxInputError(ValueError):
    """Raised when the requested snapshot has no scorable input matrix."""


def _standard_pipeline() -> Any:
    """The research entry point, shared with the published daily snapshot run."""
    return _import_pipeline()


def _sandbox_config(params: dict[str, Any]) -> dict[str, Any]:
    """``config.settings.CONFIG`` with the sandbox overrides applied.

    ``safety_factor`` only affects the score normalisation done while parsing the
    matrix, so a custom safety factor re-parses the raw matrix around the same
    algorithm instead of post-processing normalised values.
    """
    from config.settings import CONFIG  # noqa: PLC0415 – research configuration

    config = dict(CONFIG)
    config["edr_threshold"] = float(params["edr_threshold"])
    config["safety_factor"] = float(params["safety_factor"])
    config["min_model_count"] = int(params["min_model_count"])
    return config


def _sandbox_master(params: dict[str, Any], matrix_path: Path):
    """Parse the matrix with the sandbox ``safety_factor`` (cached per file+sf)."""
    from src.preprocessor import MasterDataPreprocessor  # noqa: PLC0415 – research modules

    stat = matrix_path.stat()
    key = ("master", str(matrix_path.resolve()), stat.st_mtime_ns, stat.st_size,
           float(params["safety_factor"]))
    with _SANDBOX_LOCK:
        cached = _SANDBOX_CACHE.get(key)
        if cached is not None:
            return cached
    master = MasterDataPreprocessor(_sandbox_config(params)).load_and_process_master(matrix_path)
    with _SANDBOX_LOCK:
        if len(_SANDBOX_CACHE) >= 24:
            _SANDBOX_CACHE.clear()
        _SANDBOX_CACHE[key] = master
    return master


def _pipeline_signature(params: dict[str, Any], matrix_path: Path) -> tuple:
    stat = matrix_path.stat()
    return (
        str(matrix_path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
        float(params["edr_threshold"]),
        float(params["safety_factor"]),
        float(params["weight_static"]),
        float(params["weight_dynamic"]),
        int(params["min_model_count"]),
        str(params["weighting_mode"]),
    )


def _run_pipeline(params: dict[str, Any], matrix_path: Path, *, family_impact: bool | str | None = None, report_only_cells=None, negative_slope_static=None) -> dict[str, Any]:
    """Score ``matrix_path`` with the published algorithm for ``params``.

    Two equivalent routes of the *same* shared kernels are used:

    * the research pipeline (``main.run_standard_pipeline``) when its default
      configuration already matches ``params`` -- this is literally the code that
      produced the published snapshot;
    * ``src.bhi_indicators.compute_indicators`` (the pipeline's own kernels) for
      custom parameters, which skips the CSV round trips and the per-benchmark
      capability artefact writes while producing identical numbers.

    ``web_app/test_scoring_parity.py`` asserts both routes agree with the
    published artefacts and with each other for arbitrary parameter sets.
    """
    if family_impact is None:
        family_impact = matrix_path.name == snapshot_publication.INPUT and _archived_family_impact(matrix_path.parent)
    family_impact = _normalize_impact(family_impact)
    if family_impact == benchmark_family_coverage.REPORT_IMPACT_VERSION and report_only_cells is None:
        report_only_cells = benchmark_family_coverage.load_report_cells(matrix_path.parent)
    if negative_slope_static is None:
        negative_slope_static = _archived_saturation_rule(matrix_path)
    signature = (*_pipeline_signature(params, matrix_path), family_impact, report_only_cells, negative_slope_static)
    config = _sandbox_config(params)
    config['negative_slope_static'] = negative_slope_static
    if family_impact:
        config['impact_scope'] = family_impact
    with _SANDBOX_LOCK:
        cached = _SANDBOX_CACHE.get(signature)
        if cached is not None:
            return cached

    from config.settings import CONFIG, WEIGHT_DYNAMIC, WEIGHT_STATIC  # noqa: PLC0415
    from src import bhi_indicators  # noqa: PLC0415 – shared indicator kernels

    started = time.time()
    buffer = io.StringIO()
    default_parameters = (
        float(params["edr_threshold"]) == float(CONFIG["edr_threshold"])
        and int(params["min_model_count"]) == int(CONFIG["min_model_count"])
        and float(params["safety_factor"]) == float(CONFIG["safety_factor"])
        and float(params["weight_static"]) == float(WEIGHT_STATIC)
        and float(params["weight_dynamic"]) == float(WEIGHT_DYNAMIC)
        and str(params["weighting_mode"]) == "critic"
    )
    if default_parameters:
        master = _sandbox_master(params, matrix_path)
        with _PIPELINE_LOCK:
            with contextlib.redirect_stdout(buffer):
                summary = _standard_pipeline().run_standard_pipeline(
                    input_path=matrix_path,
                    output_dir=None,
                    config=config,
                    report_only_cells=report_only_cells,
                    edr_threshold=float(params["edr_threshold"]),
                    weight_static=float(params["weight_static"]),
                    weight_dynamic=float(params["weight_dynamic"]),
                    min_model_count=int(params["min_model_count"]),
                    weighting_mode=str(params["weighting_mode"]),
                    write_outputs=False,
                )
        indicators = _ensure_rank(summary.get("indicators"))
        inclusion = summary.get("inclusion")
        critic = {key.lower(): float(value) for key, value in summary["critic_weights"].items()}
        internal = {key: float(value) for key, value in summary["s_disc_internal_weights"].items()}
        detail = indicators.set_index("Benchmark", drop=False)
        total_models = int(summary["total_model_count"])
        raw_benchmarks = int(summary["raw_benchmark_count"])
        route = "pipeline"
    else:
        master = _sandbox_master(params, matrix_path)
        result = bhi_indicators.compute_indicators(
            master,
            edr_threshold=float(params["edr_threshold"]),
            weight_static=float(params["weight_static"]),
            weight_dynamic=float(params["weight_dynamic"]),
            min_count=int(params["min_model_count"]),
            weighting_mode=str(params["weighting_mode"]),
            negative_slope_static=negative_slope_static,
            impact_transform=(lambda *args: benchmark_family_coverage.apply_impact(*args, report_only_cells=report_only_cells)) if family_impact else None,
        )
        indicators = _ensure_rank(result["indicators"])
        inclusion = result["inclusion"]
        critic = {str(key).lower(): float(value) for key, value in result["weights"].items()}
        internal = {str(key): float(value) for key, value in result["internal_weights"].items()}
        detail = result["disc"][["N_Models", "Robust_CV", "EDR"]].join(
            result["sat"][["S_Static", "S_Dynamic"]], how="outer").join(
            result["imp"][["N_Models_With_Score", "Total_Models", "Numerator_Cap",
                           "Denominator_Cap", "S_Imp_Raw"]], how="outer").join(
            result["indicators"].set_index("Benchmark")[["S_Disc", "S_Sat", "S_Imp", "BHI"]],
            how="outer")
        total_models = int(result["n_total"])
        raw_benchmarks = int(len(master.benchmark_names))
        route = "indicators"

    merged = indicators.set_index("Benchmark", drop=False)
    for column in detail.columns:
        if column in merged.columns or column == "Benchmark":
            continue
        merged[column] = detail[column].reindex(merged.index)
    merged = merged.reset_index(drop=True)
    merged = _ensure_rank(merged)

    result = {
        "signature": signature,
        "matrix_path": matrix_path,
        "route": route,
        "indicators": merged,
        "inclusion": inclusion,
        "weights": critic,
        "internal_weights": internal,
        "total_models": total_models,
        "raw_benchmarks": raw_benchmarks,
        "elapsed_seconds": round(time.time() - started, 3),
        "stdout": buffer.getvalue().splitlines()[-20:],
    }
    with _SANDBOX_LOCK:
        if len(_SANDBOX_CACHE) >= 32:  # bound memory for a shared service process
            _SANDBOX_CACHE.clear()
        _SANDBOX_CACHE[signature] = result
    return result


def _run_pipeline_artifacts(params: dict[str, Any], matrix_path: Path) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Execute the published pipeline into a private temp directory.

    Returns ``(summary, {filename: frame})``.  The temporary directory is removed
    before returning; nothing is written below ``data/``.  This is the path used
    when the sandbox really needs the CSVs (baseline diffing, exports); plain
    recomputations use the in-memory mode.
    """
    pipeline = _standard_pipeline()
    with tempfile.TemporaryDirectory(prefix="bhi-sandbox-") as scratch:
        output_dir = Path(scratch) / "run"
        output_dir.mkdir()
        buffer = io.StringIO()
        with _PIPELINE_LOCK:
            with contextlib.redirect_stdout(buffer):
                summary = pipeline.run_standard_pipeline(
                    input_path=matrix_path,
                    output_dir=output_dir,
                    snapshot_date=None,
                    save_metadata=False,
                    command="web_app.run_custom_sandbox (temporary artifacts)",
                    config=_sandbox_config(params),
                    edr_threshold=float(params["edr_threshold"]),
                    weight_static=float(params["weight_static"]),
                    weight_dynamic=float(params["weight_dynamic"]),
                    min_model_count=int(params["min_model_count"]),
                    weighting_mode=str(params["weighting_mode"]),
                    write_outputs=True,
                )
        frames = {
            name: pd.read_csv(output_dir / name)
            for name in _RESULT_READ_COLUMNS if (output_dir / name).is_file()
        }
    return summary, frames


def validate_sandbox_params(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Clamp/validate user supplied sandbox parameters (pure, no I/O)."""
    raw = {key: value for key, value in (SANDBOX_DEFAULTS | dict(params or {})).items()
           if key in SANDBOX_DEFAULTS and value is not None}
    validated: dict[str, Any] = {}
    for key, (low, high) in SANDBOX_BOUNDS.items():
        value = raw.get(key, SANDBOX_DEFAULTS[key])
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = float(SANDBOX_DEFAULTS[key])
        validated[key] = float(min(max(value, low), high))
    validated["min_model_count"] = int(round(validated["min_model_count"]))
    validated["weighting_mode"] = (
        "equal" if str(raw.get("weighting_mode", "critic")).lower() == "equal" else "critic"
    )
    weight_static, weight_dynamic = validated["weight_static"], validated["weight_dynamic"]
    total_weight = weight_static + weight_dynamic
    if total_weight <= 0:
        weight_static, weight_dynamic = (SANDBOX_DEFAULTS["weight_static"],
                                         SANDBOX_DEFAULTS["weight_dynamic"])
        total_weight = weight_static + weight_dynamic
    validated["weight_static"] = weight_static / total_weight
    validated["weight_dynamic"] = weight_dynamic / total_weight
    return validated


@dataclass(frozen=True)
class SandboxSource:
    """Immutable input resolution for one sandbox request.

    ``snapshot_id`` and ``directory`` are resolved exactly once (publication
    pointer read once) so the published baseline, the evidence lookup and the
    custom scoring run inside a single request all refer to the same generation
    even if a daily publication swaps the pointer concurrently.
    """

    snapshot_id: str
    directory: Path | None
    matrix_path: Path
    source: str  # "upload" | "snapshot"


def resolve_sandbox_source(matrix_path: str | Path | None = None,
                           snapshot_id: str | None = None) -> SandboxSource:
    """Resolve the input matrix for one sandbox request.

    * ``matrix_path`` (trusted caller only: upload / explicit file) wins;
    * otherwise the published ranking input of ``snapshot_id`` is used
      (archived generation via the publication pointer, falling back to the
      current daily ranking input for ``latest_daily``);
    * historical paper snapshots (``june_historical`` / ``april_baseline``) have
      no ranking input on disk, so asking for them raises
      :class:`SandboxInputError` instead of silently scoring a different matrix.
    """
    if matrix_path is not None:
        path = Path(matrix_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve()
        if not path.is_file():
            raise SandboxInputError(f"Sandbox matrix not found: {path}")
        return SandboxSource(snapshot_id=normalize_snapshot_id(snapshot_id or "latest_daily"),
                             directory=None, matrix_path=path, source="upload")

    key = normalize_snapshot_id(snapshot_id or "latest_daily")
    directory = _snapshot_dir(key)
    archived = snapshot_matrix_path(key, directory=directory)
    if archived is None:
        raise SandboxInputError(
            f"Snapshot '{key}' has no reproducible scoring input; "
            "choose a published snapshot or upload a matrix."
        )
    return SandboxSource(snapshot_id=key, directory=directory,
                         matrix_path=Path(archived).resolve(), source="snapshot")


def resolve_sandbox_matrix(matrix_path: str | Path | None = None,
                           snapshot_id: str | None = None) -> Path:
    """Input matrix for ``matrix_path`` / ``snapshot_id`` (see :func:`resolve_sandbox_source`)."""
    return resolve_sandbox_source(matrix_path, snapshot_id).matrix_path


_INDICATOR_COLUMNS = ["Benchmark", "S_Disc", "S_Sat", "S_Imp", "BHI"]


def _ensure_rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` sorted like the pipeline with a 1-based ``Rank`` column.

    The published ``final_bhi_rankings.csv`` is already stored in pipeline order
    (``BHI`` desc, then ``S_Imp`` desc) but has no rank column; recomputing the
    same stable sort keeps the sandbox diff aligned with the pipeline.
    """
    if frame is None or len(frame) == 0:
        return pd.DataFrame(columns=_INDICATOR_COLUMNS + ["Rank"])
    table = frame.copy()
    order = ["BHI"] + (["S_Imp"] if "S_Imp" in table.columns else [])
    if all(column in table.columns for column in order):
        table = table.sort_values(by=order, ascending=False, kind="mergesort")
    table = table.reset_index(drop=True)
    table["Rank"] = np.arange(1, len(table) + 1)
    return table


_DETAIL_COLUMNS = ["Robust_CV", "EDR", "N_Models", "S_Static", "S_Dynamic",
                   "N_Models_With_Score", "Total_Models", "Numerator_Cap",
                   "Denominator_Cap", "S_Imp_Raw"]


def _published_detail_frame(directory: Path) -> pd.DataFrame:
    """Join the published per-indicator CSVs for the baseline display columns.

    ``final_bhi_rankings.csv`` only carries the five published columns; the
    diagnostic columns come from the sibling artefacts written by the very same
    pipeline run, so the sandbox baseline shows the published numbers verbatim.
    """
    frames = []
    for name in ("capability_discrimination_final.csv", "anti_saturation_results.csv",
                 "impact_results.csv"):
        path = directory / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path).set_index("Benchmark")
        frames.append(frame[[column for column in frame.columns if column in _DETAIL_COLUMNS]])
    if not frames:
        return pd.DataFrame(columns=_DETAIL_COLUMNS)
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.join(frame, how="outer")
    return merged


def _published_ranking_reference(snapshot_id: str = "latest_daily",
                                 *, directory: Path | None = None) -> dict[str, Any] | None:
    """Published artefacts used as the sandbox baseline.

    ``directory`` pins the generation resolved at the start of the request; when
    it is omitted the current publication is resolved here.
    """
    key = normalize_snapshot_id(snapshot_id)
    directory = directory if directory is not None else _snapshot_dir(key)
    if directory is None:
        return None
    try:
        data = load_snapshot(key)
    except (FileNotFoundError, OSError, ValueError):
        return None
    indicators = data.rankings.copy().set_index("Benchmark", drop=False)
    details = _published_detail_frame(directory)
    if len(details):
        # The detail columns never overlap the five published ranking columns;
        # drop any accidental overlap explicitly instead of relying on suffixes.
        overlap = [column for column in details.columns if column in indicators.columns]
        indicators = indicators.join(details.drop(columns=overlap), how="left")
    indicators = indicators.reset_index(drop=True)
    return {
        "snapshot_id": data.snapshot_id,
        "directory": directory,
        "indicators": _ensure_rank(indicators),
        "disc": data.disc.copy(),
        "sat": data.sat.copy(),
        "impact": data.impact.copy(),
        "critic_weights": dict(data.critic_weights),
        "internal_weights": dict(data.internal_weights),
        "total_models": int(data.total_models),
        "inclusion": data.inclusion.copy(),
    }


def sandbox_baseline(params: dict[str, Any] | None = None,
                     snapshot_id: str | None = None,
                     matrix_path: str | Path | None = None,
                     *, source: SandboxSource | None = None) -> dict[str, Any]:
    """Baseline the sandbox diffs against.

    Without an explicit upload the baseline is the *published* snapshot output,
    which is the reference a user expects to compare with.  The published
    baseline is only accepted when the pipeline run on the archived ranking
    input reproduces the published scores exactly; otherwise the mismatch is
    surfaced and the published artefacts are still used for display.

    For an uploaded matrix the baseline is the published algorithm on that
    matrix with the default parameters.

    Pass ``source`` to pin the resolution (same generation for baseline and
    scoring); otherwise it is resolved here.
    """
    resolved = source or resolve_sandbox_source(matrix_path, snapshot_id)
    if resolved.source == "snapshot":
        published = _published_ranking_reference(resolved.snapshot_id,
                                                 directory=resolved.directory)
        if published is not None:
            status = _published_parity(resolved.matrix_path, published['indicators'],
                                       family_impact=_archived_family_impact(resolved.directory))
            outcome = "published" if status["matched"] else "published-mismatch"
            return {"source": outcome, "parity": status, **published,
                    "run": {"route": "published", "elapsed_seconds": 0.0}}

    reference = _run_pipeline(validate_sandbox_params(params), resolved.matrix_path)
    return {
        "source": "recomputed",
        "parity": None,
        "snapshot_id": resolved.snapshot_id,
        "directory": None,
        "indicators": reference["indicators"],
        "critic_weights": dict(reference["weights"]),
        "internal_weights": dict(reference["internal_weights"]),
        "total_models": int(reference["total_models"]),
        "run": reference,
    }


def _published_parity(pipeline_input: Path, published: pd.DataFrame, *, family_impact: bool | str | None = None, report_only_cells=None, negative_slope_static=None) -> dict[str, Any]:
    """Verify (once per input) that the pipeline reproduces the published scores.

    Running the default parameters through the sandbox route is the parity check
    a user implicitly expects from "default parameters == official ranking"; it is
    cached with the input matrix so a request does not pay for it repeatedly
    (``_run_pipeline`` caches the default-parameter run itself).
    """
    stat = pipeline_input.stat()
    key = ('parity', str(pipeline_input.resolve()), stat.st_mtime_ns, stat.st_size, family_impact, report_only_cells, negative_slope_static)
    with _SANDBOX_LOCK:
        cached = _SANDBOX_CACHE.get(key)
        if cached is not None:
            return cached
    reference = _run_pipeline(validate_sandbox_params(), pipeline_input, family_impact=family_impact, report_only_cells=report_only_cells,
                              negative_slope_static=negative_slope_static)
    result = {
        "matched": _scores_match(reference["indicators"], published),
        "route": reference["route"],
        "benchmarks": int(len(reference["indicators"])),
        "weights": _weights_payload(reference["weights"]),
    }
    with _SANDBOX_LOCK:
        _SANDBOX_CACHE[key] = result
    return result


def _scores_match(left: pd.DataFrame, right: pd.DataFrame, tolerance: float = 1e-9) -> bool:
    """True when two indicator frames agree on benchmarks, scores and ranks."""
    if left is None or right is None or len(left) != len(right):
        return False
    columns = ["Benchmark", "S_Disc", "S_Sat", "S_Imp", "BHI"]
    if not all(column in left.columns for column in columns):
        return False
    if not all(column in right.columns for column in columns):
        return False
    left_view = left[columns].reset_index(drop=True)
    right_view = right[columns].reset_index(drop=True)
    if list(left_view["Benchmark"].astype(str)) != list(right_view["Benchmark"].astype(str)):
        return False
    numeric = ["S_Disc", "S_Sat", "S_Imp", "BHI"]
    return bool(np.allclose(left_view[numeric].to_numpy(dtype=float),
                            right_view[numeric].to_numpy(dtype=float),
                            rtol=0.0, atol=tolerance))


def _weights_payload(weights: dict[str, float]) -> dict[str, float | None]:
    return {key: _round(value) for key, value in (weights or {}).items()}


def _rank_lookup(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if frame is None or len(frame) == 0 or "Benchmark" not in frame.columns:
        return {}
    return frame.set_index(frame["Benchmark"].astype(str)).to_dict("index")


def _tag_strategies(frame: pd.DataFrame, inclusion_names) -> tuple[pd.DataFrame, dict, dict]:
    """Attach the display-group id to a pipeline indicator frame (positional)."""
    groups = benchmark_groups.index(inclusion_names)
    grouped = {name: (group_id, item) for group_id, group in groups.items() if len(group) > 1
               for name, item in group.items()}
    table = frame.copy()
    table["family"] = [benchmark_groups.family_key(name) for name in table["Benchmark"]]
    return table, groups, grouped


def run_custom_sandbox(params: dict[str, Any] | None = None,
                       matrix_path: str | Path | None = None) -> dict[str, Any]:
    """Recompute the published ranking for custom parameters and diff it.

    The computation is the published pipeline itself
    (``main.run_standard_pipeline``), executed either in memory or inside a
    temporary directory, so scores, ranks and weights are directly comparable
    with the published output and with :func:`main.run_standard_pipeline`.
    """
    started = time.time()
    params = params or {}
    validated = validate_sandbox_params(params)
    requested = normalize_snapshot_id(params.get("snapshot") or params.get("snapshot_id")
                                      or "latest_daily")
    # The snapshot generation is resolved exactly once per request: the
    # baseline artefacts, the evidence lookup and the custom run must all belong
    # to the same publication even if the pointer is swapped concurrently.
    # ``matrix_path`` is a trusted kwarg only (uploads); client payload keys are
    # never interpreted as filesystem paths.
    resolved = resolve_sandbox_source(matrix_path, requested)
    snapshot_id = resolved.snapshot_id
    input_path = resolved.matrix_path
    custom_matrix = resolved.source == "upload"

    baseline = sandbox_baseline(validated if custom_matrix else None, snapshot_id,
                               input_path if custom_matrix else None, source=resolved)
    custom_run = _run_pipeline(validated, input_path, family_impact=_archived_family_impact(resolved.directory))
    custom_indicators = _ensure_rank(custom_run["indicators"])
    if not isinstance(custom_indicators, pd.DataFrame) or custom_indicators.empty:
        raise ValueError(
            "Custom parameters produced no eligible benchmark; please relax the constraints."
        )

    baseline_indicators = baseline["indicators"]
    if not isinstance(baseline_indicators, pd.DataFrame):
        baseline_indicators = custom_indicators.iloc[0:0]

    custom_inclusion = custom_run.get("inclusion")
    inclusion_names = (list(custom_inclusion["Benchmark"]) if custom_inclusion is not None
                       else list(custom_indicators["Benchmark"]))
    baseline_names = (list(baseline_indicators["Benchmark"]) if len(baseline_indicators)
                      else inclusion_names)

    raw_table, groups, grouped_names = _tag_strategies(custom_indicators, inclusion_names)
    strategies = {row["Benchmark"]: row for row in raw_table.to_dict("records")}
    positive_impact = _archived_family_impact(resolved.directory) == benchmark_family_coverage.REPORT_IMPACT_VERSION
    visible, _, _ = _group_rankings(raw_table.drop(columns=["family"]), inclusion_names, positive_impact=positive_impact)
    baseline_table, _, _ = _tag_strategies(baseline_indicators, baseline_names)
    baseline_visible = (_group_rankings(baseline_table.drop(columns=["family"]), baseline_names, positive_impact=positive_impact)[0]
                        if len(baseline_table) else baseline_table)

    family_id = benchmark_groups.family_key
    base_index = baseline_visible.set_index(baseline_visible["Benchmark"].map(family_id)) \
        if len(baseline_visible) else pd.DataFrame()
    custom_index = visible.set_index(visible["Benchmark"].map(family_id))
    common = base_index.index.intersection(custom_index.index) if len(base_index) else pd.Index([])

    spearman = _spearman(base_index.loc[common, "Rank"], custom_index.loc[common, "Rank"]) \
        if len(common) else None
    kendall = _kendall(base_index.loc[common, "Rank"], custom_index.loc[common, "Rank"]) \
        if len(common) else None

    top_base = list(base_index.head(10).index)
    top_custom = list(custom_index.head(10).index)
    overlap = len(set(top_base) & set(top_custom))
    top20_base = base_index.sort_values("BHI", ascending=False).head(20).index if len(base_index) else []
    top20_custom = custom_index.sort_values("BHI", ascending=False).head(20).index
    top20_overlap = len(set(top20_base) & set(top20_custom))

    if len(base_index):
        ranks = pd.DataFrame({"base_rank": base_index["Rank"], "custom_rank": custom_index["Rank"]})
        rank_shift = (ranks["base_rank"] - ranks["custom_rank"]).abs()
    else:
        rank_shift = pd.Series(dtype=float)

    evidence = (_benchmark_evidence(snapshot_id, directory=resolved.directory)
                if not custom_matrix else {})
    report_rows = evidence.get("rows", {})
    board_urls = {b.get("benchmark"): b.get("url") for b in evidence.get("official_boards", [])
                  if b.get("valid_models")}
    publishers_by_strategy = {name: {r.get("publisher") or r.get("source_id") for r in entries}
                              for name, entries in report_rows.items()}
    for board in evidence.get("official_boards", []):
        if board.get("benchmark") and board.get("valid_models"):
            publishers_by_strategy.setdefault(board["benchmark"], set()).add(board.get("name"))
    base_lookup = base_index.to_dict("index")

    rankings = []
    for _, row in visible.iterrows():
        name = str(row["Benchmark"])
        base_row = base_lookup.get(family_id(name))
        same_strategy = base_row is not None and str(base_row["Benchmark"]) == name
        group = None
        strategy_items: list[dict[str, Any]] = []
        if name in grouped_names:
            group_id, descriptor = grouped_names[name]
            group = dict(descriptor, strategy_count=len(groups[group_id]))
            for variant, spec in sorted(groups[group_id].items(), key=lambda item: _strategy_order(*item)):
                result = strategies.get(variant)
                strategy_items.append({
                    **spec,
                    "benchmark": variant,
                    "selected": variant == name,
                    **_benchmark_source_fields(variant, spec, board_urls.get(variant)),
                    "rank": int(result["Rank"]) if result is not None else None,
                    "bhi": _round(result["BHI"]) if result is not None else None,
                    "n_models": int(result["N_Models"]) if result is not None else None,
                    "sources": sorted(filter(None, publishers_by_strategy.get(variant, set()))),
                })
        rankings.append({
            "benchmark_group": group,
            "scoring_strategies": strategy_items,
            "baseline_strategy_changed": base_row is not None and not same_strategy,
            "rank": int(row["Rank"]),
            "benchmark": name,
            "category": infer_category(name),
            "bhi": _round(row["BHI"]),
            "s_disc": _round(row["S_Disc"]),
            "s_sat": _round(row["S_Sat"]),
            "s_imp": _round(row["S_Imp"]),
            "robust_cv": _round(row["Robust_CV"]),
            "edr": _round(row["EDR"]),
            "s_static": _round(row["S_Static"]),
            "s_dynamic": _round(row["S_Dynamic"]),
            "n_models": int(row["N_Models"]),
            **_benchmark_source_fields(name, group, board_urls.get(name)),
            "baseline_rank": None if base_row is None else int(base_row["Rank"]),
            "baseline_bhi": _round(base_row["BHI"]) if same_strategy else None,
            "rank_delta": None if base_row is None else int(base_row["Rank"] - row["Rank"]),
            "bhi_delta": _round(row["BHI"] - base_row["BHI"]) if same_strategy else None,
            "tier": tier_for_bhi(_finite(row["BHI"])),
        })

    custom_weights = {key.lower(): float(value) for key, value in custom_run["weights"].items()}
    baseline_weights = {key.lower(): float(value) for key, value in (baseline.get("critic_weights") or {}).items()}
    weight_comparison = {
        "baseline": _weights_payload(baseline_weights),
        "custom": _weights_payload(custom_weights),
        "change": {key: _round(custom_weights.get(key, 0.0) - baseline_weights.get(key, 0.0))
                   for key in ("s_disc", "s_sat", "s_imp")},
    }
    internal_comparison = {
        "baseline": _weights_payload(baseline.get("internal_weights") or {}),
        "custom": _weights_payload(custom_run["internal_weights"]),
    }

    baseline_run = baseline.get("run")
    return {
        "params": {**_to_builtin(validated), "custom_matrix": custom_matrix},
        "default_params": dict(SANDBOX_DEFAULTS),
        "snapshot": {
            "snapshot_id": snapshot_id,
            "generation": (resolved.directory.name if resolved.directory is not None else None),
            "input_path": _display_sandbox_path(input_path),
            "input_source": resolved.source,
            "baseline_source": baseline.get("source"),
            "published_snapshot": baseline.get("directory") is not None,
            "parity": baseline.get("parity"),
        },
        "stats": {
            "benchmarks_ranked": int(len(visible)),
            "benchmarks_baseline": int(len(baseline_visible)),
            "scoring_strategies_ranked": int(len(custom_indicators)),
            "scoring_strategies_baseline": int(len(baseline_indicators)),
            "newly_included": [grouped_names.get(b, (None, {}))[1].get("label", b)
                               for b in custom_index.index if b not in base_index.index][:40],
            "newly_excluded": [grouped_names.get(b, (None, {}))[1].get("label", b)
                               for b in base_index.index if b not in custom_index.index][:40],
            "newly_included_count": int(len(custom_index.index.difference(base_index.index))),
            "newly_excluded_count": int(len(base_index.index.difference(custom_index.index))),
            "models": int(custom_run["total_models"]),
            "raw_rows": int(custom_run["raw_benchmarks"]),
            "algorithm": custom_run["route"],
            "spearman": _round(spearman),
            "kendall": _round(kendall),
            "top10_overlap": int(overlap),
            "top10_retention": _round(overlap / 10.0),
            "mean_rank_shift": _round(rank_shift.mean()) if len(rank_shift) else None,
            "max_rank_shift": int(rank_shift.max()) if rank_shift.notna().any() else None,
            "top20_overlap": top20_overlap,
            "top20_retention": _round(top20_overlap / 20.0),
            "elapsed_ms": round((time.time() - started) * 1000, 1),
            "compute_seconds": {
                "custom": custom_run["elapsed_seconds"],
                "baseline": (baseline_run or {}).get("elapsed_seconds"),
            },
        },
        "critic_weights": weight_comparison,
        "internal_weights": internal_comparison,
        "rankings": rankings,
    }


def _display_sandbox_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def _read_csv_safe(path: Path, limit: int | None = None, columns: list[str] | None = None) -> list[dict]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    if columns:
        frame = frame[[c for c in columns if c in frame.columns]]
    if limit:
        frame = frame.head(limit)
    return [_to_builtin(record) for record in frame.to_dict(orient="records")]


def _correlation_matrix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"labels": [], "matrix": []}
    frame = pd.read_csv(path, index_col=0)
    labels = [str(c) for c in frame.columns]
    matrix = [[_round(v) for v in row] for row in frame.to_numpy()]
    return {"labels": labels, "matrix": matrix}


def get_experiments_data() -> dict[str, Any]:
    exp = EXPERIMENTS_DIR
    component = exp / "component_analysis"
    sensitivity = exp / "parameter_sensitivity"
    robustness = exp / "robustness"
    temporal = exp / "temporal_133model"
    cold = exp / "cold_start"

    default_reference = {}
    for name in ("component_analysis",):
        pass

    return {
        "available": exp.exists(),
        "indicator_correlation": {
            "pearson": _correlation_matrix(component / "indicator_pearson_correlation.csv"),
            "spearman": _correlation_matrix(component / "indicator_spearman_correlation.csv"),
            "coverage": _read_csv_safe(component / "coverage_correlation.csv"),
        },
        "ablation": {
            "results": _read_csv_safe(component / "ablation_study_results.csv", limit=30),
            "total_benchmarks": len(pd.read_csv(component / "ablation_study_results.csv"))
            if (component / "ablation_study_results.csv").exists() else 0,
        },
        "parameter_sensitivity": {
            "edr_threshold": _read_csv_safe(sensitivity / "edr" / "threshold_ablation_results.csv"),
            "static_dynamic_weight": _read_csv_safe(
                sensitivity / "anti_saturation_weighting" / "static_dynamic_weight_sensitivity.csv"),
            "dynamic_window": _read_csv_safe(
                sensitivity / "dynamic_window" / "dynamic_window_sensitivity.csv"),
            "rcv_percentile": _read_csv_safe(sensitivity / "rcv" / "rcv_ranking_stability_metrics.csv"),
            "safety_factor": _read_csv_safe(
                sensitivity / "headroom" / "safety_factor_ranking_stability_metrics.csv"),
        },
        "robustness": {
            "noise": _read_csv_safe(robustness / "gaussian_noise" / "noise_decay_results.csv"),
            "noise_equal": _read_csv_safe(robustness / "gaussian_noise" / "noise_decay_results_EQUAL.csv"),
            "dropout": _read_csv_safe(robustness / "model_dropout" / "stability_decay_results.csv"),
            "dropout_equal": _read_csv_safe(
                robustness / "model_dropout" / "stability_decay_results_EQUAL.csv"),
            "targeted_zero": _read_csv_safe(
                robustness / "targeted_zero_score" / "aggregate_condition_metrics.csv"),
            "targeted_fixed": _read_csv_safe(
                robustness / "targeted_fixed_decrement" / "decrement_level_aggregate_metrics.csv", limit=40),
        },
        "temporal": {
            "top_movers": _read_csv_safe(temporal / "top_movers.csv", limit=120),
            "critic_weight_drift": _read_csv_safe(temporal / "critic_weight_drift.csv"),
            "benchmark_level_changes": _read_csv_safe(temporal / "benchmark_level_changes.csv", limit=307),
            "ranking_stability": _read_csv_safe(temporal / "ranking_stability_metrics.csv"),
            "score_stability": _read_csv_safe(temporal / "score_stability_metrics.csv"),
            "bootstrap_ci": _read_csv_safe(temporal / "bootstrap_confidence_intervals.csv"),
        },
        "cold_start": {
            "age_groups": _read_csv_safe(cold / "age_group_summary.csv"),
            "correlations": _read_csv_safe(cold / "age_correlations_full.csv"),
            "correlations_windows": _read_csv_safe(cold / "age_correlations_windows.csv"),
            "fairness": _read_csv_safe(cold / "top_quartile_fairness_test.csv"),
        },
        "paper_reference": _paper_reference(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _paper_reference() -> dict[str, Any]:
    return {
        "april": {"models": 117, "raw": 416, "ranked": 158,
                  "critic": {"s_disc": 0.3262540581, "s_sat": 0.3574271392, "s_imp": 0.3163188027}},
        "june": {"models": 133, "raw": 486, "ranked": 185,
                 "critic": {"s_disc": 0.3271684584, "s_sat": 0.3745101946, "s_imp": 0.2983213470}},
        "external_cohorts": {"known_saturated": {"mean": 0.225, "sd": 0.036},
                             "active_frontier": {"mean": 0.605, "sd": 0.045}},
    }


# --------------------------------------------------------------------------- #
# Snapshots payload
# --------------------------------------------------------------------------- #
_COMPARISON_CACHE: dict[tuple, dict[str, Any]] = {}


def _comparison_cache_key(left: str, right: str) -> tuple | None:
    """Key a pairwise comparison by both generations' ranking file stamps.

    Published generations are immutable, so a comparison can only change when
    one of the two ranking files changes (e.g. ``latest_daily`` re-pointed).
    """
    stamps = []
    for sid in (left, right):
        directory = _snapshot_dir(sid)
        if directory is None:
            return None
        stamps.append((directory.name, _path_stamp(directory / "final_bhi_rankings.csv")))
    return tuple(stamps)


def _cached_pair_comparison(left: str, right: str) -> dict[str, Any]:
    key = _comparison_cache_key(left, right)
    with _CACHE_LOCK:
        hit = _COMPARISON_CACHE.get(key) if key is not None else None
    if hit is not None:
        return hit
    cmp = compare_snapshots(left, right)
    summary = {
        "base": left,
        "target": right,
        "spearman": cmp["spearman"],
        "kendall": cmp["kendall"],
        "common_benchmarks": cmp["common_benchmarks"],
        "top_movers_up": cmp["top_movers_up"][:5],
        "top_movers_down": cmp["top_movers_down"][:5],
        "critic_weight_drift": cmp["critic_weight_drift"],
    }
    if key is not None:
        with _CACHE_LOCK:
            if len(_COMPARISON_CACHE) > 256:
                _COMPARISON_CACHE.clear()
            _COMPARISON_CACHE[key] = summary
    return summary


def get_snapshots_payload(*, summary_only: bool = False) -> dict[str, Any]:
    snapshots = discover_snapshots(summary_only=summary_only)
    if summary_only:
        return {'snapshots': snapshots, 'active_snapshot': snapshots[0]['snapshot_id'] if snapshots else None}
    comparisons = []
    comparable_snapshots = [s for s in snapshots if s['kind'] in {'latest', 'observed_daily', 'historical', 'baseline'}]
    ordered = [s['snapshot_id'] for s in sorted(comparable_snapshots,
               key=lambda item: (item['snapshot_date'], item['created_at'], item['snapshot_id']))]
    for left, right in zip(ordered, ordered[1:]):
        try:
            comparisons.append(_cached_pair_comparison(left, right))
        except Exception:  # noqa: BLE001
            continue

    drift = []
    for sid in ordered:
        try:
            data = load_snapshot(sid)
        except FileNotFoundError:
            continue
        drift.append({
            "snapshot_id": sid,
            "label": data.label,
            "critic_weights": {
                "s_disc": _round(data.critic_weights.get("s_disc")),
                "s_sat": _round(data.critic_weights.get("s_sat")),
                "s_imp": _round(data.critic_weights.get("s_imp")),
            },
            "internal_weights": {
                "robust_cv": _round(data.internal_weights.get("robust_cv")),
                "edr": _round(data.internal_weights.get("edr")),
            },
            "ranked_benchmarks": len(_group_rankings(data.frame, data.inclusion["Benchmark"], positive_impact=_positive_impact(data))[0]),
            "ranked_scoring_strategies": len(data.frame),
            "models": int(data.total_models),
        })

    temporal_movers = _read_csv_safe(EXPERIMENTS_DIR / "temporal_133model" / "top_movers.csv", limit=60)
    temporal_drift = _read_csv_safe(EXPERIMENTS_DIR / "temporal_133model" / "critic_weight_drift.csv")

    return {
        "snapshots": snapshots,
        "active_snapshot": "latest_daily" if any(s["snapshot_id"] == "latest_daily" for s in snapshots) else
        (snapshots[0]["snapshot_id"] if snapshots else None),
        "comparisons": comparisons,
        "critic_weight_drift": drift,
        "paper_temporal": {"top_movers": temporal_movers, "critic_weight_drift": temporal_drift},
    }


# --------------------------------------------------------------------------- #
# CSV upload helpers
# --------------------------------------------------------------------------- #
def validate_uploaded_matrix(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    frame = scraper.read_matrix(path)
    model_cols, meta_cols = _matrix_role_columns(frame)
    first = frame.columns[0]
    if str(first) != "Benchmark":
        raise ValueError(f"The first column must be named 'Benchmark', got {first!r}")
    if len(model_cols) < 3:
        raise ValueError("The uploaded matrix needs at least three model columns.")
    names = frame[first].astype(str).str.strip().tolist()
    has_release = any(name.lower() in ("release date", "release_date") for name in names)
    body = [name for name in names if name.lower() not in ("vendor", "release date", "release_date", "", "nan")]
    return {
        "models": len(model_cols),
        "metadata_columns": meta_cols,
        "benchmark_rows": len(body),
        "has_release_date_row": has_release,
        "rows": len(frame),
        "columns": len(frame.columns),
    }


__all__ = [
    "infer_category",
    "tier_for_bhi",
    "discover_snapshots",
    "load_snapshot",
    "build_rankings_table",
    "get_rankings",
    "get_overview",
    "get_benchmark_detail",
    "compare_snapshots",
    "get_snapshots_payload",
    "get_experiments_data",
    "run_pipeline_for_snapshot",
    "run_custom_sandbox",
    "load_matrix_cached",
    "invalidate_snapshot_cache",
    "validate_uploaded_matrix",
    "SANDBOX_DEFAULTS",
    "RESULT_FILES",
]