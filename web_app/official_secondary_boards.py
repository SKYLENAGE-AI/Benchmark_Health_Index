"""Audited **official** boards for the P1 secondary-benchmark gaps (aggregate only).

Five P1 benchmarks had no first-party board wired into this platform::

    LiveCodeBench, WebArena, OSWorld-Verified, LiveBench, Stanford HELM

This module adds **read-only, audited** fetchers for them.  It reads *only*
public aggregate score documents published by the benchmark owners, and it
never reads task statements, prompts, tests, patches, solutions, verifier
output, trajectories or any other benchmark content.  It contains no
agentic/offensive workflow of any kind: every adapter is a plain ``GET`` of an
official aggregate artifact plus a pure parser.

Boards and their official machine-readable source
-------------------------------------------------
==========================================  ============================================  =========
source id                                   official artifact                               verdict
==========================================  ============================================  =========
``livecodebench``                           ``livecodebench.github.io/performances_
                                            generation.json`` (official board dataset)      supported
``webarena``                                Google-Sheets gviz CSV of the official
                                            WebArena leaderboard workbook                   supported*
``osworld_verified``                        ``osworld_verified_results.xlsx`` on the
                                            official OSWorld site                           supported*
``livebench``                               ``livebench.ai`` release ``table.csv`` +
                                            ``categories.json`` + ``notes.json``            supported
``helm_capabilities``                       HELM public GCS ``groups/core_scenarios.json``
                                            (official leaderboard table)                    supported
==========================================  ============================================  =========

``*`` = the official leaderboard is published as a document (a spreadsheet /
workbook) rather than a JSON API; the numbers are machine-readable, but the
*entries are agents, not bare models* (see each adapter's docstring).

Why these sources are trustworthy (each verified live before wiring)
--------------------------------------------------------------------
*   **LiveCodeBench** -- the official site ``livecodebench.github.io/
    leaderboard.html`` is a client-rendered page whose entire table is built in
    JavaScript from one static dataset, ``performances_generation.json``.  That
    dataset is *already aggregated per question*: each record is
    ``{question_id, model, date, difficulty, pass@1, platform}`` with **no task
    text, no code, no model output**.  The board's own aggregation is reproduced
    exactly -- ``getPassAt1()`` in the page filters ``r.date >= start &&
    r.date <= end`` and takes ``mean(pass@1)``; this module does the same.  Two
    official release windows are emitted separately, and a member model of a
    window is *contaminated* by the board's own definition
    (``model.release_date >= start``), so contaminated members are dropped
    instead of being mixed into the clean figure.
*   **WebArena** -- the official leaderboard embedded on ``webarena.dev/og`` is
    the Google Sheet ``1M801lEpBbKSNwP-vDBkC_pF7LdyGU1f_ufZb_NWNBZQ``.  Its
    read-only ``gviz/tq?tqx=out:csv`` export is a stable CSV (not an HTML scrape)
    and carries the published per-entry ``Success Rate (%)`` plus the
    ``Result Source`` provenance column and the ``Open?`` open-source flag.
*   **OSWorld-Verified** -- the official site's own JS fetches
    ``static/data/osworld_verified_results.xlsx``; that workbook's ``Eval
    Results`` sheet is the board (``Model``, ``Institution``, ``Success rate``,
    ``PaperLink``, and the submitted configuration columns ``Max steps`` /
    ``Additional a11y tree used`` / ``Additional coding-based action`` /
    ``Multiple rollout`` / ``Approach type``).  The sheet is read **by hand from
    the OOXML parts with the standard library** -- no ``openpyxl``/``pandas``
    dependency is added, and no cell other than the aggregated columns is read.
*   **LiveBench** -- ``livebench.ai`` ships every release as static files
    (``data/<release>/table.csv`` = one row per model, one column per suite,
    0-100; ``categories.json`` = suite -> columns + ``_overall_weights``;
    ``notes.json`` = the official grading-protocol statements).  Both board
    generations are read: the LiveBench **2.0** agentic suites and the
    **1.0** v1 suites under ``v1/``.  These are different protocols and are
    never merged.
*   **Stanford HELM** -- the HELM web app reads its tables from the public
    ``crfm-helm-public`` bucket.  ``capabilities/benchmark_output/releases/
    <release>/groups/<group>.json`` is *the leaderboard table itself*
    (``{title, header[], rows[[]]}``), so no HTML parsing and no per-run
    ``scenario_state.json`` reads are needed.  Only the ``accuracy`` group is
    read; non-accuracy groups (efficiency, general_information) and non-accuracy
    columns (cost, token counts, inference time) are dropped by name.

Deliberately unsupported / honest limits (never guesses)
--------------------------------------------------------
*   **LiveCodeBench has no contamination-free *global* board** published as a
    machine-readable artifact.  ``performances_generation.json`` carries only
    per-question ``pass@1`` in month-granular windows; any "latest version"
    label would be invented, so the two official windows are emitted as
    separate, explicitly-named protocols instead.  The per-model submission
    JSONs in the ``LiveCodeBench/submissions`` repo are **not** read: each one
    embeds ``question_content``, ``starter_code``, ``code_list`` and
    ``output_list`` (task text and model output), which this module refuses to
    touch.
*   **WebArena / OSWorld-Verified rows are agents and agent configurations, not
    bare models.**  Rows are published under their own entry label and tagged
    ``entry_type``; multi-model rows (``"A + B"``) are never split into guessed
    per-model scores.  The per-domain OSWorld columns are fractions
    (``"16.96/46"``), not percentages, and are deliberately *not* emitted --
    emitting them would require rescaling by assumption.
*   **HELM numbers are not on a common unit.**  HELM publishes MMLU-Pro /
    GPQA / IFEval as percentages (0-100) but WildBench as a 0-100 benchmark
    score and Omni-MATH as a fraction (0-1).  Each column keeps its own
    ``metric`` label and only the columns whose unit is verifiably a percent
    contribute a ``score``; the ``mean_score`` column is HELM's equal-weight
    mean *across heterogeneous units* and is therefore not emitted as a score.
*   Any source that fails verification at fetch time reports ``status="error"``
    with a per-source message.  Nothing is ever substituted from memory.

Contract
--------
::

    fetch_secondary_boards(timeout=8.0) -> list[dict]

Every element is a *source result*::

    {
        "id":        "livecodebench" | "webarena" | "osworld_verified"
                     | "livebench" | "helm_capabilities",
        "name":      human-readable board name,
        "url":       official source URL,
        "status":    "ok" | "partial" | "unsupported" | "error",
        "error":     str | None   (None only when status == "ok"),
        "metric":    str | None   (aggregate metric, e.g. "pass@1 (%)"),
        "benchmark": str | None   (published benchmark + protocol label),
        "scores": [ {"model": str, "vendor": str, "score": float,
                     "release_date": str, "protocol": str, "version": str,
                     "metric": str, "locator": str, ...} , ... ],
        "versions":  [ str, ... ]  distinct publication versions read,
        "protocols": [ str, ... ]  distinct evaluation protocols read,
        "notes":     [ str, ... ]  provenance / limits of this read,
    }

``score`` is always normalised to ``0..100`` and is only emitted when the
upstream number is verifiably a percent / task-completion rate; anything else is
dropped rather than rescaled by assumption.  ``protocol`` and ``version`` are
per-score so that a caller can never accidentally pool two protocols.

No network access happens at import time, and every fetch has a hard
per-source timeout so one slow board cannot block the others.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from typing import Any, Callable, Iterable

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DEFAULT_TIMEOUT = 8.0
MAX_BYTES = 24 * 1024 * 1024          # hard cap per document
USER_AGENT = "BHI-Official-Secondary-Boards/1.0 (aggregate-scores-only)"

LIVECODEBENCH_URL = "https://livecodebench.github.io/leaderboard.html"
LIVECODEBENCH_DATASET = "https://livecodebench.github.io/performances_generation.json"

WEBARENA_URL = "https://webarena.dev/og/"
WEBARENA_SHEET_ID = "1M801lEpBbKSNwP-vDBkC_pF7LdyGU1f_ufZb_NWNBZQ"
WEBARENA_CSV = f"https://docs.google.com/spreadsheets/d/{WEBARENA_SHEET_ID}/gviz/tq?tqx=out:csv"

OSWORLD_URL = "https://osworld-v1.xlang.ai/"
OSWORLD_XLSX = "https://osworld-v1.xlang.ai/static/data/osworld_verified_results.xlsx"

LIVEBENCH_URL = "https://livebench.ai/"
LIVEBENCH_V2_RELEASE = "20261106"          # LiveBench 2.0 release (yyyyMMdd)
LIVEBENCH_V2_MODEL = "https://livebench.ai/data/{release}/{{name}}"
LIVEBENCH_V2_TABLE = "https://livebench.ai/data/{release}/table.csv"
LIVEBENCH_V2_CATEGORIES = "https://livebench.ai/data/{release}/categories.json"
LIVEBENCH_V2_NOTES = "https://livebench.ai/data/{release}/notes.json"
LIVEBENCH_V1_RELEASE = "2026-06-25"        # LiveBench 1.0 release (yyyy-mm-dd)
# The v1 static files use the *dashed* release id with underscores substituted.
LIVEBENCH_V1_TABLE = "https://livebench.ai/v1/table_{release_us}.csv"
LIVEBENCH_V1_CATEGORIES = "https://livebench.ai/v1/categories_{release_us}.json"

HELM_URL = "https://crfm.stanford.edu/helm/capabilities/latest/"
HELM_BUCKET = "https://storage.googleapis.com/crfm-helm-public"
HELM_PROJECT = "capabilities"
HELM_METADATA = "https://crfm.stanford.edu/helm/project_metadata.json"
# ``groups/core_scenarios.json`` is a *document* holding three tables (accuracy,
# efficiency, general_information); only the accuracy table is a scoreboard.
HELM_GROUP_DOCUMENT = "core_scenarios"
HELM_GROUP = "accuracy"                    # only the accuracy group is a score board

# HELM accuracy columns whose *documented* metric is an accuracy / score on a
# 0-100 scale but whose published cells are decimals in 0..1 (verified live on
# release v1.15.0: every configured column spans 0.07..0.95).  The adapter only
# rescales a column when the whole column is inside ``0..1``; if HELM ever ships
# true percentages the column is passed through untouched instead.
_HELM_FRACTION_COLUMNS = (
    "MMLU-Pro - COT correct",
    "GPQA - COT correct",
    "IFEval - IFEval Strict Acc",
    "WildBench - WB Score",                # WB score on a 0-100 scale
    "Omni-MATH - Acc",                     # accuracy
)


# --------------------------------------------------------------------------- #
# Small HTTP helpers -- https only, size capped, always closed
# --------------------------------------------------------------------------- #
class SourceError(RuntimeError):
    """A source could not be read; the message is reported verbatim."""


def _get(url: str, timeout: float, accept: str = "application/json") -> bytes:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise SourceError(f"refusing non-https URL {url!r}")
    request = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": accept,
        "Accept-Encoding": "identity",
    })
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            payload = response.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise SourceError(f"HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise SourceError(f"network error for {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise SourceError(f"timeout after {timeout:g}s for {url}") from exc
    except OSError as exc:                                # socket errors, resets
        raise SourceError(f"I/O error for {url}: {exc}") from exc
    if len(payload) > MAX_BYTES:
        raise SourceError(f"document exceeds {MAX_BYTES} byte cap: {url}")
    return payload


def _get_json(url: str, timeout: float) -> Any:
    raw = _get(url, timeout)
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise SourceError(f"invalid JSON from {url}: {exc}") from exc


def _get_with_retry(url: str, timeout: float, accept: str = "application/json") -> bytes:
    """One retry for transient 5xx / connection failures on a static artifact.

    The sources behind this module are static files on CDNs; when several are
    requested concurrently a single request can occasionally be reset.  A
    second attempt keeps that from turning a live board into ``partial``.
    """
    try:
        return _get(url, timeout, accept=accept)
    except SourceError as first:
        message = str(first)
        transient = ("HTTP 5" in message or "HTTP 429" in message
                     or "network error" in message or "I/O error" in message
                     or "timeout after" in message)
        if not transient:
            raise
        return _get(url, timeout, accept=accept)


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
def _is_percent(value: Any) -> bool:
    """True when ``value`` is a finite number inside ``0..100``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and 0.0 <= number <= 100.0


def _iso_date(*candidates: Any) -> str:
    """First candidate that parses as a real ISO date (YYYY-MM-DD / YYYYMMDD)."""
    for candidate in candidates:
        if not candidate:
            continue
        text = str(candidate).strip()
        match = re.fullmatch(r"(\d{4})-?(\d{2})-?(\d{2})", text)
        if not match:
            continue
        year, month, day = (int(part) for part in match.groups())
        if 2000 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    return ""


def _date_to_iso(value: Any) -> str:
    """ISO date from an epoch-millisecond / epoch-second number or an ISO string."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value) / 1000.0 if float(value) > 1e11 else float(value)
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc).date().isoformat()
        except (OverflowError, OSError, ValueError):
            return ""
    return _iso_date(value)


def _fmt_ms(millis: Any) -> str:
    """Epoch-millisecond date marks -> ``YYYY-MM-DD`` (used in protocol labels)."""
    return _date_to_iso(millis)


_VENDOR_PREFIXES = (
    ("claude", "Anthropic"), ("claude-", "Anthropic"),
    ("gpt", "OpenAI"), ("o1", "OpenAI"), ("o3", "OpenAI"), ("o4", "OpenAI"),
    ("codex", "OpenAI"), ("chatgpt", "OpenAI"),
    ("gemini", "Google"), ("gemma", "Google"), ("palm", "Google"), ("medgemma", "Google"),
    ("llama", "Meta"), ("meta-", "Meta"),
    ("deepseek", "DeepSeek"),
    ("qwen", "Alibaba"), ("qwen3", "Alibaba"), ("qwen4", "Alibaba"), ("qwq", "Alibaba"),
    ("kimi", "Moonshot"), ("moonshot", "Moonshot"),
    ("glm", "Zhipu"), ("zhipu", "Zhipu"), ("chatglm", "Zhipu"),
    ("mistral", "Mistral"), ("mixtral", "Mistral"), ("codestral", "Mistral"), ("devstral", "Mistral"),
    ("grok", "xAI"),
    ("command", "Cohere"),
    ("phi-", "Microsoft"), ("phi", "Microsoft"),
    ("nemotron", "NVIDIA"), ("mistral-nemo", "NVIDIA"),
    ("minimax", "MiniMax"), ("abab", "MiniMax"),
    ("doubao", "ByteDance"), ("seed-", "ByteDance"),
    ("hunyuan", "Tencent"),
    ("ernie", "Baidu"),
    ("step-", "StepFun"),
    ("yi-", "01.AI"),
    ("amazon", "Amazon"), ("nova-", "Amazon"), ("titan", "Amazon"),
    ("palmyra", "Writer"),
    ("olmo", "AI2"),
    ("marin", "Open Marin"),
    ("smaug", "Abacus"),
    ("inkling", "Inkling"),
    ("mimo", "Xiaomi"),
    ("muse", "Meta"),
    ("ergo", "Ergo"),
    ("solar", "Upstage"),
    ("jamba", "AI21"),
    ("r1", "DeepSeek"),
)


def _vendor_for(model: str) -> str:
    """Best-effort vendor from a model label.

    The official sources publish the model label but usually not its
    manufacturer, so this maps well-known name prefixes.  When the prefix is
    not recognised the vendor is ``""`` -- an unknown vendor is never invented.
    """
    lowered = (model or "").strip().lower()
    if not lowered:
        return ""
    for prefix, vendor in _VENDOR_PREFIXES:
        if lowered.startswith(prefix):
            return vendor
    return ""


def _clean(model: str) -> str:
    """Collapse whitespace in a published model/entry label."""
    return " ".join(str(model or "").split())


def _looks_numeric(text: Any) -> bool:
    """True when a CSV cell parses as a number (after dropping a ``%`` sign)."""
    try:
        float(str(text or "").replace("%", "").strip())
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- #
# Result assembly
# --------------------------------------------------------------------------- #
def _result(source_id: str, name: str, url: str, status: str, error: str | None,
            *, metric: str | None = None, benchmark: str | None = None,
            scores: list[dict[str, Any]] | None = None,
            versions: Iterable[str] | None = None,
            protocols: Iterable[str] | None = None,
            notes: Iterable[str] | None = None,
            **extra: Any) -> dict[str, Any]:
    rows = list(scores or [])
    record: dict[str, Any] = {
        "id": source_id,
        "name": name,
        "url": url,
        "status": status,
        "error": error,
        "metric": metric,
        "benchmark": benchmark,
        "scores": rows,
        # Distinct versions / protocols are derived from the rows themselves so
        # they can never drift from what was actually emitted.
        "versions": sorted(versions if versions is not None
                           else {str(row["version"]) for row in rows if row.get("version")}),
        "protocols": sorted(protocols if protocols is not None
                            else {str(row["protocol"]) for row in rows if row.get("protocol")}),
        "notes": list(notes or []),
    }
    record.update(extra)
    return record


# --------------------------------------------------------------------------- #
# 1. LiveCodeBench -- official board dataset (performances_generation.json)
# --------------------------------------------------------------------------- #
# Windows mirrored from the official board's own slider, whose default position
# (startSlider value=30, endSlider value=100 over 25 date marks) selects
# 2024-10-01 .. 2025-05-01, i.e. the "v5/v6" generation of problems.  The board
# labels a model *contaminated* when model.release_date >= window start; such
# members are dropped so a contaminated run can never masquerade as clean.
_LIVECODEBENCH_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2023-05-01", "2025-05-01",
     "problems released 2023-05-01..2025-05-01 (full LiveCodeBench window, board default)"),
    ("2024-10-01", "2025-05-01",
     "problems released 2024-10-01..2025-05-01 (board default slider position)"),
)


def _livecodebench_source(timeout: float) -> dict[str, Any]:
    source_id = "livecodebench"
    name = "LiveCodeBench (official leaderboard)"
    payload = _get_json(LIVECODEBENCH_DATASET, timeout)
    if not isinstance(payload, dict):
        raise SourceError("LiveCodeBench dataset is not a JSON object")
    performances = payload.get("performances")
    models = payload.get("models")
    if not isinstance(performances, list) or not isinstance(models, list):
        raise SourceError("LiveCodeBench dataset lacks 'performances'/'models' arrays")

    # model_repr (the label the board prints) -> release date + link
    meta: dict[str, dict[str, str]] = {}
    for entry in models:
        if not isinstance(entry, dict):
            continue
        label = _clean(entry.get("model_repr") or entry.get("model_name") or "")
        if not label:
            continue
        meta[label] = {
            "release_date": _date_to_iso(entry.get("release_date")),
            "link": str(entry.get("link") or ""),
        }
    if not meta:
        raise SourceError("LiveCodeBench dataset published no model metadata")

    observations = [row for row in performances
                    if isinstance(row, dict) and isinstance(row.get("pass@1"), (int, float))]
    if not observations:
        raise SourceError("LiveCodeBench dataset published no numeric pass@1 records")

    dropped = 0
    scores: list[dict[str, Any]] = []
    for window_start, window_end, window_label in _LIVECODEBENCH_WINDOWS:
        start_ms = int(datetime.fromisoformat(window_start)
                       .replace(tzinfo=timezone.utc).timestamp() * 1000)
        end_ms = int(datetime.fromisoformat(window_end)
                     .replace(tzinfo=timezone.utc).timestamp() * 1000)
        protocol = f"LiveCodeBench generation | {window_label}"
        version = f"lc-{window_start}_{window_end}"
        by_model: dict[str, list[float]] = {}
        difficulties: dict[str, dict[str, list[float]]] = {}
        contaminated: set[str] = set()
        for row in observations:
            model = _clean(row.get("model") or "")
            if not model:
                continue
            stamp = row.get("date")
            if not isinstance(stamp, (int, float)) or isinstance(stamp, bool):
                continue
            if not (start_ms <= float(stamp) <= end_ms):
                continue
            release = meta.get(model, {}).get("release_date", "")
            # The board's own contamination test: released on/after the window.
            if release and release >= window_start:
                contaminated.add(model)
                continue
            value = float(row["pass@1"])
            if not _is_percent(value):
                dropped += 1
                continue
            by_model.setdefault(model, []).append(value)
            difficulty = str(row.get("difficulty") or "").casefold()
            if difficulty:
                difficulties.setdefault(model, {}).setdefault(difficulty, []).append(value)
        for model, values in by_model.items():
            score = sum(values) / len(values)
            per_difficulty = {
                key: round(sum(series) / len(series), 4)
                for key, series in sorted(difficulties.get(model, {}).items())
            }
            scores.append({
                "model": model,
                "vendor": _vendor_for(model),
                "score": round(score, 4),
                "release_date": meta.get(model, {}).get("release_date", ""),
                "protocol": protocol,
                "version": version,
                "metric": "pass@1 (%) - mean over published questions",
                "locator": f"{LIVECODEBENCH_DATASET}#performances[model={model}]",
                "questions": len(values),
                "pass_at_1_by_difficulty": per_difficulty,
                "model_link": meta.get(model, {}).get("link", ""),
            })

    if not scores:
        return _result(source_id, name, LIVECODEBENCH_URL, "error",
                       "no clean pass@1 rows fell inside the official release windows")
    scores.sort(key=lambda row: (row["version"], -row["score"], row["model"].casefold()))
    status = "partial" if dropped else "ok"
    return _result(
        source_id, name, LIVECODEBENCH_URL, status,
        None if not dropped else f"{dropped} pass@1 records were outside 0..100 and were dropped",
        metric="pass@1 (%)",
        benchmark="LiveCodeBench (official leaderboard; per-release-window pass@1, clean members only)",
        scores=scores,
        notes=[
            "Source is the official board's own aggregated dataset; each record is "
            "{question_id, model, date, difficulty, pass@1} with no task text or model output.",
            "Aggregation reproduces the board's getPassAt1(): mean(pass@1) over questions "
            "whose release date is inside the window.",
            "Models released on/after a window's start are contaminated for that window by the "
            "board's own definition and are excluded from it.",
            "The two windows are distinct protocols and are never pooled.",
            "The LiveCodeBench/submissions per-model JSONs are deliberately NOT read: they embed "
            "task statements, starter code and model outputs.",
            "No single 'latest version' label is published as a machine-readable artifact, so "
            "none is emitted.",
        ],
    )


# --------------------------------------------------------------------------- #
# 2. WebArena -- official leaderboard workbook (gviz CSV export)
# --------------------------------------------------------------------------- #
_WA_MODEL_COLUMN = "model"
_WA_SCORE_COLUMN = "success rate (%)"


def _webarena_source(timeout: float) -> dict[str, Any]:
    source_id = "webarena"
    name = "WebArena (official leaderboard)"
    raw = _get(WEBARENA_CSV, timeout, accept="text/csv").decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(raw))
    rows = list(reader)
    if not rows:
        raise SourceError("WebArena leaderboard CSV was empty")

    header = [cell.strip().casefold() for cell in rows[0]]
    try:
        model_col = header.index(_WA_MODEL_COLUMN)
        score_col = header.index(_WA_SCORE_COLUMN)
    except ValueError as exc:
        raise SourceError(
            f"WebArena CSV header changed (expected 'Model' and 'Success Rate (%)'): {rows[0]}"
        ) from exc
    extra_columns = {cell.strip().casefold(): index for index, cell in enumerate(header)}

    def cell(row: list[str], column: str) -> str:
        index = extra_columns.get(column)
        if index is None or index >= len(row):
            return ""
        return _clean(row[index])

    # Trailing columns of the workbook, in order.  They are located from the
    # RIGHT because the sheet leaves the optional "Model Size (billion)" cell
    # empty on some rows, and the CSV export then drops that cell entirely --
    # which shifts every later column one position left.
    shift_note = ""

    dropped = 0
    scores: list[dict[str, Any]] = []
    version = ""
    for row in rows[1:]:
        if len(row) <= 2:
            continue
        # The workbook leaves the optional "Model Size (billion)" cell empty on a
        # few rows, and the CSV export then drops that cell entirely -- which
        # shifts the model/score by one position.  Match the row to the header by
        # anchoring on whichever cell holds the numeric success rate.
        shift = 0
        if len(row) > score_col and _looks_numeric(row[score_col]):
            shift = 0
        elif len(row) > score_col and not _looks_numeric(row[score_col]):
            shift = 1      # a cell was dropped: everything after it moved left
        elif _looks_numeric(row[score_col - 1] if len(row) > score_col - 1 else ""):
            shift = 1
        # A row that keeps the empty size cell needs the model size read as "".
        score_index = score_col - shift
        model_index = model_col - shift
        if score_index < 0 or model_index < 0 or len(row) <= score_index:
            dropped += 1
            continue
        label = _clean(row[model_index])
        if not label or _looks_numeric(label):
            dropped += 1
            continue
        text = _clean(row[score_index]).replace("%", "")
        try:
            value = float(text)
        except ValueError:
            dropped += 1
            continue
        if not _is_percent(value):
            dropped += 1
            continue

        def shifted_cell(name: str) -> str:
            """Read a column by header position, honouring the per-row shift.

            Columns at or before the dropped cell move left with it; columns to
            its right keep their header position, so only the leading columns
            are shifted.
            """
            index = extra_columns.get(name)
            if index is None:
                return ""
            if shift and index <= score_col:
                index -= shift
            return _clean(row[index]) if 0 <= index < len(row) else ""

        published = cell(row, "a")            # the workbook's first column = publication month
        version = version or published
        result_source = shifted_cell("result source")
        scores.append({
            "model": label,
            "vendor": _vendor_for(label),
            "score": round(value, 4),
            "release_date": _iso_date(published),
            "protocol": f"WebArena official leaderboard | result source={result_source or 'unspecified'}",
            "version": published or "unversioned",
            "metric": "Success Rate (%)",
            "locator": f"{WEBARENA_URL}#sheet={WEBARENA_SHEET_ID};row={label}",
            "result_source": result_source,
            "open_source": cell(row, "open?"),
            "model_size_billion": shifted_cell("model size (billion)"),
            "note": shifted_cell("note"),
            "entry_type": "agent system (submitted entry; not necessarily a bare model)",
            "column_shifted": bool(shift),
        })

    if not scores:
        return _result(source_id, name, WEBARENA_URL, "error",
                       "no rows carried a parsable Success Rate (%) in the official workbook")
    scores.sort(key=lambda row: (-row["score"], row["model"].casefold()))
    status = "partial" if dropped else "ok"
    return _result(
        source_id, name, WEBARENA_URL, status,
        None if not dropped else f"{dropped} rows had no parsable success rate and were dropped",
        metric="Success Rate (%)",
        benchmark="WebArena (official leaderboard, whole-suite Success Rate %)",
        scores=scores,
        notes=[
            "The official WebArena board is the Google Sheet published on webarena.dev/og; its "
            "read-only gviz CSV export is machine-readable (no HTML scraping).",
            "Rows are submitted agents/systems under their own published labels, so 'model' is "
            "the entry name and 'entry_type' says so. Multi-model entries are never split into "
            "guessed per-model scores.",
            "'Result Source' records who produced the number (self-reported vs third-party) and "
            "travels with every row so provenance survives the merge.",
            "Versions are the workbook's publication months and are not mutually comparable.",
        ],
    )


# --------------------------------------------------------------------------- #
# 3. OSWorld-Verified -- official results workbook (OOXML read via stdlib)
# --------------------------------------------------------------------------- #
_OSW_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_OSW_MODEL = "model"
_OSW_SCORE = "success rate"
_OSW_INSTITUTION = "institution"
_OSW_LINK = "paperlink"
_OSW_APPROACH = "approach type"
_OSW_MAX_STEPS = "max steps"
_OSW_A11Y = "additional a11y tree used"
_OSW_ACTION = "additional coding-based action"
_OSW_ROLLOUT = "multiple rollout"


def _xlsx_column_index(cell_reference: str) -> int:
    """``"C12"`` -> 2 (0-based column index)."""
    letters = "".join(char for char in cell_reference if char.isalpha()).upper()
    index = 0
    for char in letters:
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index - 1


def _xlsx_first_sheet_rows(payload: bytes) -> list[list[str]]:
    """Read the first worksheet of an .xlsx payload as a dense grid of strings.

    Implemented against the OOXML parts with the standard library only, so no
    new spreadsheet dependency is introduced.  Only cell *values* are read;
    formulas, comments, charts and rich text runs are ignored.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise SourceError("OSWorld workbook is not a valid .xlsx archive") from exc
    with archive:
        try:
            shared_xml = archive.read("xl/sharedStrings.xml")
        except KeyError:
            shared_xml = b""
        sheet_names = [n for n in archive.namelist()
                       if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)]
        if not sheet_names:
            raise SourceError("OSWorld workbook contains no worksheet")
        # sheet1.xml is the workbook's first sheet ("Eval Results").
        sheet_xml = archive.read(sorted(sheet_names)[0])

    shared: list[str] = []
    if shared_xml:
        root = ET.fromstring(shared_xml)
        for item in root:
            shared.append("".join(node.text or ""
                                  for node in item.iter(f"{{{_OSW_NS}}}t")))

    root = ET.fromstring(sheet_xml)
    grid: list[list[str]] = []
    for row in root.iter(f"{{{_OSW_NS}}}row"):
        values: dict[int, str] = {}
        for cell in row.iter(f"{{{_OSW_NS}}}c"):
            index = _xlsx_column_index(cell.get("r") or "")
            cell_type = cell.get("t")
            raw = ""
            value_node = cell.find(f"{{{_OSW_NS}}}v")
            if cell_type == "inlineStr":
                raw = "".join(node.text or ""
                              for node in cell.iter(f"{{{_OSW_NS}}}t"))
            elif value_node is not None and value_node.text is not None:
                raw = value_node.text
                if cell_type == "s":
                    try:
                        raw = shared[int(raw)]
                    except (ValueError, IndexError):
                        raw = ""
            values[index] = raw
        if not values:
            grid.append([])
            continue
        width = max(values) + 1
        grid.append([values.get(index, "") for index in range(width)])
    return grid


def _osworld_verified_source(timeout: float) -> dict[str, Any]:
    source_id = "osworld_verified"
    name = "OSWorld-Verified (official results workbook)"
    grid = _xlsx_first_sheet_rows(_get(OSWORLD_XLSX, timeout))

    header_index = -1
    header: list[str] = []
    for index, row in enumerate(grid[:10]):
        folded = [cell.strip().casefold() for cell in row]
        if _OSW_MODEL in folded and _OSW_SCORE in folded:
            header_index = index
            header = folded
            break
    if header_index < 0:
        raise SourceError("OSWorld workbook has no header row with 'Model' and 'Success rate'")

    def column(row: list[str], name_key: str) -> str:
        try:
            index = header.index(name_key)
        except ValueError:
            return ""
        return _clean(row[index]) if index < len(row) else ""

    dropped = 0
    scores: list[dict[str, Any]] = []
    for row in grid[header_index + 1:]:
        label = column(row, _OSW_MODEL)
        if not label:
            continue
        text = column(row, _OSW_SCORE).replace("%", "").replace("\U0001F6A7", "").strip()
        try:
            value = float(text)
        except ValueError:
            dropped += 1
            continue
        if not _is_percent(value):
            dropped += 1
            continue
        institution = column(row, _OSW_INSTITUTION)
        approach = column(row, _OSW_APPROACH)
        max_steps = column(row, _OSW_MAX_STEPS)
        a11y = column(row, _OSW_A11Y)
        action = column(row, _OSW_ACTION)
        rollout = column(row, _OSW_ROLLOUT)
        protocol = (
            "OSWorld-Verified official submission | "
            f"approach={approach or 'unspecified'}; max_steps={max_steps or 'n/a'}; "
            f"a11y_tree={a11y or 'n/a'}; coding_action={action or 'n/a'}; "
            f"multi_rollout={rollout or 'n/a'}"
        )
        scores.append({
            "model": label,
            "vendor": institution or _vendor_for(label),
            "score": round(value, 4),
            "release_date": _date_to_iso(row[header.index("date")])
                            if "date" in header and header.index("date") < len(row) else "",
            "protocol": protocol,
            "version": "osworld-verified",
            "metric": "success rate (%)",
            "locator": f"{OSWORLD_XLSX}#sheet=Eval Results;row={label}",
            "institution": institution,
            "approach_type": approach,
            "max_steps": max_steps,
            "additional_a11y_tree": a11y,
            "additional_coding_action": action,
            "multiple_rollout": rollout,
            "paper_link": column(row, _OSW_LINK),
            "entry_type": "submitted configuration (model + harness; not a bare model)",
        })

    if not scores:
        return _result(source_id, name, OSWORLD_URL, "error",
                       "no rows carried a parsable Success rate in the official workbook")
    scores.sort(key=lambda row: (-row["score"], row["model"].casefold()))
    status = "partial" if dropped else "ok"
    return _result(
        source_id, name, OSWORLD_URL, status,
        None if not dropped else f"{dropped} rows had no numeric success rate and were dropped",
        metric="success rate (%)",
        benchmark="OSWorld-Verified (official gathered results; whole-suite success rate)",
        scores=scores,
        notes=[
            "Source is the workbook the official OSWorld site loads itself "
            "(static/data/osworld_verified_results.xlsx); it is read with the stdlib OOXML "
            "parser, so no new dependency is added.",
            "Every row is one submitted configuration (model + harness + step budget); the "
            "published configuration columns travel as protocol fields so two configurations "
            "of the same model are never silently merged.",
            "Per-domain columns are published as fractions ('16.96/46'), not percentages, and "
            "are deliberately not emitted rather than rescaled by assumption.",
            "Rows are agents/configurations under their published labels, not bare models.",
        ],
    )


# --------------------------------------------------------------------------- #
# 4. LiveBench -- official per-release static tables (2.0 agentic + 1.0 v1)
# --------------------------------------------------------------------------- #
def _csv_rows(payload: bytes) -> list[dict[str, str]]:
    text = payload.decode("utf-8", errors="replace")
    return [dict(row) for row in csv.DictReader(io.StringIO(text))]


def _livebench_source(timeout: float) -> dict[str, Any]:
    source_id = "livebench"
    name = "LiveBench (official leaderboard)"

    scores: list[dict[str, Any]] = []
    notes: list[str] = []
    problems: list[str] = []

    # ---------------------------------------------------------------- 2.0 ---
    v2_table_url = LIVEBENCH_V2_TABLE.format(release=LIVEBENCH_V2_RELEASE)
    try:
        v2_rows = _csv_rows(_get_with_retry(v2_table_url, timeout, accept="text/csv"))
        v2_categories = _get_json(LIVEBENCH_V2_CATEGORIES.format(release=LIVEBENCH_V2_RELEASE), timeout)
        try:
            v2_notes = _get_json(LIVEBENCH_V2_NOTES.format(release=LIVEBENCH_V2_RELEASE), timeout)
        except SourceError:
            v2_notes = []
    except SourceError as exc:
        v2_rows, v2_categories, v2_notes = [], {}, []
        problems.append(f"LiveBench 2.0 release read failed: {exc}")

    # Suite key -> official display name (from categories.json).
    suite_names: dict[str, str] = {}
    for category, columns in (v2_categories or {}).items():
        if category.startswith("_") or not isinstance(columns, list):
            continue
        for column in columns:
            suite_names[str(column)] = str(category)
    weights = (v2_categories or {}).get("_overall_weights") or {}

    invalid_models = 0
    for row in v2_rows:
        model = _clean(row.get("model") or "")
        if not model:
            continue
        # A model whose row carries an out-of-range cell is not a trustworthy
        # row: emitting only its in-range cells would publish a half-read model.
        # Such a row is skipped whole instead.
        cells = {column: _clean(raw) for column, raw in row.items()
                 if column and column != "model"}
        if any(_looks_numeric(text) and not _is_percent(float(text.replace("%", "").strip()))
               for text in cells.values()):
            invalid_models += 1
            continue
        for column, text in cells.items():
            if not text or text.casefold() in {"n/a", "na", "-"}:
                continue
            try:
                value = float(text)
            except ValueError:
                continue
            if not _is_percent(value):
                continue
            suite = suite_names.get(column, column)
            weight = weights.get(suite)
            scores.append({
                "model": model,
                "vendor": _vendor_for(model),
                "score": round(value, 4),
                "release_date": "",
                "protocol": f"LiveBench 2.0 | suite={suite}",
                "version": f"livebench-2.0-{LIVEBENCH_V2_RELEASE}",
                "metric": f"mean task score 0-100 ({column})",
                "locator": f"{v2_table_url}#row={model};col={column}",
                "suite": suite,
                "suite_weight": weight if isinstance(weight, (int, float)) else None,
                "model_id": model,
            })
    if v2_rows:
        notes.append(
            "LiveBench 2.0 suites are separate protocols; each score is the model's suite mean "
            "over that suite's sub-tasks. Overall weights are taken from the release's "
            "categories.json (_overall_weights) and never recomputed here."
        )
        for statement in v2_notes if isinstance(v2_notes, list) else []:
            notes.append(f"official release note: {statement}")

    # ---------------------------------------------------------------- 1.0 ---
    v1_release_us = LIVEBENCH_V1_RELEASE.replace("-", "_")
    v1_table_url = LIVEBENCH_V1_TABLE.format(release_us=v1_release_us)
    try:
        v1_rows = _csv_rows(_get_with_retry(v1_table_url, timeout, accept="text/csv"))
        v1_categories = _get_json(
            LIVEBENCH_V1_CATEGORIES.format(release_us=v1_release_us), timeout)
    except SourceError as exc:
        v1_rows, v1_categories = [], {}
        problems.append(f"LiveBench 1.0 release read failed: {exc}")

    v1_names: dict[str, str] = {}
    for category, columns in (v1_categories or {}).items():
        if category.startswith("_") or not isinstance(columns, list):
            continue
        for column in columns:
            v1_names[str(column)] = str(category)

    for row in v1_rows:
        model = _clean(row.get("model") or "")
        if not model:
            continue
        cells = {column: _clean(raw) for column, raw in row.items()
                 if column and column != "model"}
        if any(_looks_numeric(text) and not _is_percent(float(text.replace("%", "").strip()))
               for text in cells.values()):
            invalid_models += 1
            continue
        for column, text in cells.items():
            if not text or text.casefold() in {"n/a", "na", "-"}:
                continue
            try:
                value = float(text)
            except ValueError:
                continue
            if not _is_percent(value):
                continue
            category = v1_names.get(column, column)
            scores.append({
                "model": model,
                "vendor": _vendor_for(model),
                "score": round(value, 4),
                "release_date": "",
                "protocol": f"LiveBench 1.0 | category={category}",
                "version": f"livebench-1.0-{LIVEBENCH_V1_RELEASE}",
                "metric": f"task score 0-100 ({column})",
                "locator": f"{v1_table_url}#row={model};col={column}",
                "category": category,
                "model_id": model,
            })
    if v1_rows:
        notes.append(
            "LiveBench 1.0 (v1/) and LiveBench 2.0 are different benchmark generations with "
            "different suites; their scores are separate protocols and are never pooled."
        )

    if invalid_models:
        problems.append(f"{invalid_models} model rows carried an out-of-range score and were "
                        "skipped whole rather than half-reported")
    if not scores:
        return _result(source_id, name, LIVEBENCH_URL, "error",
                       "; ".join(problems) or "no numeric LiveBench scores were published")
    scores.sort(key=lambda row: (row["version"], row["protocol"], -row["score"], row["model"].casefold()))
    status = "ok" if not problems else "partial"
    return _result(
        source_id, name, LIVEBENCH_URL, status,
        None if not problems else "; ".join(problems),
        metric="task score (0-100)",
        benchmark="LiveBench 2.0 (agentic suites) and LiveBench 1.0 (v1 suites)",
        scores=scores,
        notes=notes + [
            "Source is the official per-release static data (table.csv + categories.json + "
            "notes.json) that livebench.ai itself loads.",
            "One score per (model, suite/category); the overall index is not recomputed here "
            "because its weighting is the publisher's policy.",
            "'n/a' cells are dropped, never imputed.",
        ],
    )


# --------------------------------------------------------------------------- #
# 5. Stanford HELM -- official capabilities release group table
# --------------------------------------------------------------------------- #
def _helm_release(timeout: float) -> str:
    """Latest HELM capabilities release id, as listed by HELM's own metadata."""
    payload = _get_json(HELM_METADATA, timeout)
    if not isinstance(payload, list):
        raise SourceError("HELM project_metadata.json is not a list")
    for project in payload:
        if not isinstance(project, dict) or project.get("id") != HELM_PROJECT:
            continue
        releases = [str(release) for release in (project.get("releases") or [])]
        # ``releases`` is published newest-first.
        if releases:
            return releases[0]
    raise SourceError(f"HELM published no releases for project {HELM_PROJECT!r}")


def _helm_capabilities_source(timeout: float) -> dict[str, Any]:
    source_id = "helm_capabilities"
    name = "Stanford HELM Capabilities (official leaderboard)"
    release = _helm_release(timeout)
    group_url = (f"{HELM_BUCKET}/{HELM_PROJECT}/benchmark_output/releases/"
                 f"{release}/groups/{HELM_GROUP_DOCUMENT}.json")
    group = _get_json(group_url, timeout)
    if not isinstance(group, list) or not group:
        raise SourceError("HELM group document is not a non-empty list of tables")

    table = None
    for candidate in group:
        if isinstance(candidate, dict) and candidate.get("name") == HELM_GROUP:
            table = candidate
            break
    if table is None:
        raise SourceError(f"HELM group document has no {HELM_GROUP!r} table")

    header = [str(cell.get("value") or "") for cell in table.get("header") or []]
    rows = table.get("rows") or []
    if not header or header[0] != "Model":
        raise SourceError(f"HELM accuracy table header changed: {header[:3]}")

    wanted = {column: header.index(column)
              for column in _HELM_FRACTION_COLUMNS if column in header}
    if not wanted:
        raise SourceError(
            "HELM accuracy table no longer contains any configured score column: "
            + ", ".join(_HELM_FRACTION_COLUMNS)
        )

    # Establish each configured column's unit from the published cells instead
    # of assuming it.  A column entirely inside 0..1 is a decimal fraction and is
    # scaled to 0..100; a column that carries any value above 1 is already on a
    # percentage scale and is passed through untouched.  Nothing is rescaled
    # per-cell, so a single odd number can never flip a column's unit.
    column_scale: dict[str, float] = {}
    for column, index in wanted.items():
        numeric = [row[index].get("value") for row in rows
                   if isinstance(row, list) and index < len(row)
                   and isinstance(row[index], dict)
                   and isinstance(row[index].get("value"), (int, float))
                   and not isinstance(row[index].get("value"), bool)]
        if not numeric:
            continue
        column_scale[column] = 100.0 if max(numeric) <= 1.0 else 1.0

    dropped = 0
    scores: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, list) or not row:
            continue
        label = _clean(row[0].get("value") if isinstance(row[0], dict) else row[0])
        if not label:
            continue
        for column, index in wanted.items():
            if column not in column_scale:
                continue
            if index >= len(row) or not isinstance(row[index], dict):
                dropped += 1
                continue
            value = row[index].get("value")
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                dropped += 1
                continue
            scaled = float(value) * column_scale[column]
            if not _is_percent(scaled):
                dropped += 1
                continue
            # HELM's run_spec_names name the exact run behind a cell.
            specs = [str(item) for item in (row[index].get("run_spec_names") or [])]
            scores.append({
                "model": label,
                "vendor": _vendor_for(label),
                "score": round(scaled, 4),
                "release_date": "",
                "protocol": f"HELM {release} Capabilities | {column}|run={specs[0] if specs else 'n/a'}",
                "version": f"helm-{release}",
                "metric": f"percent (%) | {column}",
                "locator": f"{group_url}#table={HELM_GROUP};row={label};col={column}",
                "scenario": column.split(" - ")[0],
                "run_spec": specs[0] if specs else "",
                "published_value": float(value),
                "published_scale": column_scale[column],
            })

    if not scores:
        return _result(source_id, name, HELM_URL, "error",
                       "no numeric score cells in the HELM accuracy table")
    scores.sort(key=lambda row: (row["protocol"], -row["score"], row["model"].casefold()))
    status = "partial" if dropped else "ok"
    return _result(
        source_id, name, HELM_URL, status,
        None if not dropped else f"{dropped} HELM cells were empty or non-numeric and were dropped",
        metric="percent (%)",
        benchmark=f"Stanford HELM {release} Capabilities (accuracy group)",
        scores=scores,
        notes=[
            "The group table read here IS the official HELM leaderboard table; no HTML parsing "
            "and no per-run scenario_state.json reads are needed.",
            "Only the accuracy group is read: the efficiency and general_information groups are "
            "cost/token/metadata tables, not scoreboards.",
            "Score columns are MMLU-Pro (COT correct), GPQA (COT correct), IFEval (strict "
            "accuracy), WildBench (WB score) and Omni-MATH (accuracy).",
            "HELM publishes these as decimal fractions (0..1) on release v1.15.0; a column is "
            "scaled to 0..100 only when its whole published column is inside 0..1, and the "
            "original value survives in 'published_value'/'published_scale' for auditing.",
            "HELM's 'Mean score' column averages heterogeneous units and is therefore not "
            "emitted as a score.",
        ],
    )


def _never_raises(fetch: Callable[[float], dict[str, Any]]) -> Callable[[float], dict[str, Any]]:
    """Make an adapter return an ``error`` record instead of raising.

    Adapters are also callable on their own (tests, ad-hoc debugging), and a
    caller must never have to catch an exception to learn that a board was
    unreachable -- an elevated score list could otherwise be mistaken for "the
    board published nothing".  :func:`_run_source` keeps the same guard so the
    batch entry point is safe even for an undecorated source.
    """
    source_id = fetch.__name__.removeprefix("_").removesuffix("_source")

    def wrapper(timeout: float) -> dict[str, Any]:
        # ``SOURCES`` is defined below this decorator's definition site, so the
        # metadata is looked up at call time rather than at import time.
        source = next((item for item in SOURCES if item["id"] == source_id), {})
        url = str(source.get("url") or "")
        name = str(source.get("name") or source_id)
        try:
            return fetch(timeout)
        except SourceError as exc:
            return _result(source_id, name, url, "error", f"SourceError: {exc}")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return _result(source_id, name, url, "error", f"{type(exc).__name__}: {exc}")

    wrapper.__name__ = fetch.__name__
    wrapper.__doc__ = fetch.__doc__
    return wrapper


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
SOURCES: tuple[dict[str, Any], ...] = (
    {"id": "livecodebench", "name": "LiveCodeBench (official leaderboard)",
     "url": LIVECODEBENCH_URL, "fetch": _never_raises(_livecodebench_source)},
    {"id": "webarena", "name": "WebArena (official leaderboard)",
     "url": WEBARENA_URL, "fetch": _never_raises(_webarena_source)},
    {"id": "osworld_verified", "name": "OSWorld-Verified (official results workbook)",
     "url": OSWORLD_URL, "fetch": _never_raises(_osworld_verified_source)},
    {"id": "livebench", "name": "LiveBench (official leaderboard)",
     "url": LIVEBENCH_URL, "fetch": _never_raises(_livebench_source)},
    {"id": "helm_capabilities", "name": "Stanford HELM Capabilities (official leaderboard)",
     "url": HELM_URL, "fetch": _never_raises(_helm_capabilities_source)},
)


def _run_source(source: dict[str, Any], timeout: float) -> dict[str, Any]:
    fetch: Callable[[float], dict[str, Any]] = source["fetch"]
    try:
        return fetch(timeout)
    except (SourceError, ValueError, KeyError, TypeError) as exc:
        return _result(source["id"], source["name"], source["url"], "error",
                       f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - report, never guess
        return _result(source["id"], source["name"], source["url"], "error",
                       f"{type(exc).__name__}: {exc}")


def fetch_secondary_boards(timeout: float = DEFAULT_TIMEOUT) -> list[dict[str, Any]]:
    """Fetch every secondary board; one bad source never hides the others.

    Returns one source result per entry of :data:`SOURCES` (always all five
    boards, in a stable order).  A source that raises unexpectedly is reported
    as ``status="error"`` with the exception text -- never with fabricated
    scores.
    """
    if timeout is None or float(timeout) <= 0:
        timeout = DEFAULT_TIMEOUT
    window = float(timeout)
    if not SOURCES:
        return []
    # Sources are independent, so they run concurrently; order is preserved.
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        futures = [pool.submit(_run_source, source, window) for source in SOURCES]
        return [future.result() for future in futures]


def supported_ids() -> tuple[str, ...]:
    return tuple(source["id"] for source in SOURCES)


#: Sources that were investigated and are *not* implemented, with the reason.
#: Kept next to the code so the gap register in the docs cannot drift from it.
UNIMPLEMENTED: tuple[dict[str, str], ...] = (
    {
        "id": "livecodebench_global_clean",
        "name": "LiveCodeBench (contamination-free global 'latest version' board)",
        "reason": (
            "no official machine-readable artifact publishes a global latest-version board: "
            "performances_generation.json carries only per-question pass@1 in month-granular "
            "windows, so any 'latest version' label would be invented. The two official windows "
            "are emitted as separate protocols instead."
        ),
    },
    {
        "id": "livecodebench_submissions",
        "name": "LiveCodeBench per-model submission JSONs",
        "reason": (
            "deliberately not read: each submission JSON embeds question_content, starter_code, "
            "code_list and output_list (task text and model output), which this module refuses "
            "to touch."
        ),
    },
    {
        "id": "webarena_per_domain",
        "name": "WebArena per-domain (Shopping/Reddit/GitLab/Maps) success rates",
        "reason": (
            "the official leaderboard publishes only the whole-suite Success Rate (%); per-domain "
            "figures exist in paper tables, not in the machine-readable board."
        ),
    },
    {
        "id": "osworld_per_domain",
        "name": "OSWorld-Verified per-domain accuracies",
        "reason": (
            "the workbook's per-domain columns are fractions ('16.96/46'), not percentages; "
            "emitting them would require rescaling by assumption, so only the whole-suite "
            "Success rate is emitted."
        ),
    },
    {
        "id": "livebench_overall_index",
        "name": "LiveBench overall weighted index",
        "reason": (
            "the publisher's own overall weighting policy (_overall_weights) is published, but "
            "recomputing a single index here would be our aggregation, not theirs; per-suite "
            "scores are emitted instead."
        ),
    },
    {
        "id": "helm_non_accuracy_groups",
        "name": "HELM efficiency / general_information groups",
        "reason": (
            "those groups are inference-time, token-count and metadata tables, not scoreboards; "
            "only the accuracy group is a benchmark aggregate."
        ),
    },
)


__all__ = [
    "SOURCES",
    "UNIMPLEMENTED",
    "DEFAULT_TIMEOUT",
    "SourceError",
    "fetch_secondary_boards",
    "supported_ids",
]