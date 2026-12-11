"""Read-only adapters for the **official** Cognition FrontierCode leaderboards.

Purpose
-------
Cognition (the benchmark's own authors) publish FrontierCode results as
first-party leaderboards: one per benchmark version, each loaded by that
version's own page from a static, public JSON document.  This module reads
those documents and normalises every published ``(model, reasoning effort)``
cell into the ``observed score`` contract used by the BHI platform::

    {"benchmark":     <str>,            # board title, e.g. "FrontierCode 2.0"
     "protocol":      <str>,            # e.g. "frontiercode-2.0-cognition-official"
     "model":         <str>,
     "agent":         <str>,            # evaluation harness as disclosed
     "effort":        <str | None>,     # reasoning effort as disclosed
     "configuration": <str | None>,     # only when the source discloses one
     "score":         <float | None>,   # percent, 0..100
     "source_url":    <https url>,
     "locator":       <str>,            # document URL + in-document JSON pointer
     "raw_score":     <number>,         # the upstream ``new_score`` (0..1)
     "metric":        <str>,            # "rubric_score" — the ranked figure
     "score_role":    <str>,            # "published_row" | "effort"
     "multi_model":   <bool>}           # present only when it applies

Extra provenance carried on each record (all optional for consumers):
``source_kind`` (always ``"official"``), ``publisher``, ``benchmark_version``,
``subset``, ``task_count``, ``correct`` (published task pass rate, when the
board publishes one — this is *not* the ranked figure), ``flagged_rate``,
``aggregation``, ``as_of``, ``extras`` (cost / output tokens), and on the ranked
row ``selected_effort`` / ``selected_effort_label``.  ``metric`` names the
published figure explicitly: Cognition's boards rank a **rubric score**
("weighted aggregate of the rubric items", i.e. mergeability), so downstream
code never has to guess whether a number is a rubric score or a pass rate.

What is published, and how it is aggregated
-------------------------------------------
The official leaderboard (`https://cognition.com/frontiercode`) states its own
rule, verbatim in the page bundle:

    "Each row shows the model's best-scoring reasoning effort …
     Score is a weighted aggregate of the rubric items"
    "Flag rate is the fraction of runs flagged for unfair internet use
     (each scored 0)."

So a published row is ``max over the model's evaluated efforts of
new_score`` — not a mean across efforts, and not a single effort picked in
advance.  :func:`fetch` therefore emits, for every model, one record per
published effort (``effort`` says which) *plus* one record for the published
best-effort aggregate, marked ``score_role: "published_row"`` and
``selected_effort``.  Downstream consumers must not average the per-effort
rows: the aggregate is the number the leaderboard actually ranks on.

The official 2.0 page is also checked as a *semantic* witness: its
``ItemList`` structured-data block publishes the top-10 model/score pairs.  If
those disagree with what this module computes from the JSON, the fetch fails
instead of publishing a score nobody printed.

Source selection
----------------
``SOURCES`` lists **first-party** boards only, one entry per independently
refreshable leaderboard.  Nothing here is an aggregator (llm-stats,
benchlm.ai, frontierlog.ai and similar sites re-publish Cognition's numbers;
they are deliberately not used because the official endpoints are reachable).
Artificial Analysis runs its own ``FrontierCode-AA 2.0`` (STIRRUP
implementation) evaluation; that is a *different* board with different numbers
and is not confused with Cognition's native 2.0 results.

Every source carries ``is_current``: exactly one board per benchmark *lineage*
is current, so a caller can iterate all sources without double-counting 1.1
and 2.0 as independent evidence for the same suite.

Safety properties
-----------------
*   **Read-only.**  Unauthenticated ``GET`` of two static JSON documents (plus,
    for 2.0, that version's public page for the witness).  No writes, no cache
    files, no cookies, no credentials.
*   **Aggregate metadata only.**  Only the published leaderboard tables are
    consumed (scores, harness names, effort labels, per-suite task counts).  No
    benchmark task code, repository, patch, exploit or attack instruction is
    requested or parsed.  The schema-driven reader only copies the keys it
    knows about, so unrelated additions to the document are ignored.
*   **Fail loudly.**  Transport errors, HTTP errors, non-JSON bodies and
    unexpected shapes raise :class:`FrontierCodeSourceError`; rows are never
    silently dropped, guessed or re-labelled.  A cell whose score field is
    absent is retained with ``score=None`` and ``score_status="not_reported"``
    rather than assuming a zero.

Endpoints (verified live 2026-12-06)
------------------------------------
=========================================  ==================================
Board                                      Document
=========================================  ==================================
``FrontierCode 2.0``                       ``https://cognition.com/data/frontier-code-2.0/data.json``
                                           (page: ``https://cognition.com/frontiercode``)
``FrontierCode 1.1 Main`` / ``… Extended``  ``https://cognition.com/data/frontier-code-1.1/data.json``
                                           (page: ``https://cognition.com/blog/frontier-code-1.1``)
=========================================  ==================================

``https://cognition.com/data/frontier-code/data.json`` also exists (1.0
methodology, with its since-deprecated ``diamond`` subset).  It is the same
suite scored under the older 1.0 protocol and is intentionally not registered:
its scores are not comparable with the 1.1/2.0 boards.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

__all__ = [
    "Publisher",
    "BenchmarkVersion",
    "SOURCES",
    "DOCUMENT_URLS",
    "FrontierCodeSourceError",
    "fetch",
    "fetch_leaderboard",
    "source_by_id",
    "sources_for_fetch",
    "current_sources",
    "identified",
    "describe",
    "parse_document",
    "parse_item_list",
    "is_multi_model",
]

# --------------------------------------------------------------------------- #
# Published artefacts
# --------------------------------------------------------------------------- #
#: Every leaderboard document is published by Cognition on its own domain.
PUBLISHER = "Cognition (benchmark authors)"

ORIGIN = "https://cognition.com"

#: Live leaderboard page for the current version (redirects to the current
#: benchmark and states, verbatim, that "Results now reflect FrontierCode 2.0,
#: the new 132-task suite. FrontierCode 1.1 and 1.0 rankings remain on their
#: respective posts."
LEADERBOARD_URL = f"{ORIGIN}/frontiercode"

#: The static document each version page loads (observed in the page bundle).
DOCUMENT_URLS = {
    "2.0": f"{ORIGIN}/data/frontier-code-2.0/data.json",
    "1.1": f"{ORIGIN}/data/frontier-code-1.1/data.json",
}

#: Version page that publishes the matching results chart.
PAGE_URLS = {
    "2.0": LEADERBOARD_URL,
    "1.1": f"{ORIGIN}/blog/frontier-code-1.1",
}

#: Published release dates (blog post front matter / post dateline).
RELEASED = {
    "2.0": "2026-10-27",
    "1.1": "2026-07-07",
}

#: Which subsets each version reports, in the order the source lists them.
#: 1.1 switched to the 1.1 methodology and "will be reporting scores on the Main
#: and Extended subsets"; the deprecated ``diamond`` subset is not reported.
VERSION_SUBSETS = {
    "2.0": ("main",),
    "1.1": ("main", "extended"),
}

#: Display suffix for each subset.  ``main`` is the default subset of every
#: version, so its title is the bare version title; other subsets are spelled
#: out ("FrontierCode 1.1 Main", "FrontierCode 1.1 Extended", …).
SUBSET_LABELS = {"main": "", "extended": " Extended", "diamond": " Diamond"}

#: Versions whose non-default subsets are spelled out in the board title.  1.1
#: reports "Main and Extended" side by side, so both are named explicitly;
#: 2.0's only reported subset is its Main set, which *is* the board.
NAMED_SUBSETS = {"1.1": {"main": " Main", "extended": " Extended"}}

#: The published metric each board's headline number is.  Cognition states it
#: in the boards' own glossary: "Score is a weighted aggregate of the rubric
#: items" (a mergeability rubric — correctness, tests, scope, style), so the
#: ranked figure is a rubric-weighted merge score, *not* a plain pass rate.
#: The separate ``correct`` field, when present, is the task pass rate; it is
#: carried alongside but is not the number the leaderboard ranks on.
METRIC = "rubric_score"
METRIC_DETAIL = "weighted aggregate of mergeability rubric items"
#: Secondary published metric carried next to the headline one, where present.
SECONDARY_METRIC = "pass_rate"

#: Benchmark lineage: 1.1 and 2.0 are successive generations of FrontierCode,
#: so they are *not* independent evidence for the same suite.  Exactly one
#: board per lineage is current at a time.
LINEAGE = {
    "2.0": "frontiercode",
    "1.1": "frontiercode",
}
CURRENT_VERSION = "2.0"

BenchmarkVersion = tuple[str, str]  # (version, subset)

USER_AGENT = "BHI-Daily-Platform/1.0 (observed-scores; read-only; +frontiercode)"
DEFAULT_TIMEOUT = 20.0
_ACCEPT_JSON = "application/json"
_ACCEPT_HTML = "text/html"
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024
MAX_PAGE_BYTES = 8 * 1024 * 1024


class FrontierCodeSourceError(RuntimeError):
    """Raised when an official FrontierCode source is unreachable or malformed.

    Callers must treat this as "no data", never as "no scores".
    """


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
def _http_get(
    url: str,
    *,
    accept: str = _ACCEPT_JSON,
    max_bytes: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    opener: Callable[..., Any] | None = None,
) -> bytes:
    """``GET`` ``url`` and return the raw body, or raise.

    Only public, unauthenticated reads are performed.  ``opener`` is injectable
    for tests and defaults to :func:`urllib.request.urlopen`.
    """
    limit = MAX_DOCUMENT_BYTES if max_bytes is None else max_bytes
    request = urllib.request.Request(  # noqa: S310 - fixed https host
        url,
        headers={"User-Agent": USER_AGENT, "Accept": accept},
        method="GET",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=timeout) as response:  # noqa: S310
            # Read one byte past the cap so an oversized body is detectable
            # even when the transport ignores the requested length.
            raw = response.read(limit + 1)
            status = getattr(response, "status", None)
            if status is None:
                status = getattr(response, "code", None)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:  # noqa: BLE001 - best-effort diagnostics only
            pass
        raise FrontierCodeSourceError(
            f"FrontierCode source returned HTTP {exc.code} for {url}"
            + (f": {detail}" if detail else "")
        ) from exc
    except urllib.error.URLError as exc:
        raise FrontierCodeSourceError(
            f"FrontierCode source unreachable ({url}): {exc.reason}"
        ) from exc
    except (TimeoutError, OSError) as exc:
        raise FrontierCodeSourceError(
            f"FrontierCode source request failed ({url}): {exc}"
        ) from exc

    if status is not None and not 200 <= int(status) < 300:
        raise FrontierCodeSourceError(f"FrontierCode source returned HTTP {status} for {url}")
    if len(raw) > limit:
        raise FrontierCodeSourceError(
            f"FrontierCode source document at {url} exceeds {limit} bytes; refusing to parse"
        )
    return raw


def _http_get_json(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    opener: Callable[..., Any] | None = None,
) -> Any:
    raw = _http_get(url, accept=_ACCEPT_JSON, timeout=timeout, opener=opener)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FrontierCodeSourceError(f"FrontierCode document is not UTF-8 ({url}): {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise FrontierCodeSourceError(
            f"FrontierCode document at {url} is not valid JSON: {exc}"
        ) from exc


def _http_get_text(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    opener: Callable[..., Any] | None = None,
) -> str:
    raw = _http_get(
        url, accept=_ACCEPT_HTML, max_bytes=MAX_PAGE_BYTES, timeout=timeout, opener=opener
    )
    return raw.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# Shape helpers — every deviation raises instead of being papered over
# --------------------------------------------------------------------------- #
def _require_mapping(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} is {type(value).__name__}, expected object"
        )
    return value


def _require_list(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} is {type(value).__name__}, expected array"
        )
    return value


def _clean_text(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text
    return None


def _rate(value: Any, what: str) -> float:
    """Coerce a published rate (0..1) to a finite float."""
    if isinstance(value, bool) or value is None:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} is {value!r}, expected a number"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} is {value!r}, expected a number"
        ) from exc
    if not math.isfinite(number):
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} is non-finite ({value!r})"
        )
    if number < 0.0 or number > 1.0:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} out of range 0..1 ({value!r})"
        )
    return number


def _optional_rate(value: Any, what: str) -> float | None:
    return None if value is None else _rate(value, what)


def _optional_count(value: Any, what: str) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} is {value!r}, expected a non-negative number"
        )
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} is not a non-negative number ({value!r})"
        )
    return value


# --------------------------------------------------------------------------- #
# Schema-driven document reader
# --------------------------------------------------------------------------- #
#: Keys copied from one published cell.  Anything else in the document is
#: ignored: this adapter reads leaderboard *metadata*, not evaluation payloads.
_CELL_RATE_KEYS = ("correct", "new_score", "score_preflag", "flagged_rate", "shortcut_rate_1_0")
_CELL_COUNT_KEYS = ("tokens", "cost", "duration_min", "tool_calls", "ote", "steps")


def _read_versions(document: Any, version: str, what: str) -> dict[str, Any]:
    """Return the per-version block of a published document.

    The 2.0 document is flat (``{models, harness, efforts, subsets, data, …}``);
    the 1.1 document nests one such block per version under ``"v1_1"``.  A
    document that mixes both shapes is ambiguous about which numbers belong to
    this version, so it is refused instead of guessed at.
    """
    root = _require_mapping(document, what)
    nested_key = f"v{version.replace('.', '_')}"
    blocks = {key: value for key, value in root.items() if re.fullmatch(r"v\d+_\d+", key)}
    flat = "data" in root and "models" in root

    if flat and blocks:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} mixes version blocks "
            f"{sorted(blocks)!r} with flat board fields; refusing to guess which "
            f"numbers belong to {version}"
        )
    if flat:
        return root
    if nested_key not in blocks:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} has no version block "
            f"{nested_key!r} (keys: {sorted(root)!r})"
        )
    if len(blocks) > 1:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {what} publishes several version blocks "
            f"{sorted(blocks)!r}; a board must name exactly one"
        )
    return _require_mapping(blocks[nested_key], f"{what}.{nested_key}")


def _read_boards(
    document: Any, version: str, subset: str, what: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalise every published cell of one (version, subset) board."""
    block = _read_versions(document, version, what)
    base = what

    models = _require_list(block.get("models"), f"{base}.models")
    subsets = _require_mapping(block.get("subsets"), f"{base}.subsets")
    harness = _require_mapping(block.get("harness"), f"{base}.harness")
    efforts_by_model = _require_mapping(block.get("efforts"), f"{base}.efforts")
    data = _require_mapping(block.get("data"), f"{base}.data")

    if subset not in subsets:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {base}.subsets has no {subset!r} "
            f"(has {sorted(subsets)!r})"
        )
    task_count = _optional_count(subsets[subset], f"{base}.subsets.{subset}")
    if isinstance(task_count, float) and task_count.is_integer():
        task_count = int(task_count)
    if not isinstance(task_count, int) or task_count <= 0:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: {base}.subsets.{subset} is {subsets[subset]!r}, "
            "expected a positive task count"
        )

    if not models:
        raise FrontierCodeSourceError(f"unexpected FrontierCode payload: {base}.models is empty")

    rows: list[dict[str, Any]] = []
    seen_models: set[str] = set()
    for index, raw_model in enumerate(models):
        model = _clean_text(raw_model)
        if model is None:
            raise FrontierCodeSourceError(
                f"unexpected FrontierCode payload: {base}.models[{index}] is {raw_model!r}"
            )
        if model in seen_models:
            raise FrontierCodeSourceError(
                f"unexpected FrontierCode payload: duplicate model {model!r} in {base}.models"
            )
        seen_models.add(model)
        if model not in data:
            raise FrontierCodeSourceError(
                f"unexpected FrontierCode payload: {base}.data has no entry for model {model!r}"
            )

        agent = _clean_text(harness.get(model)) or "unknown"
        declared = _require_list(efforts_by_model.get(model, []), f"{base}.efforts[{model!r}]")
        cells = _require_mapping(data.get(model), f"{base}.data[{model!r}]")

        for effort in cells:
            if effort not in declared:
                raise FrontierCodeSourceError(
                    f"unexpected FrontierCode payload: {base}.data[{model!r}] has effort "
                    f"{effort!r} that {base}.efforts[{model!r}] does not list"
                )
            subsets_for_effort = _require_mapping(
                cells[effort], f"{base}.data[{model!r}][{effort!r}]"
            )
            cell = _require_mapping(
                subsets_for_effort.get(subset),
                f"{base}.data[{model!r}][{effort!r}][{subset!r}]",
            )
            pointer = f"/data/{model}/{effort}/{subset}"
            rows.append(
                _normalise_cell(model, agent, str(effort), cell, task_count, pointer)
            )

    if not rows:
        raise FrontierCodeSourceError(
            f"unexpected FrontierCode payload: no {subset!r} cells published in {base}"
        )
    return rows, {"task_count": task_count, "subset_count": len(subsets)}


def _normalise_cell(
    model: str,
    agent: str,
    effort: str,
    cell: dict[str, Any],
    task_count: int,
    pointer: str,
) -> dict[str, Any]:
    """Turn one published ``(model, effort, subset)`` cell into a row."""
    raw_score = _optional_rate(cell.get("new_score"), f"{pointer}/new_score")
    correct = _optional_rate(cell.get("correct"), f"{pointer}/correct")
    flagged_rate = _optional_rate(cell.get("flagged_rate"), f"{pointer}/flagged_rate")

    extra: dict[str, Any] = {}
    for key in _CELL_RATE_KEYS:
        if key not in ("new_score", "correct", "flagged_rate") and cell.get(key) is not None:
            extra[key] = _rate(cell[key], f"{pointer}/{key}")
    for key in _CELL_COUNT_KEYS:
        if cell.get(key) is not None:
            extra[key] = _optional_count(cell[key], f"{pointer}/{key}")

    return {
        "model": model,
        "agent": agent,
        "effort": None if effort in ("", "na", "none") else effort,
        "effort_label": effort,
        "score": None if raw_score is None else raw_score * 100.0,
        "raw_score": raw_score,
        "correct": correct,
        "flagged_rate": flagged_rate,
        "task_count": task_count,
        "locator_cell": pointer,
        "extras": extra,
    }


# --------------------------------------------------------------------------- #
# The board's own aggregation rule
# --------------------------------------------------------------------------- #
#: Published verbatim by the leaderboard UI bundle: "Each row shows the model's
#: best-scoring reasoning effort … Score is a weighted aggregate of the rubric
#: items".  Best = highest ``new_score`` across the model's evaluated efforts.
AGGREGATION = "best_effort"


def _best_effort(cells: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The cell the leaderboard would show for one model (max ``new_score``).

    Ties keep the earlier declared effort, matching a stable ``sort`` scan.
    Cells without a published score are not candidates.  ``None`` when the
    model has no reported score at all.
    """
    best: dict[str, Any] | None = None
    for cell in cells:
        if cell["raw_score"] is None:
            continue
        if best is None or cell["raw_score"] > best["raw_score"]:
            best = cell
    return best


# --------------------------------------------------------------------------- #
# Semantic witness: the page's published ItemList for the current board
# --------------------------------------------------------------------------- #
_ITEM_LIST_PATTERN = re.compile(
    r'\{"@context":"https://schema\.org","@type":"ItemList","name":"([^"]+)"'
    r'.*?"itemListElement":\[(.*?)\]\}',
    re.S,
)
_ITEM_PATTERN = re.compile(
    r'"position":(\d+),"name":"([^"]+)","description":"Score ([0-9.]+)%"'
)


def parse_item_list(page_html: str, *, board_title: str) -> list[tuple[str, float]]:
    """Read the ``(model, score)`` pairs the version page publishes about itself.

    The page embeds one ``application/ld+json`` ``ItemList`` naming its board
    and describing each published row as ``"Score <x>%"``.  Returns an empty
    list when no ``ItemList`` for exactly ``board_title`` is present (in which
    case the caller cannot cross-check and must not treat it as a failure).
    """
    if not isinstance(page_html, str):
        raise FrontierCodeSourceError("page witness expects HTML text")
    # The page titles its structured data "<board> Leaderboard"; compare on the
    # board name so a suffix change cannot silently disable the witness.
    wanted = board_title.strip().casefold()
    for match in _ITEM_LIST_PATTERN.finditer(page_html):
        name = match.group(1).strip().casefold()
        if name not in (wanted, f"{wanted} leaderboard"):
            continue
        items = [
            (name.strip(), float(score))
            for _position, name, score in _ITEM_PATTERN.findall(match.group(2))
        ]
        if items:
            return items
    return []


def _verify_against_item_list(
    best_by_model: dict[str, dict[str, Any]],
    published: list[tuple[str, float]],
    board_title: str,
) -> None:
    """Fail if the page's own top-N names/values differ from the computed ones."""
    for model, published_score in published:
        best = best_by_model.get(model)
        if best is None:
            raise FrontierCodeSourceError(
                f"{board_title}: page publishes a score for {model!r}, which the "
                "leaderboard document does not report"
            )
        computed = best["score"]
        # The page prints one decimal; allow only that rounding.
        if abs(computed - published_score) > 0.051:
            raise FrontierCodeSourceError(
                f"{board_title}: page publishes {model!r} at {published_score}%, but the "
                f"document's best-effort value is {computed:.2f}%; refusing to publish a "
                "score that disagrees with the board's own page"
            )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
_PROTOCOL = {
    (version, subset): f"frontiercode-{version}-{subset}-cognition-official"
    for version, subsets in VERSION_SUBSETS.items()
    for subset in subsets
}


def _board_title(version: str, subset: str) -> str:
    named = NAMED_SUBSETS.get(version, {})
    suffix = named.get(subset, SUBSET_LABELS.get(subset, f" {subset}"))
    return f"FrontierCode {version}{suffix}"


def _record(
    source: dict[str, Any],
    version: str,
    subset: str,
    cell: dict[str, Any],
    *,
    score_role: str,
    as_of: str,
    selected_effort: str | None = None,
) -> dict[str, Any]:
    """One observed-score record for a published cell or a published row."""
    record: dict[str, Any] = {
        "benchmark": _board_title(version, subset),
        "protocol": _PROTOCOL[(version, subset)],
        "model": cell["model"],
        "agent": cell["agent"],
        "effort": cell["effort"],
        "configuration": None,
        "score": cell["score"],
        "source_url": DOCUMENT_URLS[version],
        "locator": f"{DOCUMENT_URLS[version]}#{cell['locator_cell']}",
        "raw_score": cell["raw_score"],
        "raw_score_unit": "fraction",
        "score_unit": "percent",
        "metric": METRIC,
        "metric_detail": METRIC_DETAIL,
        "source_kind": "official",
        "publisher": PUBLISHER,
        "benchmark_version": version,
        "subset": subset,
        "score_role": score_role,
        "aggregation": AGGREGATION if score_role == "published_row" else "single_effort",
        "task_count": cell["task_count"],
        "correct": cell["correct"],
        "as_of": as_of,
    }
    if cell["flagged_rate"] is not None:
        record["flagged_rate"] = cell["flagged_rate"]
    if score_role == "published_row":
        # Always present on the ranked row, even when the publication labels the
        # run "na"/no effort: ``None`` then means "the board names no effort".
        record["selected_effort"] = selected_effort
        record["selected_effort_label"] = cell["effort_label"]
    if cell["extras"]:
        record["extras"] = dict(cell["extras"])
    return record


# --------------------------------------------------------------------------- #
# Rows that are not a single base model
# --------------------------------------------------------------------------- #
#: Every entry currently published on the 2.0 and 1.1 boards is one model behind
#: one harness, so no row is flagged ``multi_model`` today.  This list is the
#: explicit place to record a future entry that names a routing/ensemble system
#: instead of one model (the same discipline as ``observed_harbor``): such a row
#: is kept — the source really published it — but flagged so it is never folded
#: into a per-model series.  Blank entries are ignored.
MULTI_MODEL_ENTRIES: tuple[str, ...] = ()

#: Labels that unmistakably name more than one model ("A + B", "A / B", "A vs B",
#: …).  A published entry matching one of these is flagged automatically.
_COMPOSITE_MARKERS = (" + ", " & ", " vs ", " vs. ", " VS ", " or ", "/", ";", " and ")


def is_multi_model(model: str) -> bool:
    """True when a published entry cannot be attributed to a single base model."""
    label = model.strip()
    if label.casefold() in {entry.strip().casefold() for entry in MULTI_MODEL_ENTRIES if entry.strip()}:
        return True
    return any(marker in label for marker in _COMPOSITE_MARKERS)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _build_board(
    source: dict[str, Any],
    document: Any,
    version: str,
    subset: str,
    *,
    as_of: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cells, board_meta = _read_boards(
        document, version, subset, f"{version} leaderboard document"
    )

    by_model: dict[str, list[dict[str, Any]]] = {}
    for cell in cells:
        by_model.setdefault(cell["model"], []).append(cell)

    best_by_model: dict[str, dict[str, Any]] = {}
    for model, model_cells in by_model.items():
        best = _best_effort(model_cells)
        if best is not None:
            best_by_model[model] = best

    # Emit in the order the board ranks (published row first), then that model's
    # per-effort cells; models without any reported score keep document order
    # at the end so nothing published is dropped.
    ranked = sorted(
        best_by_model.items(), key=lambda item: (-item[1]["raw_score"], item[0])
    )
    unscored = [model for model in by_model if model not in best_by_model]

    records: list[dict[str, Any]] = []

    def emit(model: str, cell: dict[str, Any], role: str) -> dict[str, Any]:
        record = _record(source, version, subset, cell, score_role=role, as_of=as_of,
                         selected_effort=cell["effort"] if role == "published_row" else None)
        records.append(record)
        return record

    for model, best in ranked:
        emit(model, best, "published_row")
        for cell in by_model[model]:
            emit(model, cell, "effort")
    for model in unscored:
        for cell in by_model[model]:
            emit(model, cell, "effort")

    for record in records:
        if is_multi_model(record["model"]):
            record["multi_model"] = True

    meta = {
        **board_meta,
        "model_count": len(by_model),
        "row_count": len(records),
        "unscored_models": sorted(set(by_model) - set(best_by_model)),
        "top": [{"model": model, "score": cell["score"]} for model, cell in ranked[:10]],
    }
    return records, meta


def fetch_leaderboard(
    source: dict[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch one board and return its records plus provenance for auditing.

    Returns::

        {"id": ..., "benchmark": ..., "protocol": ..., "source_url": ...,
         "as_of": ..., "row_count": int, "model_count": int,
         "unscored_models": [...], "task_count": int, "rows": [record, ...]}

    Raises :class:`FrontierCodeSourceError` on any transport or shape problem,
    or when the board's own page contradicts the parsed document.
    """
    version = source["benchmark_version"]
    subset = source["subset"]
    document = _http_get_json(source["url"], timeout=timeout, opener=opener)
    as_of = datetime.now(timezone.utc).isoformat(timespec="seconds")

    records, meta = _build_board(source, document, version, subset, as_of=as_of)

    if source.get("page_url"):
        page_html = _http_get_text(source["page_url"], timeout=timeout, opener=opener)
        published = parse_item_list(page_html, board_title=_board_title(version, subset))
        if published:
            best_by_model = {
                record["model"]: record
                for record in records
                if record["score_role"] == "published_row"
            }
            _verify_against_item_list(
                best_by_model, published, _board_title(version, subset)
            )
            meta["page_witness"] = {"checked": len(published)}

    return {
        "id": source["id"],
        "benchmark": _board_title(version, subset),
        "protocol": _PROTOCOL[(version, subset)],
        "benchmark_version": version,
        "subset": subset,
        "publisher": PUBLISHER,
        "source_kind": "official",
        "source_url": source["url"],
        "page_url": source.get("page_url"),
        "as_of": as_of,
        **meta,
        "rows": records,
    }


def _make_fetch(version: str, subset: str) -> Callable[..., list[dict[str, Any]]]:
    """Build the ``fetch`` callable a ``SOURCES`` entry exposes."""

    def fetch_subset(
        *,
        url: str | None = None,
        page_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        opener: Callable[..., Any] | None = None,
    ) -> list[dict[str, Any]]:
        source = {
            "id": _PROTOCOL[(version, subset)],
            "url": url or DOCUMENT_URLS[version],
            "page_url": PAGE_URLS[version] if page_url is None else page_url,
            "benchmark_version": version,
            "subset": subset,
        }
        return fetch(source, timeout=timeout, opener=opener)

    fetch_subset.__name__ = f"fetch_{version.replace('.', '_')}_{subset}"
    fetch_subset.__qualname__ = fetch_subset.__name__
    fetch_subset.__doc__ = (
        f"Observed {_board_title(version, subset)} scores.\n\n"
        "Returns one record per published effort cell plus one "
        "``score_role='published_row'`` record per model holding the score the "
        "official leaderboard ranks on (best-scoring effort).  Raises "
        ":class:`FrontierCodeSourceError` instead of returning partial data."
    )
    return fetch_subset


def _make_source(version: str, subset: str) -> dict[str, Any]:
    return {
        "id": _PROTOCOL[(version, subset)],
        "benchmark": _board_title(version, subset),
        "protocol": _PROTOCOL[(version, subset)],
        "url": DOCUMENT_URLS[version],
        "page_url": PAGE_URLS[version],
        "publisher": PUBLISHER,
        "source_kind": "official",
        "benchmark_version": version,
        "subset": subset,
        "lineage": LINEAGE[version],
        "is_current": version == CURRENT_VERSION,
        "released": RELEASED[version],
        "aggregation": AGGREGATION,
        "metric": METRIC,
        "fetch": _make_fetch(version, subset),
    }


#: One entry per independently refreshable official leaderboard.  ``fetch()`` on
#: an entry takes no arguments and raises :class:`FrontierCodeSourceError` on
#: upstream failure.  ``is_current`` marks the one board per lineage that the
#: publisher presents as current.
SOURCES: tuple[dict[str, Any], ...] = tuple(
    _make_source(version, subset)
    for version, subsets in VERSION_SUBSETS.items()
    for subset in subsets
)


def source_by_id(source_id: str) -> dict[str, Any]:
    """Look up a :data:`SOURCES` entry by its stable ``id``."""
    for source in SOURCES:
        if source["id"] == source_id:
            return source
    raise KeyError(f"unknown FrontierCode source {source_id!r}")


def current_sources() -> tuple[dict[str, Any], ...]:
    """Sources the publisher currently presents as the live board(s)."""
    return tuple(source for source in SOURCES if source["is_current"])


def sources_for_fetch(pairs: Iterable[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Planned ``(source, benchmark, protocol)`` triples for a refresh.

    Defaults to :func:`current_sources`, i.e. the current board of each lineage
    only — historical versions stay in :data:`SOURCES` for opt-in refresh but
    are never mixed into the same snapshot as their successor.
    """
    if pairs is None:
        return [
            {"id": s["id"], "benchmark": s["benchmark"], "protocol": s["protocol"]}
            for s in current_sources()
        ]
    return [
        {"id": s["id"], "benchmark": s["benchmark"], "protocol": s["protocol"]} for s in pairs
    ]


def fetch(
    source: dict[str, Any] | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    opener: Callable[..., Any] | None = None,
    page_url: str | None = None,
) -> list[dict[str, Any]]:
    """Adapter entry point: observed FrontierCode scores for ``source``.

    ``source`` is a :data:`SOURCES` entry (default: the single current board).
    Each record carries ``benchmark``, ``protocol``, ``model``, ``agent``,
    ``effort``, ``configuration``, ``score`` (percent), ``source_url``,
    ``locator`` and ``raw_score`` (the upstream fraction), plus provenance
    fields.  ``multi_model`` appears only when a row cannot be attributed to one
    base model.

    Raises :class:`FrontierCodeSourceError` on upstream failures or unexpected
    shape — never returns a silently truncated board.
    """
    if source is None:
        current = current_sources()
        if len(current) != 1:
            raise FrontierCodeSourceError(
                f"ambiguous default source: {len(current)} current boards; pass a SOURCES entry"
            )
        source = current[0]
    if page_url is not None:
        source = {**source, "page_url": page_url}
    return fetch_leaderboard(source, timeout=timeout, opener=opener)["rows"]


def identified(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter a :func:`fetch` result down to scorer-usable rows.

    Keeps the *published* row for each model (the number the leaderboard ranks
    on), dropping per-effort cells so scores are never double counted, and drops
    any row with no usable score or an ambiguous ``multi_model`` entry.
    """
    return [
        record
        for record in records
        if record.get("score_role", "published_row") == "published_row"
        and record.get("score") is not None
        and not record.get("multi_model")
    ]


def describe() -> dict[str, Any]:
    """Static description of the configured sources, for auditing."""
    return {
        "publisher": PUBLISHER,
        "leaderboard_url": LEADERBOARD_URL,
        "current_version": CURRENT_VERSION,
        "aggregation": AGGREGATION,
        "configured_sources": len(SOURCES),
        "sources": [
            {key: value for key, value in source.items() if key != "fetch"} for source in SOURCES
        ],
    }


# --------------------------------------------------------------------------- #
# Offline parsing of a captured document
# --------------------------------------------------------------------------- #
def parse_document(
    path: str | Path,
    *,
    source: dict[str, Any] | None = None,
    as_of: str | None = None,
) -> list[dict[str, Any]]:
    """Normalise a previously captured leaderboard document (no network).

    Useful for auditing an archived snapshot and for tests.  ``source`` defaults
    to the current board, which must match the document's own version.
    """
    source = source or current_sources()[0]
    version = source["benchmark_version"]
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    records, _meta = _build_board(
        source,
        document,
        version,
        source["subset"],
        as_of=as_of or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return records


def _smoke() -> int:  # pragma: no cover - manual check
    for source in SOURCES:
        try:
            rows = source["fetch"]()
        except FrontierCodeSourceError as error:
            print(f"{source['id']}: unavailable ({error})")
            continue
        usable = identified(rows)
        print(f"{source['id']}: {len(usable)} published rows / {len(rows)} records")
        for record in usable[:3]:
            print(
                f"  {record['score']:>6.2f}%  {record['model']:<24} via {record['agent']:<14}"
                f" best effort={record['selected_effort']}"
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_smoke())
