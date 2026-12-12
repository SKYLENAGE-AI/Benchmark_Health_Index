"""Artificial Analysis Coding Agent Index: one publisher, one protocol, three boards.

Why this module exists
----------------------
The other observers in this package each read *one* benchmark from *its own*
publisher.  They therefore cannot prove that two scores came from the same
evaluation protocol, because there is no such protocol to point at: Terminal-Bench
is scored by Harbor, FrontierCode by Cognition, DeepSWE by Datacurve, and each
publisher runs its own harness, cohort and release cadence.

Artificial Analysis (AA) publishes the **Coding Agent Index**, a composite that
bundles three distinct benchmark families evaluated *by AA itself*:

======================  ===========================  ======================
benchmark               family / field               tasks (attempts each)
======================  ===========================  ======================
``FrontierCode-AA 2.0`` software engineering (patches)   132 (3 per task)
``Terminal-Bench 4.1``  agentic terminal use              66 (3 per task)
``SWE-Atlas-QnA-AA``    repository Q&A                    124 (3 per task)
======================  ===========================  ======================

The index score is the equal-weight (1/3, 1/3, 1/3) mean of the three
component scores, and AA publishes **all three component scores side by side on
the same page for the same row**, where a row is one ``(model, agent, effort)``
configuration.  That makes a genuine same-configuration, cross-family cohort
publicly observable, which is exactly what the per-publisher observers cannot
offer.  This module exposes that cohort; it does not merge anything into BHI.

What is *not* claimed
---------------------
*   **AA's implementation is not the benchmark owners' native board.**  AA says so
    itself: ``FrontierCode-AA 2.0`` is "our implementation of Cognition's
    FrontierCode 2.0" using "the same 132 tasks, tests, rubrics and integrity
    checks"; ``SWE-Atlas-QnA-AA`` is "Scale AI's SWE-Atlas-QnA with our
    adjustments to its grading"; ``Terminal-Bench 4.1`` re-scores with updated
    verifiers.  AA numbers are therefore **not** interchangeable with the
    native ``FrontierCode 2.0`` numbers read by :mod:`observed_frontiercode`,
    nor with Harbor's 4.1 board read by :mod:`observed_harbor`.  Every board ID
    here is prefixed ``aa-coding-agent-index`` and stays a separate board; no
    score is ever reconciled with a native board.
*   **The index page is not a BHI input.**  A published composite is a
    third-party aggregation with its own weighting, and AA states that Index
    versions are not directly comparable across reshuffles.  Nothing here
    assumes the published index *is* BHI, and no ``bhi`` field is produced.
*   **No task content.**  Only aggregate per-row scores, component weights,
    attempt counts, versions and grading metadata are read.  No benchmark task,
    test, patch, answer, rubric text or exploit/attack instruction is requested,
    parsed or retained.  The parser copies only allowlisted keys, so unrelated
    additions to the document are ignored rather than read.
*   **Registry coverage is not the same as version freshness.**  The index's
    membership must stay the v2.1 trio.  If AA adds, drops or swaps a component,
    :func:`parse_payload` raises instead of publishing a cohort whose members
    are not comparable.

Published artefacts (verified live 2026-12-07)
----------------------------------------------
The data is not behind a JSON API; it is rendered server-side into the page and
arrives inside the Next.js React Server Components stream
(``self.__next_f.push([1, "<json-escaped chunk>"])``).  Two arrays carry it:

*   ``"rows":[...]`` -- the eight rows AA highlights on top of the page.
*   ``"benchmarkRows":[...]`` -- the full ranked table.  AA deduplicates shared
    objects, so this array holds object literals **plus** reference strings of
    the form ``"$69:props:children:props:rows:0"`` that point back at
    ``rows[0]``.  Both must be resolved to recover every configuration.

At verification time the page published **69 configurations across 20 agents**,
each with 3/3 components, component weight ``0.3333``, and
``indexScore == mean(component rewards)`` to ``4.4e-16``.

Safety properties
-----------------
*   **Read-only.**  A single unauthenticated ``GET`` of one public HTML page.
    No writes, no cache files, no cookies, no credentials, no API keys.
*   **Single origin.**  :func:`fetch` refuses any URL outside
    :data:`ORIGIN <artificialanalysis.ai>`, and no non-public API is contacted.
*   **Fail loudly.**  Transport errors, HTTP errors, a missing payload, a
    changed component set or a broken index identity raise
    :class:`AACohortSourceError`.  A configuration with an unreadable component
    score is retained with ``score=None``/``score_status="not_reported"`` rather
    than guessed, and never silently dropped.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Iterable

__all__ = [
    "SOURCES",
    "PUBLIC_PAGE_URL",
    "METHODOLOGY_URL",
    "ORIGIN",
    "INDEX_ID",
    "INDEX_NAME",
    "COMPONENTS",
    "COMPONENT_TASK_COUNTS",
    "TOTAL_TASKS",
    "ATTEMPTS_PER_TASK",
    "AACohortSourceError",
    "fetch",
    "parse_payload",
    "resolve_rows",
    "source_by_id",
    "describe",
]

# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #

#: The only origin this adapter may contact.  Public, unauthenticated, no API.
ORIGIN = "https://artificialanalysis.ai"

#: Public page carrying the Coding Agent Index and every component score.
PUBLIC_PAGE_URL = f"{ORIGIN}/agents/coding-agents"

#: Public methodology page: component list, equal weighting, attempt policy and
#: version history.  Cited in each record's ``protocol_doc`` so the claim that
#: three components were aggregated under one protocol is auditable.
METHODOLOGY_URL = f"{ORIGIN}/methodology/coding-agents-benchmarking"

PUBLISHER = "Artificial Analysis"

#: Index identity as AA states it on the page and in the methodology.
INDEX_ID = "aa-coding-agent-index"
INDEX_NAME = "Artificial Analysis Coding Agent Index"
INDEX_VERSION = "v2.1"

#: Component index names as they appear in each row's ``evals[].datasetIndexName``,
#: mapped to the benchmark family's public name and the board this module exposes.
COMPONENTS: dict[str, dict[str, Any]] = {
    "frontiercode-v2.0": {
        "benchmark": "FrontierCode-AA 2.0",
        "protocol": "aa-coding-agent-index-v2.1-frontiercode-aa-2.0",
        "tasks": 132,
        "field": "Software engineering",
        "metric": "mean rubric score (0 if a blocking check fails, else 70-100)",
        "scoring_unit": "mean reward over 3 attempts per task, as a fraction of 1",
    },
    "terminal-bench-v4": {
        "benchmark": "Terminal-Bench 4.1 (AA)",
        "protocol": "aa-coding-agent-index-v2.1-terminal-bench-4.1",
        "tasks": 66,
        "field": "Agentic terminal use",
        "metric": "test suite pass/fail, pass@1",
        "scoring_unit": "pass@1 over 3 attempts per task, as a fraction of 1",
    },
    "swe-atlas-qna": {
        "benchmark": "SWE-Atlas-QnA-AA",
        "protocol": "aa-coding-agent-index-v2.1-swe-atlas-qna-aa",
        "tasks": 124,
        "field": "Repository Q&A",
        "metric": "Scale AI Task Resolve Rate, pass@1",
        "scoring_unit": "pass@1 over 3 attempts per task, as a fraction of 1",
    },
}

#: Task counts published by AA for the v2.1 trio.  Kept as a set so a silent
#: reshuffle of the index membership is detected instead of published.
COMPONENT_TASK_COUNTS = {name: spec["tasks"] for name, spec in COMPONENTS.items()}
TOTAL_TASKS = sum(COMPONENT_TASK_COUNTS.values())
ATTEMPTS_PER_TASK = 3

#: AA's equal weighting for the v2.1 index (3 components, 1/3 each).
EXPECTED_WEIGHT = 1 / 3
_WEIGHT_TOLERANCE = 1e-9
#: Tolerance for ``indexScore == mean(component scores)``.
_INDEX_TOLERANCE = 1e-9

DEFAULT_TIMEOUT = 25.0
_MAX_PAGE_BYTES = 4 * 1024 * 1024
_USER_AGENT = "bhi-observed/1.0 (+aggregate score adapter; read-only)"

#: Matches AA's RSC streaming chunks: ``self.__next_f.push([1,"<escaped>"])``.
_RSC_CHUNK = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
#: An RSC cross-reference to an already-serialised object, e.g.
#: ``"$69:props:children:props:rows:3"``.
_RSC_REFERENCE = re.compile(r"^\$\d+:")


class AACohortSourceError(RuntimeError):
    """Raised when the AA Coding Agent Index cannot be read as published."""


# --------------------------------------------------------------------------- #
# RSC payload extraction
# --------------------------------------------------------------------------- #
def _rsc_stream(html: str) -> str:
    """Join the page's Next.js RSC chunks into one logical payload string."""
    chunks = _RSC_CHUNK.findall(html)
    if not chunks:
        raise AACohortSourceError(
            "no RSC stream found in the page; the page layout changed or the response was not HTML"
        )
    try:
        return "".join(json.loads(chunk) for chunk in chunks)
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise AACohortSourceError(f"malformed RSC chunk: {exc}") from exc


def _array_value(stream: str, key: str) -> list[Any]:
    """Return the JSON array stored under ``"<key>":`` in the RSC payload."""
    match = re.search(r'"%s":\[' % re.escape(key), stream)
    if match is None:
        raise AACohortSourceError(f"payload has no {key!r} array")
    start = stream.index("[", match.start())
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(stream)):
        char = stream[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(stream[start:index + 1])
                except json.JSONDecodeError as exc:
                    raise AACohortSourceError(f"{key!r} array is not valid JSON: {exc}") from exc
                if not isinstance(value, list):
                    raise AACohortSourceError(f"{key!r} is not an array")
                return value
    raise AACohortSourceError(f"{key!r} array is unterminated")


def resolve_rows(payload: str) -> list[dict[str, Any]]:
    """Return one full object per published configuration.

    AA deduplicates the ranked table: ``benchmarkRows`` mixes object literals
    with reference strings pointing at ``rows[i]``.  References are resolved
    here, and their targets are canonicalised to the same key order as inline
    rows so callers never see a shape difference.
    """
    highlighted = _array_value(payload, "rows")
    ranked = _array_value(payload, "benchmarkRows")

    resolved: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in ranked:
        if isinstance(entry, dict):
            row = entry
        elif isinstance(entry, str) and _RSC_REFERENCE.match(entry):
            # "$69:props:children:props:rows:3" -> rows[3]
            try:
                target = int(entry.rsplit(":", 1)[1])
                row = highlighted[target]
            except (ValueError, IndexError) as exc:
                raise AACohortSourceError(
                    f"row reference {entry!r} does not resolve against the highlighted rows"
                ) from exc
            if not isinstance(row, dict):
                raise AACohortSourceError(f"row reference {entry!r} does not point at an object")
        else:
            raise AACohortSourceError(f"unexpected entry in ranked table: {entry!r}")
        identity = row.get("id")
        if not isinstance(identity, str) or not identity:
            raise AACohortSourceError("a ranked row has no 'id'")
        if identity in seen:
            raise AACohortSourceError(f"duplicate configuration id {identity!r}")
        seen.add(identity)
        resolved.append(row)
    if not resolved:
        raise AACohortSourceError("ranked table resolved to zero configurations")
    return resolved


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _text(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _fraction(value: Any) -> float | None:
    """Accept AA's 0..1 reward fraction; reject anything else rather than guess."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):  # NaN / inf
        return None
    if not 0.0 <= number <= 1.0:
        return None
    return number


def _percent(fraction: float | None) -> float | None:
    """Convert a 0..1 reward fraction to the 0..100 percent ``observed.py`` uses."""
    return None if fraction is None else round(fraction * 100.0, 10)


def _effort(row: dict[str, Any]) -> tuple[str, str]:
    """Return ``(effort_slug, model_name)``.

    ``model`` is normally an object; for a few rows AA serialises it as ``null``
    even though ``display.model`` still carries the label.  Read the label from
    ``display`` and the effort slug from ``model.effort``, falling back to the
    label's parenthesised suffix.
    """
    display = row.get("display") if isinstance(row.get("display"), dict) else {}
    model_name = _text(display.get("model"))
    model = row.get("model") if isinstance(row.get("model"), dict) else {}
    effort = model.get("effort") if isinstance(model.get("effort"), dict) else {}
    slug = _text(effort.get("slug")).casefold()
    if not slug:
        # e.g. "Claude Code - Qwen3.8 Max" -> "Max"; "Pi - GPT-6 Luna (Max)" -> "Max"
        match = re.search(r"\(([^()]+)\)\s*$", model_name)
        if match:
            slug = match.group(1).strip().casefold()
    return slug, model_name


def _is_multi_model(row: dict[str, Any]) -> bool:
    """True when a row aggregates more than one model creator (e.g. "Fusion")."""
    creators = row.get("modelCreators")
    return isinstance(creators, list) and len(creators) > 1


def _component_record(
    row: dict[str, Any],
    component: dict[str, Any],
    index: int,
    *,
    locator_prefix: str,
    identity: dict[str, Any],
) -> dict[str, Any]:
    """Build one observed row for a single benchmark component of one config."""
    fraction = _fraction(((component.get("mean") or {}).get("reward")))
    percent = _percent(fraction)
    weight = component.get("weight")

    record: dict[str, Any] = {
        "benchmark": identity["benchmark"],
        "protocol": identity["protocol"],
        "model": identity["raw_model"],
        "agent": identity["agent"],
        "effort": identity["effort"],
        "configuration": (
            f"{INDEX_ID}:{identity['agent_slug']}|{identity['release_key']}"
            f"|effort={identity['effort'] or 'unspecified'}|component={component.get('datasetIndexName')}"
        ),
        "score": percent,
        "raw_score": _text(fraction),
        "raw_score_unit": "reward_fraction_0_to_1",
        "score_unit": "percent",
        "scoring_unit": COMPONENTS[component["datasetIndexName"]]["scoring_unit"],
        "metric": COMPONENTS[component["datasetIndexName"]]["metric"],
        "source_url": PUBLIC_PAGE_URL,
        "locator": (
            f"{locator_prefix}#field=evals[{index}].mean.reward"
            f";component={component.get('datasetIndexName')}"
        ),
        "publisher": PUBLISHER,
        "benchmark_version": INDEX_VERSION,
        "harness_source": identity["cohort_id"],
        "protocol_doc": METHODOLOGY_URL,
        "field": COMPONENTS[component["datasetIndexName"]]["field"],
        "weight": f"{weight:.6f}" if isinstance(weight, (int, float)) else "",
        "benchmark_generated_at": identity["collected_on"],
        "attribution": {
            "kind": "official",
            "implemented_by": "Artificial Analysis",
            "index": INDEX_NAME,
        },
    }
    record["score_status"] = "percent" if percent is not None else "not_reported"
    if percent is None:
        record["source_note"] = "component reward missing or outside 0..1"
    if _is_multi_model(row):
        record["multi_model"] = True
        record["attribution"]["kind"] = "multi_model"
        record["attribution"]["models"] = ", ".join(
            _text(creator.get("name")) for creator in row["modelCreators"]
        )
    if isinstance(identity["task_count"], int):
        record["task_count"] = identity["task_count"]
        record["board_n_tasks"] = identity["task_count"]
    if isinstance(identity["attempt_count"], int):
        record["n_attempts"] = identity["attempt_count"]
    return record


def _require_component_set(row: dict[str, Any], label: str) -> list[dict[str, Any]]:
    evals = row.get("evals")
    if not isinstance(evals, list) or not evals:
        raise AACohortSourceError(f"{label}: row has no 'evals'")
    names = []
    for component in evals:
        if not isinstance(component, dict) or not isinstance(component.get("datasetIndexName"), str):
            raise AACohortSourceError(f"{label}: malformed component entry")
        names.append(component["datasetIndexName"])
    if sorted(names) != sorted(COMPONENTS):
        raise AACohortSourceError(
            f"{label}: component set {sorted(names)} is not the v2.1 trio "
            f"{sorted(COMPONENTS)}; the index membership changed and its components "
            "are no longer share one protocol"
        )
    return evals


def _verify_index_identity(row: dict[str, Any], evals: list[dict[str, Any]], label: str) -> None:
    """Prove the row really is one equal-weight index over the same protocol."""
    weights = []
    for component in evals:
        weight = component.get("weight")
        if not isinstance(weight, (int, float)) or abs(float(weight) - EXPECTED_WEIGHT) > _WEIGHT_TOLERANCE:
            raise AACohortSourceError(
                f"{label}: component {component.get('datasetIndexName')} weight {weight!r} is not "
                f"the equal 1/3 the v2.1 index documents"
            )
        weights.append(float(weight))
    index_score = row.get("indexScore")
    if not isinstance(index_score, (int, float)) or isinstance(index_score, bool):
        return  # reported separately; a missing index cannot disprove the components
    rewards = [_fraction((c.get("mean") or {}).get("reward")) for c in evals]
    if any(reward is None for reward in rewards):
        return
    expected = sum(rewards) / len(rewards)
    if abs(expected - float(index_score)) > _INDEX_TOLERANCE:
        raise AACohortSourceError(
            f"{label}: indexScore {index_score!r} != equal-weight mean of components "
            f"{expected!r}; rows are not a single equal-weight cohort"
        )


def parse_payload(html: str, *, published: str | None = None) -> list[dict[str, Any]]:
    """Parse the public Coding Agent Index page into observed component scores.

    Returns one record per ``(configuration, component)`` in the benchmark's
    percent convention used by :mod:`observed`.  Each record is also a valid
    input to the sibling observer's ``_row``/``_reason`` pipeline for its own
    board.

    Raises :class:`AACohortSourceError` if the payload is unreadable, the
    component set is not the v2.1 trio, a component is not equally weighted, or a
    row's ``indexScore`` is not the mean of its components.
    """
    payload = _rsc_stream(html)
    rows = resolve_rows(payload)
    collected_on = published or ""
    records: list[dict[str, Any]] = []

    for position, row in enumerate(rows):
        label = _text(row.get("displayLabel")) or _text(row.get("agentName")) or f"row[{position}]"
        evals = _require_component_set(row, label)
        _verify_index_identity(row, evals, label)

        effort, model_name = _effort(row)
        agent = _text(row.get("agentName"))
        agent_slug = _text(row.get("agentSlug")) or agent.casefold().replace(" ", "-")
        release = row.get("agentRelease") if isinstance(row.get("agentRelease"), dict) else {}
        release_key = _text(release.get("key")) or f"{agent_slug}:{model_name.casefold()}"
        # Raw model label: "GPT-6.2 Sol (Medium)" -> "GPT-6.2 Sol" so effort is
        # not double-encoded into the model column.
        raw_model = re.sub(r"\s*\([^()]*\)\s*$", "", model_name).strip() or model_name

        identity = {
            "benchmark": "",  # per-component below
            "protocol": "",
            "raw_model": raw_model,
            "agent": agent,
            "effort": effort,
            "agent_slug": agent_slug,
            "release_key": release_key,
            "cohort_id": f"{INDEX_ID}@{INDEX_VERSION}",
            "collected_on": collected_on,
            "task_count": None,
            "attempt_count": None,
        }

        for index, component in enumerate(evals):
            name = component["datasetIndexName"]
            spec = COMPONENTS[name]
            safety = component.get("safety") if isinstance(component.get("safety"), dict) else {}
            identity["benchmark"] = spec["benchmark"]
            identity["protocol"] = spec["protocol"]
            identity["task_count"] = spec["tasks"]
            attempt = safety.get("attemptCount")
            identity["attempt_count"] = attempt if type(attempt) is int else None
            records.append(
                _component_record(
                    row,
                    component,
                    index,
                    locator_prefix=f"benchmarkRows[{position}]",
                    identity=identity,
                )
            )
    return records


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def _http_get(url: str, *, timeout: float = DEFAULT_TIMEOUT,
              opener: Callable[..., Any] | None = None) -> str:
    """Unauthenticated GET of the single allowlisted public page."""
    if not isinstance(url, str):
        raise AACohortSourceError(f"url must be a string, got {type(url).__name__}")
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if f"{parts.scheme}://{parts.netloc}" != ORIGIN:
        raise AACohortSourceError(
            f"{url!r} is not on {ORIGIN}; this adapter reads only AA's public page "
            "and refuses any other origin or non-public API"
        )
    request = urllib.request.Request(
        url,
        headers={"Accept": "text/html", "User-Agent": _USER_AGENT},
        method="GET",
    )
    open_call = urllib.request.urlopen if opener is None else opener
    try:
        with open_call(request, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            if status is not None and int(status) != 200:
                raise AACohortSourceError(f"HTTP {status} from {url}")
            final_url = response.geturl() if hasattr(response, "geturl") else url
            final = urlsplit(final_url)
            if f"{final.scheme}://{final.netloc}" != ORIGIN:
                raise AACohortSourceError(f"redirected off the official evaluation origin: {final_url}")
            body = response.read(_MAX_PAGE_BYTES + 1)
            if len(body) > _MAX_PAGE_BYTES:
                raise AACohortSourceError("public leaderboard response exceeded its configured size limit")
    except urllib.error.HTTPError as exc:
        raise AACohortSourceError(f"HTTP {exc.code} from {url}") from exc
    except urllib.error.URLError as exc:
        raise AACohortSourceError(f"transport error for {url}: {exc.reason}") from exc
    except AACohortSourceError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise AACohortSourceError(f"{type(exc).__name__} for {url}: {exc}") from exc
    try:
        return body.decode("utf-8", "replace")
    except AttributeError as exc:  # pragma: no cover - defensive
        raise AACohortSourceError("response body was not bytes") from exc


def _make_fetch(*, url: str, published: str | None = None) -> Callable[..., list[dict[str, Any]]]:
    """Build the ``fetch`` callable a :data:`SOURCES` entry exposes."""

    def fetch_aa_cohort(
        *,
        timeout: float = DEFAULT_TIMEOUT,
        opener: Callable[..., Any] | None = None,
    ) -> list[dict[str, Any]]:
        html = _http_get(url, timeout=timeout, opener=opener)
        return parse_payload(html, published=published)

    fetch_aa_cohort.__name__ = "fetch_aa_cohort"
    fetch_aa_cohort.__qualname__ = fetch_aa_cohort.__name__
    fetch_aa_cohort.__doc__ = (
        "Read the Artificial Analysis Coding Agent Index page and return one record "
        "per (configuration, component).  Raises AACohortSourceError instead of "
        "returning partial or unverified data."
    )
    return fetch_aa_cohort


def _make_source(name: str) -> dict[str, Any]:
    spec = COMPONENTS[name]
    return {
        "id": spec["protocol"],
        "benchmark": spec["benchmark"],
        "protocol": spec["protocol"],
        "url": PUBLIC_PAGE_URL,
        "page_url": PUBLIC_PAGE_URL,
        "publisher": PUBLISHER,
        "source_kind": "official",
        "index": INDEX_ID,
        "index_version": INDEX_VERSION,
        "cohort_id": f"{INDEX_ID}@{INDEX_VERSION}",
        "component": name,
        "tasks": spec["tasks"],
        "weight": round(EXPECTED_WEIGHT, 12),
        "methodology_url": METHODOLOGY_URL,
        "fetch": _make_fetch(url=PUBLIC_PAGE_URL),
    }


#: One board per benchmark family in the AA index.  Each ``fetch`` reads the same
#: page and returns the records for all three boards, so a caller that wants one
#: board filters by ``record["protocol"]``/``record["benchmark"]``.  Board IDs are
#: distinct from every native board so a snapshot never conflates AA's
#: implementation with the benchmark owners' own results.
SOURCES: tuple[dict[str, Any], ...] = tuple(
    _make_source(name) for name in COMPONENTS
)


def source_by_id(source_id: str) -> dict[str, Any]:
    """Look up a :data:`SOURCES` entry by its stable ``id``."""
    for source in SOURCES:
        if source["id"] == source_id:
            return source
    raise KeyError(f"unknown AA cohort source {source_id!r}")


def fetch(
    source: dict[str, Any] | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    opener: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Adapter entry point: observed AA Coding Agent Index component scores.

    ``source`` is a :data:`SOURCES` entry (default: the first, all of which read
    the same page).  Records carry ``benchmark``, ``protocol``, ``model``,
    ``agent``, ``effort``, ``configuration``, ``score`` (percent), ``raw_score``
    (upstream 0..1 reward fraction), ``source_url`` and ``locator``, plus
    provenance fields.  ``multi_model`` appears only when AA scored more than one
    model creator under a single row.

    Raises :class:`AACohortSourceError` on upstream failure or an unexpected
    shape -- never returns a silently truncated cohort.
    """
    entry = SOURCES[0] if source is None else source
    if not isinstance(entry, dict) or "fetch" not in entry:
        raise AACohortSourceError("source must be a SOURCES entry exposing 'fetch'")
    return entry["fetch"](timeout=timeout, opener=opener)


def describe() -> dict[str, Any]:
    """Report the whitelist and the published cohort shape without networking."""
    return {
        "adapter": "observed_aa_cohort",
        "origin": ORIGIN,
        "page_url": PUBLIC_PAGE_URL,
        "methodology_url": METHODOLOGY_URL,
        "index": INDEX_ID,
        "index_version": INDEX_VERSION,
        "index_name": INDEX_NAME,
        "components": {
            name: {
                "benchmark": spec["benchmark"],
                "protocol": spec["protocol"],
                "tasks": spec["tasks"],
            }
            for name, spec in COMPONENTS.items()
        },
        "total_tasks": TOTAL_TASKS,
        "attempts_per_task": ATTEMPTS_PER_TASK,
        "equal_weight": round(EXPECTED_WEIGHT, 12),
        "configured_sources": len(SOURCES),
        "sources": [
            {
                key: entry[key]
                for key in ("id", "benchmark", "protocol", "component", "tasks", "url")
            }
            for entry in SOURCES
        ],
        "distinct_boards": sorted({entry["benchmark"] for entry in SOURCES}),
        "not_the_native_boards": [
            "FrontierCode 2.0 (Cognition; use observed_frontiercode)",
            "Terminal-Bench 4.1 (Harbor; use observed_harbor)",
        ],
    }


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    try:
        _records = fetch()
    except AACohortSourceError as _error:
        print(f"artificial-analysis coding-agent-index: FAILED {_error}")
        raise SystemExit(1)
    _by_protocol: dict[str, int] = {}
    for _record in _records:
        _by_protocol[_record["protocol"]] = _by_protocol.get(_record["protocol"], 0) + 1
    print(f"records: {len(_records)}")
    for _protocol, _count in sorted(_by_protocol.items()):
        print(f"  {_protocol}: {_count}")