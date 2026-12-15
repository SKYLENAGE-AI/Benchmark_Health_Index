"""Audited official leaderboard gaps: priority board fetcher (aggregate scores only).

Four frontier benchmarks have no official first-party board wired into
:mod:`web_app.live_boards` yet.  This module fills those gaps with **audited,
read-only** fetchers that read only public *aggregate* score documents.  It
never reads task statements, prompts, tests, patches, solutions, verifier
output or any other benchmark content, and it contains no offensive/agentic
workflow of any kind.

Boards and their official sources
---------------------------------
========================================  ===============================  ==========
board                                     official structured source       status
========================================  ===============================  ==========
``SWE-bench Verified``                    ``swe-bench/experiments`` repo   supported
``SWE-bench Multilingual``                (same repo, per-run metadata)     supported
``SWE-rebench``                           ``swe-rebench.com`` RSC payload   supported
``ARC-AGI-3``                             ``arcprize.org`` community table  supported
``BFCL v4``                               no published score artifact       unsupported
========================================  ===============================  ==========

Why each source is trustworthy (verified manually before wiring)
---------------------------------------------------------------
*   **SWE-bench Verified / Multilingual** -- the ``swe-bench/experiments``
    repository is *the* official harness output store: every
    ``evaluation/<split>/<run>/metadata.yaml`` is written by the official
    harness and carries ``info.resolved`` (percent resolved), the model
    identity (``tags.model_display`` / ``tags.model``) and the reporting
    protocol (``tags.agent``, ``tags.reasoning_effort``,
    ``info.mini-swe-agent_version``).  Only ``metadata.yaml`` is read; the
    sibling ``per_instance_details.json`` (per-instance data) is never touched.
*   **SWE-rebench** -- the official ``swe-rebench.com`` leaderboard ships its
    rows as a Next.js flight payload (``self.__next_f.push``).  Each row has a
    ``rangeStats.all`` map keyed ``"from:to"``; the official cumulative board
    figure is the entry whose key equals the row's
    ``taskRangeTimestamp`` (``resolvedRate``, already a percentage).
*   **ARC-AGI-3** -- the official ARC Prize **community** leaderboard table
    (``arcprize.org/leaderboard/community``) lists submissions whose
    benchmark cell reads ``ARC-AGI-3``.  These are the only official ARC-AGI-3
    aggregate rows published as structured HTML.  Important: a row's *Name*
    is the agent/entry name and its *Authors* column is the submitting
    person/org -- neither is the underlying model.  Where the model is
    identified it appears as the ``gpt-6.1-sol``-style subtitle under the
    name; that subtitle (cleaned of vendor prefixes and parenthetical
    provider info) is only used when it names a *model*.  Pure agent names
    such as "Asterion Prime P7" are kept as the published entry label with
    ``vendor`` empty, so nobody mistakes an agent for a base model.

Deliberately unsupported (honest errors, never guesses)
--------------------------------------------------------
*   ``BFCL v4`` -- the Berkeley team publishes the leaderboard as
    client-rendered HTML (``gorilla.cs.berkeley.edu/leaderboard.html``), and
    the only machine-readable artifacts (the HuggingFace dataset and the
    repo's test JSONs) are *benchmark task content*, which this module
    refuses to read.  There is no official aggregate score file, so the
    source reports ``unsupported`` with the reason.
*   Any source that fails verification at fetch time reports ``error`` with a
    per-source message instead of falling back to remembered numbers.

Contract
--------
::

    fetch_priority_boards(timeout=8.0) -> list[dict]

Every element is a *source result*::

    {
        "id":        "swe_bench_verified" | "swe_bench_multilingual"
                     | "swe_rebench" | "arc_agi_3" | "bfcl_v4",
        "name":      human-readable board name,
        "url":       official source URL,
        "status":    "ok" | "partial" | "unsupported" | "error",
        "error":     str | None   (None only when status == "ok"),
        "metric":    str | None   (aggregate metric, e.g. "resolved rate (%)"),
        "benchmark": str | None   (published benchmark + protocol label),
        "scores": [ {"model": str, "vendor": str, "score": float,
                     "release_date": str} , ... ]
    }

``score`` is always normalised to ``0..100`` and is only emitted when the
upstream number is verifiably a percent / task-completion rate; anything else
is dropped rather than rescaled by assumption.  ``release_date`` is ISO
``YYYY-MM-DD`` when the official source states it.

No network access happens at import time, and every fetch has a hard
per-source timeout so one slow board cannot block the others.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable

import yaml

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DEFAULT_TIMEOUT = 8.0
MAX_BYTES = 20 * 1024 * 1024          # hard cap per document (2 MB payloads + margin)
USER_AGENT = "BHI-Official-Priority-Boards/1.0 (aggregate-scores-only)"

EXPERIMENTS_API = "https://api.github.com/repos/swe-bench/experiments"
EXPERIMENTS_RAW = "https://raw.githubusercontent.com/swe-bench/experiments/main"
EXPERIMENTS_WEB = "https://github.com/swe-bench/experiments"

# Bounded concurrency: the Verified split alone has ~180 run directories, and a
# serial per-run fetch would blow any practical time budget.
MAX_WORKERS = 8

SWE_REBENCH_URL = "https://swe-rebench.com/leaderboard"
ARC_COMMUNITY_URL = "https://arcprize.org/leaderboard/community"
BFCL_V4_URL = "https://gorilla.cs.berkeley.edu/leaderboard.html"

# SWE-bench splits that are priority gaps.  Key -> published label.
SWE_BENCH_SPLITS: dict[str, str] = {
    "verified": "SWE-bench Verified",
    "multilingual": "SWE-bench Multilingual",
}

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
    if len(payload) > MAX_BYTES:
        raise SourceError(f"document exceeds {MAX_BYTES} byte cap: {url}")
    return payload


def _get_json(url: str, timeout: float) -> Any:
    raw = _get(url, timeout)
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise SourceError(f"invalid JSON from {url}: {exc}") from exc


def _quote_path(text: str) -> str:
    return urllib.parse.quote(text, safe="")


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
_MODEL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._:/-]*$", re.IGNORECASE)
_PAREN_RE = re.compile(r"\(([^)]*)\)")


def _clean_model_subtitle(subtitle: str) -> str:
    """Turn an ARC row subtitle into a model label (or "" when it is not one).

    Subtitle shapes observed on the official page::

        "gpt-6.1-sol"
        "OpenAI gpt-6-astra (high reasoning effort, Standard service)"
        "Gemini 3 Pro (with tool support)"
        "symbolic, no pretrained weights"

    Only the token that looks like a model identifier is kept; provider notes
    in parentheses are dropped.  A subtitle with no model-identifier token is
    treated as a description, not a model, and yields "".
    """
    text = _PAREN_RE.sub("", subtitle or "").strip()
    if not text:
        return ""
    tokens = text.split()
    for token in tokens:
        bare = token.strip(" ,.;:")
        # Model ids contain a digit, a separator, or a version-ish tail.
        if not bare:
            continue
        if re.search(r"[._/-]", bare) or re.search(r"\d", bare):
            if _MODEL_NAME_RE.match(bare):
                return bare
    return ""


def _is_percent(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= float(value) <= 100.0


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


# --------------------------------------------------------------------------- #
# SWE-bench (Verified / Multilingual) -- swe-bench/experiments
# --------------------------------------------------------------------------- #
_RUN_NAME_RE = re.compile(r"evaluation/(?:verified|multilingual)/(\d{8}_[A-Za-z0-9._-]+)")
RUN_LIST_NOTE = "run directories listed from the public GitHub tree page"


def _swe_bench_run_names(split: str, timeout: float) -> tuple[list[str], str | None]:
    """List published run directories for a split.

    Primary: the public ``github.com/.../tree/main/evaluation/<split>`` HTML
    page, which needs no credentials and consumes no API quota.  Fallback: the
    GitHub contents API (rate limited to 60 requests/hour unauthenticated), so
    a quota hit is reported rather than silently yielding an empty board.
    """
    tree_url = f"{EXPERIMENTS_WEB}/tree/main/evaluation/{split}"
    note: str | None = None
    try:
        html = _get(tree_url, timeout, accept="text/html").decode("utf-8", errors="replace")
        names = sorted({name for name in _RUN_NAME_RE.findall(html)})
        if names:
            return names, None
        note = "tree page carried no run directories"
    except SourceError as exc:
        note = f"tree page unreadable ({exc})"

    payload = _get_json(f"{EXPERIMENTS_API}/contents/evaluation/{split}?ref=main", timeout)
    if not isinstance(payload, list):
        raise SourceError(f"unexpected listing for split {split!r} ({note})")
    names = sorted({str(item.get("name")) for item in payload
                    if item.get("type") == "dir" and item.get("name")})
    return names, f"{note}; used the contents API instead"


def _fetch_swe_bench_run(split: str, run: str, timeout: float) -> dict[str, Any]:
    """Parse one official run's ``metadata`` document (never per-instance data).

    Upstream uses both ``metadata.yaml`` and ``metadata.yml`` spellings, so
    both are tried before the run is reported as unreadable.
    """
    last_error: SourceError | None = None
    for filename in ("metadata.yaml", "metadata.yml"):
        url = f"{EXPERIMENTS_RAW}/evaluation/{split}/{_quote_path(run)}/{filename}"
        try:
            text = _get(url, timeout, accept="text/yaml, text/plain").decode("utf-8", errors="replace")
        except SourceError as exc:
            last_error = exc
            continue
        parsed = _parse_swe_bench_metadata(text)
        parsed["run"] = run
        parsed["source_url"] = url
        return parsed
    raise last_error or SourceError(f"no metadata document for run {run}")


def _swe_bench_protocol(parsed: dict[str, Any]) -> str:
    return " | ".join(part for part in (
        parsed["agent"] or "agent-unspecified",
        f"effort={parsed['effort']}" if parsed["effort"] else "",
        f"mini-swe-agent={parsed['harness_version']}" if parsed["harness_version"] else "",
        f"attempts={parsed['attempts']}" if parsed["attempts"] else "",
    ) if part)


def _parse_swe_bench_metadata(text: str) -> dict[str, Any]:
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SourceError(f"invalid metadata.yaml: {exc}") from exc
    if not isinstance(document, dict):
        raise SourceError("metadata.yaml is not a mapping")
    info = document.get("info") or {}
    tags = document.get("tags") or {}
    if not isinstance(info, dict) or not isinstance(tags, dict):
        raise SourceError("metadata.yaml missing info/tags mappings")

    resolved = info.get("resolved")
    if not _is_percent(resolved):
        raise SourceError(f"info.resolved is missing or not a percent: {resolved!r}")

    model = (tags.get("model_display") or "").strip()
    if not model:
        raw_model = tags.get("model")
        if isinstance(raw_model, list):
            raw_model = raw_model[0] if raw_model else ""
        model = str(raw_model or "").strip()
    if not model:
        raise SourceError("metadata.yaml publishes no model identity")

    vendor = str(tags.get("model_org") or tags.get("org") or "").strip()
    agent = str(tags.get("agent") or "").strip()
    effort = str(tags.get("reasoning_effort") or "").strip()
    harness_version = str(info.get("mini-swe-agent_version") or "").strip()
    attempts = ""
    system = tags.get("system")
    if isinstance(system, dict) and system.get("attempts") is not None:
        attempts = str(system.get("attempts"))

    return {
        "model": model,
        "vendor": vendor,
        "score": float(resolved),
        "release_date": _iso_date(info.get("model_release_date")),
        # protocol labels keep harnesses from being mixed at the row level
        "agent": agent,
        "effort": effort,
        "harness_version": harness_version,
        "attempts": attempts,
    }


def _swe_bench_source(split: str, timeout: float) -> dict[str, Any]:
    label = SWE_BENCH_SPLITS[split]
    source_id = f"swe_bench_{split}"
    tree_url = f"{EXPERIMENTS_WEB}/tree/main/evaluation/{split}"
    errors: list[str] = []
    legacy_missing: list[str] = []
    scores: dict[str, dict[str, Any]] = {}
    all_protocols: set[str] = set()

    try:
        runs, listing_note = _swe_bench_run_names(split, timeout)
    except SourceError as exc:
        return _result(source_id, label, tree_url, "error", str(exc))

    if not runs:
        return _result(source_id, label, tree_url, "error",
                       f"no published runs under evaluation/{split}")

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(runs))) as pool:
        futures = {run: pool.submit(_fetch_swe_bench_run, split, run, timeout) for run in runs}
        for run in runs:
            try:
                parsed = futures[run].result()
            except SourceError as exc:
                message = str(exc)
                if "info.resolved" in message:
                    # Pre-2024 legacy runs publish only per-instance resolved
                    # lists; recomputing a percentage would mean *deriving* a
                    # score rather than reading the official published one.
                    legacy_missing.append(run)
                else:
                    errors.append(f"{run}: {message}")
                continue
            except Exception as exc:  # noqa: BLE001 - one bad run must not sink the board
                errors.append(f"{run}: {type(exc).__name__}: {exc}")
                continue
            parsed["protocol"] = _swe_bench_protocol(parsed)
            # Keep every harness label seen in a parsable run, so a model whose
            # row keeps only its best result still advertises the other efforts.
            all_protocols.add(parsed["protocol"])
            key = parsed["model"].casefold()
            # Same model may have several runs (different efforts/harnesses).
            # Keep the best published figure and label the protocol per row
            # instead of silently averaging harnesses together.
            if key not in scores or parsed["score"] > scores[key]["score"]:
                scores[key] = parsed

    if not scores:
        return _result(source_id, label, tree_url, "error",
                       "; ".join(errors[:3]) or "no parsable runs")

    rows = [{
        "model": parsed["model"],
        "vendor": parsed["vendor"],
        "score": round(parsed["score"], 4),
        "release_date": parsed["release_date"],
        "protocol": parsed["protocol"],
        "run": parsed["run"],
        "locator": parsed["source_url"],
    } for parsed in scores.values()]
    rows.sort(key=lambda row: (-row["score"], row["model"].casefold()))

    skips: list[str] = []
    if legacy_missing:
        skips.append(f"{len(legacy_missing)} legacy runs publish no info.resolved "
                     "(per-instance lists only, not a published percentage)")
    if errors:
        skips.append(f"{len(errors)} runs unreadable: " + "; ".join(errors[:3]))
    if listing_note:
        skips.append(listing_note)

    return _result(
        source_id, label, tree_url, "partial" if skips else "ok",
        "; ".join(skips) or None,
        metric="resolved rate (%)",
        benchmark=f"{label} official harness submission (percent resolved, report-best run per model)",
        scores=rows,
        protocols=sorted(all_protocols),
        runs_scanned=len(runs),
        runs_parsed=len(runs) - len(legacy_missing) - len(errors),
        runs_skipped_legacy=len(legacy_missing),
    )


# --------------------------------------------------------------------------- #
# SWE-rebench -- official site flight payload
# --------------------------------------------------------------------------- #
_FLIGHT_CHUNK_RE = re.compile(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)')
_MODEL_ENTRY_RE = re.compile(r'\{"modelId":')


def _flight_payload(html: str) -> str:
    chunks = _FLIGHT_CHUNK_RE.findall(html)
    if not chunks:
        raise SourceError("no Next.js flight payload found on the leaderboard page")
    decoded = []
    for chunk in chunks:
        try:
            decoded.append(json.loads('"' + chunk + '"'))
        except json.JSONDecodeError:
            continue
    return "".join(decoded)


def _iter_json_objects(text: str, marker: str) -> Iterable[dict[str, Any]]:
    decoder = json.JSONDecoder()
    index = 0
    while True:
        index = text.find(marker, index)
        if index < 0:
            return
        try:
            value, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index += len(marker)
            continue
        if isinstance(value, dict):
            yield value


def _latest_cumulative(entry: dict[str, Any]) -> dict[str, Any] | None:
    """The official board figure: rangeStats.all at taskRangeTimestamp."""
    stats = entry.get("rangeStats")
    if not isinstance(stats, dict):
        return None
    per_range = stats.get("all")
    window = entry.get("taskRangeTimestamp") or {}
    if not isinstance(per_range, dict) or not isinstance(window, dict):
        return None
    key = f"{window.get('from')}:{window.get('to')}"
    stat = per_range.get(key)
    return stat if isinstance(stat, dict) else None


def _swe_rebench_source(timeout: float) -> dict[str, Any]:
    source_id = "swe_rebench"
    name = "SWE-rebench"
    try:
        html = _get(SWE_REBENCH_URL, timeout, accept="text/html").decode("utf-8", errors="replace")
        payload = _flight_payload(html)
    except SourceError as exc:
        return _result(source_id, name, SWE_REBENCH_URL, "error", str(exc))

    entries = list(_iter_json_objects(payload, '{"modelId":'))
    if not entries:
        return _result(source_id, name, SWE_REBENCH_URL, "error",
                       "flight payload carried no leaderboard rows")

    dropped = 0
    rows: list[dict[str, Any]] = []
    agents: set[str] = set()
    for entry in entries:
        stat = _latest_cumulative(entry)
        rate = None if stat is None else stat.get("resolvedRate")
        model = str(entry.get("modelName") or entry.get("modelId") or "").strip()
        if stat is None or not _is_percent(rate) or not model:
            dropped += 1
            continue
        meta = entry.get("meta") or {}
        agent_version = str(entry.get("agentVersion") or "text").strip() or "text"
        agents.add(agent_version)
        release = entry.get("release") or {}
        window = entry.get("taskRangeTimestamp") or {}
        rows.append({
            "model": model,
            "vendor": str(meta.get("developer") or "").strip().title() if meta.get("developer") else "",
            "score": round(float(rate), 4),
            "release_date": _iso_date(release.get("date")),
            # protocol label: harness + entry kind; keeps rows unmixed
            "protocol": f"agentVersion={agent_version}"
                        + (f" | instance_type={meta['instance_type']}" if meta.get("instance_type") else ""),
            "sem": stat.get("sem"),
            "pass_n": stat.get("passN"),
            "window": f"{window.get('from')}:{window.get('to')}" if window else "",
            "locator": f"{SWE_REBENCH_URL}#modelId={entry.get('modelId')};rangeStats.all[{window.get('from')}:{window.get('to')}].resolvedRate",
        })

    if not rows:
        return _result(source_id, name, SWE_REBENCH_URL, "error",
                       f"{len(entries)} leaderboard rows found, none carried a cumulative resolvedRate")

    rows.sort(key=lambda row: (-row["score"], row["model"].casefold()))
    status = "partial" if dropped else "ok"
    return _result(
        source_id, name, SWE_REBENCH_URL, status,
        None if not dropped else f"{dropped} rows skipped: no cumulative resolvedRate for their task range",
        metric="resolved rate (%)",
        benchmark="SWE-rebench official leaderboard (cumulative resolvedRate over each row's task range)",
        scores=rows,
        protocols=sorted(f"agentVersion={agent}" for agent in agents),
        rows_scanned=len(entries),
    )


# --------------------------------------------------------------------------- #
# ARC-AGI-3 -- official ARC Prize community leaderboard table
# --------------------------------------------------------------------------- #
_ARC_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.DOTALL)
_ARC_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.DOTALL)
_ARC_TABLE_RE = re.compile(r"<table\b.*?</table>", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_ARC_NAME_RE = re.compile(r'<span class="font-medium text-neutral-100">(.*?)</span>', re.DOTALL)
_ARC_SUBTITLE_RE = re.compile(r'<span class="block text-xs text-neutral-400">(.*?)</span>', re.DOTALL)
_ARC_AUTHORS_RE = re.compile(r'class="hover:underline">(.*?)</a>', re.DOTALL)
_ARC_PUBCONT_RE = re.compile(r'<span class="block text-\[0.7rem\] italic text-neutral-500">(.*?)</span>', re.DOTALL)
_ARC_PCT_RE = re.compile(r">(\s*\d+(?:\.\d+)?\s*%)<")
_ARC_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", fragment)).strip()


def _arc_agi3_source(timeout: float) -> dict[str, Any]:
    source_id = "arc_agi_3"
    name = "ARC-AGI-3 (ARC Prize community leaderboard)"
    try:
        html = _get(ARC_COMMUNITY_URL, timeout, accept="text/html").decode("utf-8", errors="replace")
    except SourceError as exc:
        return _result(source_id, name, ARC_COMMUNITY_URL, "error", str(exc))

    tables = _ARC_TABLE_RE.findall(html)
    if not tables:
        return _result(source_id, name, ARC_COMMUNITY_URL, "error",
                       "community leaderboard page carried no HTML table")

    rows: list[dict[str, Any]] = []
    dropped = 0
    for table in tables:
        header_cells = [_text(cell).lower() for cell in _ARC_CELL_RE.findall(table[:6000])]
        if not {"name", "benchmark", "score"}.issubset(set(header_cells)):
            continue
        for row_html in _ARC_ROW_RE.findall(table):
            cells = _ARC_CELL_RE.findall(row_html)
            if len(cells) < 4:
                continue
            benchmark_cell = cells[2]
            if "ARC-AGI-3" not in _text(benchmark_cell):
                continue
            name_match = _ARC_NAME_RE.search(cells[0])
            subtitle_match = _ARC_SUBTITLE_RE.search(cells[0])
            entry_label = _text(name_match.group(1)) if name_match else _text(cells[0])[:120]
            subtitle = _text(subtitle_match.group(1)) if subtitle_match else ""
            score_match = _ARC_PCT_RE.search(cells[3])
            if not entry_label or not score_match:
                dropped += 1
                continue
            score = float(score_match.group(1).strip().rstrip("%"))
            if not _is_percent(score):
                dropped += 1
                continue
            authors = _ARC_AUTHORS_RE.search(cells[1]) or _ARC_PUBCONT_RE.search(cells[1])
            publication = _ARC_PUBCONT_RE.search(benchmark_cell)
            model_id = _clean_model_subtitle(subtitle)
            rows.append({
                # The ARC row *name* is the submitted agent/entry, not a model.
                "model": entry_label,
                "vendor": "",
                "score": round(score, 4),
                "release_date": _iso_date(*(_ARC_DATE_RE.findall(_text(" ".join(cells[4:]))))),
                "entry_type": "community submission (agent system; not a bare model)",
                "model_id": model_id,
                "submitter": _text(authors.group(1)) if authors else "",
                "protocol": "ARC Prize community leaderboard | benchmark=ARC-AGI-3 | "
                            + (_text(publication.group(1)) if publication else "Public Demo"),
                "locator": f"{ARC_COMMUNITY_URL}#tablerow={len(rows)};col=Score",
            })

    if not rows:
        return _result(source_id, name, ARC_COMMUNITY_URL, "error",
                       "no ARC-AGI-3 rows with a percentage Score cell in the official table")

    rows.sort(key=lambda row: (-row["score"], row["model"].casefold()))
    status = "partial" if dropped else "ok"
    return _result(
        source_id, name, ARC_COMMUNITY_URL, status,
        None if not dropped else f"{dropped} ARC-AGI-3 rows lacked a parsable Score percentage",
        metric="score (%)",
        benchmark="ARC-AGI-3 official ARC Prize community leaderboard "
                  "(aggregate Score column; rows are community agents, not bare models)",
        scores=rows,
        protocols=["ARC Prize community leaderboard | benchmark=ARC-AGI-3"],
        notes=[
            "Rows are submitted agents/systems, so 'model' is the published entry name; "
            "'model_id' carries the underlying model only when the official subtitle names one.",
            "Distinct community entries are separate evaluation protocols -- do not merge "
            "these scores into a single model column without further audit.",
        ],
    )


# --------------------------------------------------------------------------- #
# BFCL v4 -- no official machine-readable aggregate exists
# --------------------------------------------------------------------------- #
def _bfcl_v4_source(timeout: float, probe: bool = True) -> dict[str, Any]:
    source_id = "bfcl_v4"
    name = "Berkeley Function Calling Leaderboard (BFCL v4)"
    reason = (
        "no official machine-readable aggregate score artifact: the leaderboard is "
        "client-rendered HTML and the only structured BFCL artifacts are benchmark task "
        "content, which this module refuses to read"
    )
    if probe:
        try:
            html = _get(BFCL_V4_URL, timeout, accept="text/html").decode("utf-8", errors="replace")
        except SourceError as exc:
            return _result(source_id, name, BFCL_V4_URL, "error", f"{reason}; probe failed: {exc}")
        if "<table" in html and "BFCL" in html and re.search(r"\d+\.\d+\s*%", html):
            # If Berkeley ever ships a static table, stop claiming it is absent.
            return _result(source_id, name, BFCL_V4_URL, "error",
                           "leaderboard page now contains a static score table; an audited parser "
                           "has not been written yet (no guesses are emitted)")
    return _result(source_id, name, BFCL_V4_URL, "unsupported", reason)


# --------------------------------------------------------------------------- #
# Result assembly / public entry point
# --------------------------------------------------------------------------- #
def _result(source_id: str, name: str, url: str, status: str, error: str | None,
            *, metric: str | None = None, benchmark: str | None = None,
            scores: list[dict[str, Any]] | None = None,
            **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": source_id,
        "name": name,
        "url": url,
        "status": status,
        "error": error,
        "metric": metric,
        "benchmark": benchmark,
        "scores": list(scores or []),
    }
    record.update(extra)
    return record


SOURCES: tuple[dict[str, Any], ...] = (
    {"id": "swe_bench_verified", "name": SWE_BENCH_SPLITS["verified"],
     "url": f"{EXPERIMENTS_WEB}/tree/main/evaluation/verified",
     "fetch": lambda timeout: _swe_bench_source("verified", timeout)},
    {"id": "swe_bench_multilingual", "name": SWE_BENCH_SPLITS["multilingual"],
     "url": f"{EXPERIMENTS_WEB}/tree/main/evaluation/multilingual",
     "fetch": lambda timeout: _swe_bench_source("multilingual", timeout)},
    {"id": "swe_rebench", "name": "SWE-rebench", "url": SWE_REBENCH_URL,
     "fetch": lambda timeout: _swe_rebench_source(timeout)},
    {"id": "arc_agi_3", "name": "ARC-AGI-3 (ARC Prize community leaderboard)",
     "url": ARC_COMMUNITY_URL, "fetch": lambda timeout: _arc_agi3_source(timeout)},
    {"id": "bfcl_v4", "name": "Berkeley Function Calling Leaderboard (BFCL v4)",
     "url": BFCL_V4_URL, "fetch": lambda timeout: _bfcl_v4_source(timeout)},
)


def _run_source(source: dict[str, Any], timeout: float) -> dict[str, Any]:
    fetch: Callable[[float], dict[str, Any]] = source["fetch"]
    try:
        return fetch(timeout)
    except Exception as exc:  # noqa: BLE001 - report, never guess
        return _result(source["id"], source["name"], source["url"], "error",
                       f"{type(exc).__name__}: {exc}")


def fetch_priority_boards(timeout: float = DEFAULT_TIMEOUT) -> list[dict[str, Any]]:
    """Fetch every priority board; one bad source never hides the others.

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


__all__ = [
    "SOURCES",
    "DEFAULT_TIMEOUT",
    "SourceError",
    "fetch_priority_boards",
    "supported_ids",
]