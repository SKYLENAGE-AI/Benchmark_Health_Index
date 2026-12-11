"""Read-only vendor release-table adapter for observed Terminal-Bench 4.1 scores.

This adapter complements :mod:`web_app.observed_harbor`, which owns the
*official* Terminal-Bench 4.1 leaderboard.  Here we read **vendor-owned
publications only**: a lab's own release post / model card / model repository
that publishes a structured results table naming Terminal-Bench 4.1.

The two sources are kept strictly separate.  Nothing this module returns is ever
labelled ``official``, and official leaderboard URLs are deliberately absent from
the whitelist so the two adapters cannot double-count one measurement.

Contract
--------
::

    fetch() -> list[dict]

Each record is a *vendor-attributed* observation::

    benchmark      always "Terminal-Bench 4.1"
    model          model name as published by the vendor
    agent          agent / harness as published, ``""`` when not stated
    score          percentage in 0..100, or ``None`` when the cell is not a
                   usable rate (the row is then kept for review, never guessed)
    source_kind    always "vendor"
    source_url     the vendor page that publishes the table
    locator        in-document pointer: table anchor + row + column + file:line
    effort         reasoning effort as published, else ``None``
    model_date     model release date (YYYY-MM-DD) as published, else ``None``
    protocol       "terminal-bench-4.1-official" only if the vendor states it
                   ran the official 4.1 benchmark; otherwise ``""``
    raw_score      the published cell text, verbatim
    score_status   "percent" | "not_reported" | "non_numeric"
    attribution    ``{"kind": "vendor"|"harbor_official"|"artificial_analysis"|
                   "other", "detail": ...}`` -- who actually produced the number

Why the live whitelist is empty
-------------------------------
A vendor record is only worth collecting if the vendor's own page carries a
**structured** Terminal-Bench 4.1 figure.  As of this release we could not
verify one, and the adapter reports that honestly instead of re-labelling an
official board as a vendor score:

===========================  ==================================================
Surface                      Finding
===========================  ==================================================
vendor launch pages          Print Terminal-Bench **4.0**, or
(Anthropic Opus/Fable,       "Terminal-Bench-Science 0.1".  No 4.1 figure.
Kimi-K3.1, DeepSeek-V4.1)
vendor model cards           Publish benchmark charts as **images**, so the
                             numbers are not machine-readable.
Qwen4-35B-A3B model card     Names "Terminal Bench 4.1" only in a footnote that
                             attributes it to **Artificial Analysis**; the
                             values live in a PNG chart.  A vendor republishing a
                             third-party number is not a vendor measurement.
zai-org/GLM-5.3              A ``.eval_results/terminal-bench-4.1.yaml`` PR
                             exists but is **unmerged**; the published results
                             are 2.1 and 3.0 only.  The PR itself credits the
                             official tbench.ai leaderboard.
huggingface eval results     HF's evaluation-results feature is populated by
                             *community* PRs, which is not vendor authorship.
tbench.ai / Harbor Hub       **Official**.  Excluded: owned by
                             :mod:`web_app.observed_harbor`.
artificialanalysis.ai        Independent re-run, not the official harness.
third-party aggregators      Unverifiable provenance.
===========================  ==================================================

Consequently :data:`DEFAULT_SOURCES` is empty, :func:`fetch` returns ``[]``, and
:func:`describe` reports why.  When a vendor does publish a structured 4.1 table,
register it in :data:`DEFAULT_SOURCES`; :func:`parse_release_page` and the tests
already support Anthropic-style tables (value columns per model, effort in the
column label) and generic benchmark/score tables.

Read-only by construction: ``GET`` only, no writes, no cache, no cookies, no
credentials, and no retrieval of benchmark task content.
"""

from __future__ import annotations

import html as html_module
import re
import urllib.error
import urllib.request
from datetime import date
from typing import Any, Iterable

__all__ = [
    "BENCHMARK",
    "PROTOCOL_TERMINAL_BENCH_4_1",
    "SOURCE_KIND",
    "ATTRIBUTIONS",
    "DEFAULT_SOURCES",
    "ObservedSourceError",
    "describe",
    "fetch",
    "parse_release_page",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
BENCHMARK = "Terminal-Bench 4.1"
PROTOCOL_TERMINAL_BENCH_4_1 = "terminal-bench-4.1-official"
SOURCE_KIND = "vendor"

USER_AGENT = (
    "BHI-Observed-Vendors/1.0 (+read-only vendor publication adapter; "
    "benchmark-health-index)"
)
REQUEST_TIMEOUT_SECONDS = 20.0

#: Who produced the number.  Only ``"vendor"`` is a vendor measurement; the
#: rest are recorded so a republished third-party figure is never mistaken for
#: vendor evidence.
ATTRIBUTIONS: dict[str, str] = {
    "vendor": "the vendor measured this itself",
    "harbor_official": "copied from the official Terminal-Bench leaderboard",
    "artificial_analysis": "copied from Artificial Analysis",
    "other": "attributed to another third party",
}

#: Reason codes attached to rows that need a human look before promotion.
REVIEW_MISSING_AGENT = "missing_agent"
REVIEW_MISSING_PROTOCOL = "missing_protocol"
REVIEW_MISSING_MODEL_DATE = "missing_model_date"
REVIEW_NOT_REPORTED = "score_not_reported"
REVIEW_NON_NUMERIC = "score_not_numeric"
REVIEW_THIRD_PARTY = "third_party_attribution"
REVIEW_BENCHMARK_AMBIGUOUS = "benchmark_version_ambiguous"

#: Whitelisted *vendor-owned* pages that publish a structured TB 4.1 table.
#:
#: Intentionally empty -- see the module docstring.  An entry is a mapping with
#: ``id``, ``url`` and optionally ``default_agent`` / ``attribution``.
DEFAULT_SOURCES: tuple[dict[str, Any], ...] = ()

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b.*?</\1>", re.DOTALL | re.IGNORECASE)
_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_LINE_SPLIT_RE = re.compile(r"\n")
_PERCENT_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)\s*%")
_PLAIN_NUMBER_RE = re.compile(r"^\d{1,3}(?:\.\d+)?$")
_NOT_REPORTED_RE = re.compile(r"^\s*(?:[-\u2010-\u2015\u2212]+|n/?a|none|null|\?)?\s*$", re.IGNORECASE)
_EFFORT_RE = re.compile(
    r"\b(xhigh|x-high|high|medium|med|low|max|minimal|none|default|thinking)\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_RELEASE_ROW_RE = re.compile(r"\b(?:released?|release date|published)\b", re.IGNORECASE)

#: Phrases that identify the official 4.1 benchmark unambiguously.
_OFFICIAL_PROTOCOL_RE = re.compile(
    r"terminal[\s\u2010-\u2015-]*bench[\s\u2010-\u2015-]*4\.1"
    r"|terminalbench[_\s-]*4[_.]1"
    r"|tb[\s-]*4\.1",
    re.IGNORECASE,
)
#: Any other Terminal-Bench version must never be read as 4.1.
_OTHER_VERSION_RE = re.compile(
    r"terminal[\s\u2010-\u2015-]*bench[\s\u2010-\u2015-]*(?!4\.1\b)\d+(?:\.\d+)+"
    r"|terminal[\s\u2010-\u2015-]*bench[\s\u2010-\u2015-]*science"
    r"|tb[\s-]*(?!4\.1\b)\d+\.\d+",
    re.IGNORECASE,
)


class ObservedSourceError(RuntimeError):
    """Raised when a whitelisted vendor source cannot be read or understood."""


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = _TAG_RE.sub(" ", html_module.unescape(value))
    return " ".join(text.split())


def _plain_lines(page: str) -> list[str]:
    """Convert an HTML page into cleaned text lines, keeping line numbers."""
    stripped = _SCRIPT_STYLE_RE.sub("\n", page)
    stripped = re.sub(r"<(?:br|/p|/div|/li|/tr|/h[1-6]|/section)\s*/?>", "\n", stripped,
                      flags=re.IGNORECASE)
    lines = []
    for raw_line in _LINE_SPLIT_RE.split(stripped):
        cleaned = " ".join(_TAG_RE.sub(" ", html_module.unescape(raw_line)).split())
        lines.append(cleaned)
    return lines


def _effort_from(text: str) -> str | None:
    match = _EFFORT_RE.search(text or "")
    return match.group(1).lower() if match else None


def _parse_score(cell: str) -> tuple[float | None, str]:
    """Return ``(score, status)`` where status is percent/not_reported/non_numeric.

    Percentage signs are required before a number is trusted, so a tokens or
    cost column can never be misread as a score.  A bare number in a column
    already known to be a rate column is accepted by the caller instead.
    """
    text = _clean_text(cell)
    if _NOT_REPORTED_RE.match(text):
        return None, "not_reported"
    match = _PERCENT_RE.search(text)
    if match:
        value = float(match.group(1))
        if 0.0 <= value <= 100.0:
            return value, "percent"
        return None, "non_numeric"
    return None, "non_numeric"


def _parse_iso_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _ISO_DATE_RE.match(text):
        return None
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return None


def _declares_official_41(text: str) -> bool:
    """True only when ``text`` names Terminal-Bench 4.1 and no other version."""
    return bool(_OFFICIAL_PROTOCOL_RE.search(text)) and not _OTHER_VERSION_RE.search(text)


def _declares_other_version(text: str) -> bool:
    return bool(_OTHER_VERSION_RE.search(text))


def _classify_attribution(text: str) -> dict[str, str]:
    """Identify who produced the numbers, from the vendor page's own wording."""
    lower = (text or "").lower()
    if "artificialanalysis" in lower.replace(" ", "") or "artificial analysis" in lower:
        return {"kind": "artificial_analysis", "detail": "page attributes scores to Artificial Analysis"}
    if "tbench.ai" in lower or "terminal-bench leaderboard" in lower or "harbor" in lower:
        return {"kind": "harbor_official", "detail": "page attributes scores to the official leaderboard"}
    return {"kind": "vendor", "detail": "page presents the scores as its own"}


# --------------------------------------------------------------------------- #
# Table extraction
# --------------------------------------------------------------------------- #
def _iter_tables(page: str) -> Iterable[tuple[str, list[list[str]]]]:
    """Yield ``(table_html, rows)`` for every ``<table>`` on the page."""
    for match in re.finditer(r"<table\b.*?</table>", page, re.DOTALL | re.IGNORECASE):
        table_html = match.group(0)
        rows = [
            [_clean_text(cell) for cell in _CELL_RE.findall(row_html)]
            for row_html in _ROW_RE.findall(table_html)
        ]
        rows = [row for row in rows if any(cell for cell in row)]
        if rows:
            yield table_html, rows


def _locate(lines: list[str], needle: str) -> tuple[int, str]:
    """Return ``(1-based line number, line text)`` of the first line containing needle."""
    probe = needle.strip()
    if not probe:
        return 0, ""
    for index, line in enumerate(lines, start=1):
        if probe in line:
            return index, line
    return 0, ""


def _cell_index(headers: list[str], predicate) -> int | None:
    for index, header in enumerate(headers):
        if predicate(header.lower()):
            return index
    return None


def _records_from_table(
    *,
    table_index: int,
    headers: list[str],
    rows: list[list[str]],
    lines: list[str],
    page_url: str,
    source_id: str,
    default_agent: str,
    attribution: dict[str, str],
    page_text: str,
) -> list[dict[str, Any]]:
    """Convert one table into vendor records.

    Two layouts are understood:

    *   **score-in-row** -- a header column is the benchmark and another the
        score (``Benchmark | Score``).
    *   **models-in-columns** -- the first column is the metric and each further
        column is a model (Anthropic-style ``... | Opus 5.5 | Sonnet 5.5``).
    """
    protocol = PROTOCOL_TERMINAL_BENCH_4_1 if _declares_official_41(page_text) else ""
    records: list[dict[str, Any]] = []

    benchmark_col = _cell_index(headers, lambda h: "benchmark" in h or "eval" in h)
    score_col = _cell_index(
        headers, lambda h: any(word in h for word in ("score", "accuracy", "rate", "result", "%"))
    )

    # score-in-row layout: one row per model, the metric named in a cell.
    if score_col is not None and benchmark_col is not None:
        for row_index, row in enumerate(rows):
            if len(row) <= max(benchmark_col, score_col):
                continue
            metric = row[benchmark_col]
            if not _OFFICIAL_PROTOCOL_RE.search(metric):
                continue
            score, status = _parse_score(row[score_col])
            if status == "non_numeric":
                # Keep the row so a human sees it, but flag it: never coerce.
                pass
            model_index = 0
            for index, header in enumerate(headers):
                if "model" in header and index != benchmark_col:
                    model_index = index
                    break
            record = _build_record(
                model=row[model_index],
                agent=default_agent,
                score=score,
                score_status=status,
                raw_score=row[score_col],
                effort=None,
                model_date=None,
                protocol=protocol,
                attribution=attribution,
                page_url=page_url,
                source_id=source_id,
                table_index=table_index,
                row_index=row_index,
                lines=lines,
                needle=metric,
            )
            if record is not None:
                records.append(record)
        return records

    # models-in-columns layout
    model_columns = []
    for index, header in enumerate(headers):
        if index == 0 or not header:
            continue
        if any(word in header.lower() for word in ("score", "accuracy", "rate")):
            continue
        if _EFFORT_RE.fullmatch(header.lower()):
            continue
        model_columns.append(index)
    if not model_columns:
        return records

    for row_index, row in enumerate(rows):
        if not row:
            continue
        metric = row[0]
        if not _OFFICIAL_PROTOCOL_RE.search(metric):
            continue  # another benchmark's row: never read as 4.1
        if _declares_other_version(metric):
            continue  # e.g. "Terminal-Bench-Science 0.1"
        # One record per model column is present in this row.
        for model_column in model_columns:
            if model_column >= len(row):
                continue
            cell = row[model_column]
            score, status = _parse_score(cell)
            if status == "non_numeric":
                # Prose / unreadable cell: keep it visible but flagged.
                pass
            header = headers[model_column]
            model = _EFFORT_RE.sub("", header).strip(" ()-")
            record = _build_record(
                model=model,
                agent=default_agent,
                score=score,
                score_status=status,
                raw_score=cell,
                effort=_effort_from(header) or _effort_from(metric),
                model_date=None,
                protocol=protocol,
                attribution=attribution,
                page_url=page_url,
                source_id=source_id,
                table_index=table_index,
                row_index=row_index,
                lines=lines,
                needle=metric,
                column=model_column,
                column_header=header,
            )
            if record is not None:
                records.append(record)
    return records


def _build_record(
    *,
    model: str,
    agent: str,
    score: float | None,
    score_status: str,
    raw_score: str,
    effort: str | None,
    model_date: str | None,
    protocol: str,
    attribution: dict[str, str],
    page_url: str,
    source_id: str,
    table_index: int,
    row_index: int,
    lines: list[str],
    needle: str,
    column: int | None = None,
    column_header: str = "",
) -> dict[str, Any] | None:
    model = _clean_text(model)
    if not model:
        return None  # a row without a model cannot be reported at all

    line_number, line_text = _locate(lines, needle)
    locator = (
        f"{source_id}#table={table_index};row={row_index}"
        + (f";col={column};column_header={column_header}" if column is not None else "")
        + f";line={line_number};field=terminal-bench-4.1"
    )

    review: list[str] = []
    if not agent:
        review.append(REVIEW_MISSING_AGENT)
    if not protocol:
        review.append(REVIEW_MISSING_PROTOCOL)
    if model_date is None:
        review.append(REVIEW_MISSING_MODEL_DATE)
    if score_status == "not_reported":
        review.append(REVIEW_NOT_REPORTED)
    elif score_status != "percent":
        review.append(REVIEW_NON_NUMERIC)
    if attribution.get("kind") != "vendor":
        review.append(REVIEW_THIRD_PARTY)

    return {
        "benchmark": BENCHMARK,
        "model": model,
        "agent": _clean_text(agent),
        "score": score,
        "source_kind": SOURCE_KIND,
        "source_url": page_url,
        "locator": locator,
        "effort": effort or None,
        "model_date": model_date,
        "protocol": protocol,
        "raw_score": _clean_text(raw_score),
        "score_status": score_status,
        "attribution": dict(attribution),
        "review": review,
        "line_text": line_text,
    }


def _find_release_dates(lines: list[str]) -> str | None:
    """Return the first ISO date published on a 'released' line, if unambiguous."""
    for line in lines:
        if _RELEASE_ROW_RE.search(line):
            match = _DATE_RE.search(line)
            if match:
                parsed = _parse_iso_date(match.group(0))
                if parsed:
                    return parsed
    return None


# --------------------------------------------------------------------------- #
# Public parsing entry point
# --------------------------------------------------------------------------- #
def parse_release_page(
    page: str,
    *,
    source_url: str,
    source_id: str = "custom",
    default_agent: str = "",
    attribution: dict[str, str] | None = None,
    expect_official_41: bool = True,
) -> list[dict[str, Any]]:
    """Parse a vendor release page / model card into vendor records.

    Raises :class:`ObservedSourceError` when the page names no Terminal-Bench
    4.1 table at all (rather than returning an empty list that looks like
    "the vendor reported nothing").

    Pages that mention **only another Terminal-Bench version** raise as well: a
    4.0 table must never be silently reported as 4.1.
    """
    if not isinstance(page, str) or not page.strip():
        raise ObservedSourceError(f"{source_url}: empty vendor page")

    lines = _plain_lines(page)
    page_text = "\n".join(lines)

    if not expect_official_41:
        raise ObservedSourceError(
            f"{source_url}: whitelist expects a different benchmark version"
        )

    # Version selection is per *row*, not per page: vendor model cards routinely
    # list TB 4.1 next to TB-Science and TB 4.0.  Only the page-level verdict
    # (does any 4.1 figure exist at all?) depends on the whole text.
    page_mentions_41 = bool(_OFFICIAL_PROTOCOL_RE.search(page_text))
    page_mentions_other = _declares_other_version(page_text)
    if not page_mentions_41:
        if page_mentions_other:
            raise ObservedSourceError(
                f"{source_url}: page names another Terminal-Bench version, not 4.1"
            )
        raise ObservedSourceError(
            f"{source_url}: page does not name Terminal-Bench 4.1"
        )

    page_attribution = attribution or _classify_attribution(page_text)
    release_date = _find_release_dates(lines)

    records: list[dict[str, Any]] = []
    for table_index, (_table_html, rows) in enumerate(_iter_tables(page)):
        headers = [cell.lower() for cell in rows[0]]
        body = rows[1:] if len(rows) > 1 else []
        if not body:
            continue
        records.extend(
            _records_from_table(
                table_index=table_index,
                headers=rows[0],
                rows=body,
                lines=lines,
                page_url=source_url,
                source_id=source_id,
                default_agent=default_agent,
                attribution=page_attribution,
                page_text=page_text,
            )
        )

    if not records:
        raise ObservedSourceError(
            f"{source_url}: names Terminal-Bench 4.1 but no structured table row "
            "could be read"
        )
    for record in records:
        if record["model_date"] is None and release_date:
            record["model_date"] = release_date
            record["review"] = [code for code in record["review"] if code != REVIEW_MISSING_MODEL_DATE]
    return records


# --------------------------------------------------------------------------- #
# Transport + public entry point
# --------------------------------------------------------------------------- #
def _http_get_text(url: str, timeout: float = REQUEST_TIMEOUT_SECONDS) -> str:
    """GET a whitelisted vendor page.  Raises :class:`ObservedSourceError`."""
    request = urllib.request.Request(  # noqa: S310 - https allowlisted host
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            status = getattr(response, "status", None) or response.getcode()
            if status != 200:
                raise ObservedSourceError(f"{url} returned HTTP {status} instead of 200")
            raw = response.read()
    except ObservedSourceError:
        raise
    except urllib.error.HTTPError as exc:
        raise ObservedSourceError(f"{url} returned HTTP {exc.code} ({exc.reason})") from exc
    except urllib.error.URLError as exc:
        raise ObservedSourceError(f"{url} request failed: {exc.reason}") from exc
    except OSError as exc:
        raise ObservedSourceError(f"{url} request failed: {exc}") from exc
    return raw.decode("utf-8", errors="replace")


def describe() -> dict[str, Any]:
    """Report the whitelist state and why live collection is empty."""
    return {
        "adapter": "observed_vendors",
        "source_kind": SOURCE_KIND,
        "benchmark": BENCHMARK,
        "configured_sources": len(DEFAULT_SOURCES),
        "status": "no_verified_vendor_source" if not DEFAULT_SOURCES else "configured",
        "reason": (
            "no vendor-owned publication with a structured Terminal-Bench 4.1 "
            "figure could be verified; official leaderboard data is collected "
            "by observed_harbor instead"
            if not DEFAULT_SOURCES
            else "whitelisted vendor sources configured"
        ),
        "attributions": dict(ATTRIBUTIONS),
    }


def fetch(sources: Iterable[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Read whitelisted vendor release pages and return TB 4.1 records.

    With the shipped whitelist this returns ``[]`` -- explicitly, not as an
    error -- because no verified vendor source exists yet.  Configured sources
    that fail always raise: partial success is never reported as success.
    """
    whitelist = DEFAULT_SOURCES if sources is None else tuple(sources)
    records: list[dict[str, Any]] = []
    failures: list[str] = []

    for source in whitelist:
        source_url = str(source["url"])
        try:
            page = _http_get_text(source_url)
            records.extend(
                parse_release_page(
                    page,
                    source_url=source_url,
                    source_id=str(source.get("id", "custom")),
                    default_agent=str(source.get("default_agent", "")),
                    attribution=source.get("attribution"),
                )
            )
        except ObservedSourceError as exc:
            failures.append(str(exc))

    if failures:
        raise ObservedSourceError("observed vendor source failed: " + " | ".join(failures))
    return _sorted(records)


def _sorted(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        records,
        key=lambda r: (
            r["model"].lower(),
            r["agent"].lower(),
            r["effort"] or "",
            -(r["score"] if r["score"] is not None else -1.0),
        ),
    )