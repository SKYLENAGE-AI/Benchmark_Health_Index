"""Read-only adapter for Datacurve's official **DeepSWE** public score boards.

What this module reads
----------------------
Only the **public aggregate** leaderboard artifacts that Datacurve publishes for
its own DeepSWE benchmark, on ``https://deepswe.datacurve.ai``:

*   ``/artifacts/v1.1/leaderboard-live.json`` -- the machine-readable board that
    the official leaderboard page itself loads (the page ships it as a
    React-Query *artifact* and renders the table from it);
*   ``/artifacts/v1/leaderboard.json`` -- the frozen, serialized board for the
    legacy ``v1`` release (upstream ``scope``: "Full May 13 DeepSWE Pier job").

These documents are aggregates: one row per evaluated configuration with a pass
rate, pass/task counts and a confidence interval.  **No task statement,
prompt, test, patch or solution is read, stored or emitted.**  The DeepSWE task
corpus (``/artifacts/*/tasks.json``) is deliberately not a source, and any
document that looks like it carries task content is refused.

What this module deliberately does not read
-------------------------------------------
*   **R2E-Gym / Together AI "DeepSWE" training datasets** (e.g.
    ``R2E-Gym/DeepSWE-Preview`` and its Together-hosted mirror).  Those are a
    different project's *training/task* repositories, not Datacurve's benchmark,
    and they publish no official aggregate score board.  Nothing outside the
    ``deepswe.datacurve.ai`` origin can be fetched through this module.
*   Third-party re-publications of DeepSWE numbers (Klu, Epoch AI, benchlm,
    datacamp, lab blog posts, ...): they re-rank, re-round, mix harnesses or
    drop rows, so they are not the official aggregate board.
*   Benchmark task code, environments, verifiers, exploits or attack
    instructions.  There is no code path here that retrieves such content.

Contract
--------
::

    SOURCES: tuple[dict, ...]
        # each entry: {"id", "benchmark", "protocol", "url", "fetch"}
    source["fetch"]() -> list[dict]   # records for exactly one version

Every returned record::

    {
        "benchmark":      "DeepSWE v1.1" | "DeepSWE v1",
        "protocol":       "deepswe-v1.1-official" | "deepswe-v1-official",
        "model":          <str>,  upstream model slug, e.g. "claude-opus-5"
        "agent":          <str>,  upstream harness when it is the documented
                                  official harness (mini-swe-agent), else ""
        "effort":         <str>,  upstream reasoning_effort, else ""
        "configuration":  <str>,  upstream config id + scoring unit
        "score":          <float>, pass@1 as a percentage in 0..100
        "source_url":     <str>,  https URL of the artifact
        "locator":        <str>,  "<source>#field=pass_at_1;row=<i>;config=<id>[;cell=70%]"
        "raw_score":      <float>, untouched upstream ``pass_at_1`` (0..1)
        "multi_model":    <bool>, present only when True
        # fields needed to read the number correctly:
        # metric (always "pass@1"), score_status ("percent"), scoring_unit,
        # harness (upstream string) and harness_source ("board"|"config_id")
        # optional audit fields, straight from the board:
        # pass_at_4, ci95_half_width_pct, ci_method, n_passed, n_attempted,
        # n_tasks_attempted, n_runs, provider, benchmark_generated_at,
        # board_n_tasks, review
    }

Unit handling
-------------
Upstream publishes ``pass_at_1`` as a fraction (``0.7411...``).  ``score`` is
that fraction as a percentage, **cross-checked against the published
``n_passed``/``n_attempted`` counts**, so a unit change upstream fails loudly
instead of publishing a 0.74% "score".  ``raw_score`` keeps the untouched
fraction.

Only the documented official harness becomes an ``agent``
---------------------------------------------------------
The DeepSWE methodology states: "Every run uses mini-swe-agent ... We hold it
fixed across every model so the leaderboard reflects model capability, not the
scaffolding around it." (https://deepswe.datacurve.ai/blog/deepswe, verified
2026-12-06).  A row whose upstream ``harness`` is that documented harness gets
``agent`` filled in; any other harness string leaves ``agent`` empty and is
flagged -- it is never guessed or silently treated as the official harness.
The legacy v1 frozen board carries no harness field at all, so its ``agent`` is
empty and flagged rather than inferred from the config id alone.

Fail safe
---------
Transport errors, non-200 status, oversize or non-JSON bodies, unexpected shape,
a board that is not an aggregate leaderboard, a task-set size that disagrees
with the registered version, a pass rate that is not a 0..1 fraction, a rate
that disagrees with its own counts, or a frozen board that drifted from its
announcement -- all raise :class:`DeepSWESourceError`.  Nothing is written,
nothing is cached, there is no fallback source, and no partial result is ever
returned: a failure cannot masquerade as "everyone scored zero".

Versions are never mixed: ``v1`` and ``v1.1`` share the 113-task corpus but use
different execution and grading (https://deepswe.datacurve.ai/blog/deepswe-v1-1),
so each is a separate whitelisted source with its own benchmark/protocol label,
and every artifact is verified to belong to the version it is registered under.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any

__all__ = [
    "ORIGIN",
    "OFFICIAL_HARNESSES",
    "SOURCES",
    "DeepSWESourceError",
    "describe",
    "fetch",
    "fetch_source",
    "get_source",
    "parse_board",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
#: The only origin this adapter may contact: Datacurve's own DeepSWE site.
ORIGIN = "https://deepswe.datacurve.ai"

#: Harnesses Datacurve documents as *the* official one, keyed by the exact
#: upstream spelling (case-insensitive).  Anything else is not an ``agent``.
OFFICIAL_HARNESSES: dict[str, str] = {
    "mini-swe-agent": (
        "Every run uses mini-swe-agent, the harness the SWE-bench authors built. "
        "We hold it fixed across every model so the leaderboard reflects model "
        "capability, not the scaffolding around it."
    ),
}

USER_AGENT = (
    "BHI-Observed-DeepSWE/1.0 (+read-only public aggregate leaderboard adapter; "
    "benchmark-health-index)"
)
REQUEST_TIMEOUT_SECONDS = 25.0
MAX_PAYLOAD_BYTES = 4 * 1024 * 1024  # boards are ~100 KB; guard runaway bodies.
#: Allowed gap (percentage points) between the published pass@1 and its own
#: ``n_passed``/``n_attempted`` counts, per scoring rule.  The v1.1 board
#: publishes pass@1 == n_passed/n_attempted to the last digit; the legacy v1
#: board's unit text says pass@1 is "macro-aggregated across runs", so it may
#: legitimately differ from the pooled count ratio by a fraction of a point.
#: Anything beyond that still means a unit change or corruption.
COUNT_TOLERANCE_PCT = {"exact_counts": 0.05, "macro_averaged": 1.0}
#: Tolerance between a published whole-percent figure and the exact pass@1.
SNAPSHOT_TOLERANCE_PCT = 1.0

#: Markers of benchmark *task content* rather than aggregate scores.
_TASK_CONTENT_HINTS = (
    "prompt_characters",
    "base_commit_hash",
    "display_description",
    "problem_title",
    "test_patch",
    "gold_patch",
)

REVIEW_UNKNOWN_HARNESS = "harness_not_documented_official"
REVIEW_HARNESS_FROM_CONFIG_ID = "harness_inferred_from_config_id"
REVIEW_INCOMPLETE_TASK_SET = "incomplete_task_set"

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_OTHER_VERSION_RE = re.compile(
    r"deep[\s\u2010-\u2015-]*swe(?:[\s\u2010-\u2015-]*v)?[\s-]*v?(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_CONFIG_EFFORT_RE = re.compile(r"_(xhigh|high|medium|low|max|minimal|none)$", re.IGNORECASE)


class DeepSWESourceError(RuntimeError):
    """Raised when an official DeepSWE artifact cannot be read or trusted."""


# --------------------------------------------------------------------------- #
# Version registry
# --------------------------------------------------------------------------- #
def _make_source(
    *,
    source_id: str,
    benchmark: str,
    protocol: str,
    version: str,
    url: str,
    n_tasks: int,
    released: str,
    method: str,
    notes: str,
    scoring: str,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one whitelisted source whose ``fetch`` reads exactly that version."""

    def fetch() -> list[dict[str, Any]]:
        return fetch_source(source_id)

    return {
        "id": source_id,
        "benchmark": benchmark,
        "protocol": protocol,
        "url": url,
        "fetch": fetch,
        # ---- provenance metadata (not part of the fetch contract) -------- #
        "version": version,
        "n_tasks": n_tasks,
        "released": released,
        "method": method,
        "notes": notes,
        "scoring": scoring,
        "snapshot": snapshot,
    }


#: Whitelisted official DeepSWE aggregate boards -- one entry per version.
#:
#: Both URLs were verified live (HTTP 200, ``application/json``) on 2026-12-06;
#: the v1.1 board reported ``generated_at`` 2026-09-22 and ``n_tasks_in_set``
#: 113 with 70 configuration rows, the v1 board 16 rows.  Each version was
#: verified separately and is labelled separately.
SOURCES: tuple[dict[str, Any], ...] = (
    _make_source(
        source_id="datacurve_deepswe_v1_1",
        benchmark="DeepSWE v1.1",
        protocol="deepswe-v1.1-official",
        version="v1.1",
        url=f"{ORIGIN}/artifacts/v1.1/leaderboard-live.json",
        n_tasks=113,
        released="2026-06-14",
        method="pass@1 (attempt pass rate over scored rollouts)",
        scoring="exact_counts",
        notes=(
            "Official DeepSWE v1.1 aggregate board (same 113 tasks as v1 with "
            "updated execution and grading). Board rows are the best effort "
            "level per model; several models also appear at lower effort levels "
            "as separate configurations. Never merged with v1."
        ),
    ),
    _make_source(
        source_id="datacurve_deepswe_v1",
        benchmark="DeepSWE v1",
        protocol="deepswe-v1-official",
        version="v1",
        url=f"{ORIGIN}/artifacts/v1/leaderboard.json",
        n_tasks=113,
        released="2026-05-26",
        method="pass@1 (attempt pass rate over scored rollouts, macro-averaged across runs)",
        scoring="macro_averaged",
        notes=(
            "Legacy official DeepSWE v1 frozen board (scope: 'Full May 13 DeepSWE "
            "Pier job'). Rows carry no harness field: the harness is recovered "
            "only from the config id prefix and flagged as inferred. Labelled as "
            "v1, never as v1.1."
        ),
        # Published on the v1 announcement post (snapshot from publication,
        # May 26, 2026): gpt-5.5 [xhigh] = 70%.  Used only to detect drift of the
        # frozen board against its own announcement.
        snapshot={"model": "gpt-5-5", "effort": "xhigh", "score": 70.0},
    ),
)


def get_source(source_id: str) -> dict[str, Any]:
    """Return the whitelisted entry for ``source_id``; raise if unknown."""
    for entry in SOURCES:
        if entry["id"] == source_id:
            return entry
    known = ", ".join(entry["id"] for entry in SOURCES) or "(none)"
    raise DeepSWESourceError(f"unknown DeepSWE source {source_id!r}; configured sources: {known}")


# --------------------------------------------------------------------------- #
# Transport -- one unauthenticated GET, nothing written
# --------------------------------------------------------------------------- #
def _http_get_json(url: str, *, timeout: float = REQUEST_TIMEOUT_SECONDS, opener=None) -> Any:
    """``GET`` a whitelisted HTTPS artifact and return its decoded JSON."""
    if not isinstance(url, str) or not url.startswith("https://"):
        raise DeepSWESourceError(f"{url!r}: refusing to fetch a non-HTTPS URL")
    request = urllib.request.Request(  # noqa: S310 - https allowlisted origin
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        method="GET",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=timeout) as response:  # noqa: S310
            status = getattr(response, "status", None) or response.getcode()
            if status != 200:
                raise DeepSWESourceError(f"{url} returned HTTP {status} instead of 200")
            # Redirects are followed by urllib; refuse any that leave the
            # official origin.  Only checked when the response exposes its URL.
            final_url = response.geturl() if hasattr(response, "geturl") else None
            if isinstance(final_url, str) and final_url and not final_url.startswith(f"{ORIGIN}/"):
                raise DeepSWESourceError(f"{url} redirected off the official origin ({final_url!r})")
            raw = response.read(MAX_PAYLOAD_BYTES + 1)
    except DeepSWESourceError:
        raise
    except urllib.error.HTTPError as exc:
        raise DeepSWESourceError(f"{url} returned HTTP {exc.code} ({exc.reason})") from exc
    except urllib.error.URLError as exc:
        raise DeepSWESourceError(f"{url} request failed: {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise DeepSWESourceError(f"{url} request failed: {exc}") from exc

    if len(raw) > MAX_PAYLOAD_BYTES:
        raise DeepSWESourceError(f"{url} exceeded {MAX_PAYLOAD_BYTES} bytes; refusing to parse it")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DeepSWESourceError(f"{url} returned a non-JSON payload: {exc}") from exc


# --------------------------------------------------------------------------- #
# Shape helpers -- every deviation raises instead of being papered over
# --------------------------------------------------------------------------- #
def _require_mapping(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DeepSWESourceError(
            f"unexpected DeepSWE payload: {what} is {type(value).__name__}, expected object"
        )
    return value


def _require_list(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise DeepSWESourceError(
            f"unexpected DeepSWE payload: {what} is {type(value).__name__}, expected array"
        )
    return value


def _clean_text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _number(value: Any) -> float | None:
    """Return a finite float, else ``None`` (booleans are not numbers here)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    if number is None or number != int(number):
        return None
    return int(number)


def _iso_day(value: Any) -> str | None:
    """Return ``YYYY-MM-DD`` for an ISO timestamp or date, else ``None``."""
    text = _clean_text(value)
    if len(text) < 10 or not _ISO_DATE_RE.match(text[:10]):
        return None
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None


def _versions_in(text: str) -> set[str]:
    """Every DeepSWE version mentioned in ``text``, normalised to ``v1``/``v1.1``."""
    return {"v" + match.group(1) for match in _OTHER_VERSION_RE.finditer(text or "")}


def _declares_version(text: str, version: str) -> bool:
    """True when ``text`` names ``version`` and no other DeepSWE version."""
    named = _versions_in(text)
    return version in named and named <= {version}


def _harness_from_config(config: str, official: dict[str, str]) -> str:
    """Recover a harness name from a config id such as ``mini_swe_agent_<model>``."""
    tokens = [token for token in re.split(r"[_\-]+", config.lower()) if token]
    joined = "_".join(tokens)
    for name in official:
        candidate = name.replace("-", "_")
        if joined == candidate or joined.startswith(f"{candidate}_"):
            return name
    return ""


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _check_aggregate_only(document: Any, label: str) -> None:
    """Refuse a document that carries benchmark task statements/tests/patches."""
    probe = json.dumps(document, ensure_ascii=False).lower()
    for hint in _TASK_CONTENT_HINTS:
        if hint in probe:
            raise DeepSWESourceError(
                f"{label}: payload carries benchmark task content ({hint!r}); "
                "this adapter reads aggregate score boards only"
            )


def _board_rows(document: Any, label: str) -> tuple[dict[str, Any], list[Any]]:
    root = _require_mapping(document, "response document")
    board = root
    nested = root.get("leaderboard")
    if "rows" not in root and isinstance(nested, dict):
        board = nested
    if "rows" not in board:
        raise DeepSWESourceError(f"{label}: no aggregate 'rows' array; not a DeepSWE leaderboard board")
    return board, _require_list(board.get("rows"), "rows")


def _record(
    row: dict[str, Any],
    *,
    index: int,
    source: dict[str, Any],
    url: str,
    generated_on: str | None,
) -> dict[str, Any]:
    label = f"{url} rows[{index}]"
    model = _clean_text(row.get("model"))
    if not model:
        raise DeepSWESourceError(f"{label} has no model; refusing to invent an identity")

    effort = _clean_text(row.get("reasoning_effort"))
    config = _clean_text(row.get("config"))
    provider = _clean_text(row.get("provider"))

    review: list[str] = []
    harness = _clean_text(row.get("harness"))
    harness_source = "board" if harness else ""
    if not harness and config:
        # Legacy rows name the harness only inside the config id: accept it, but
        # record that the board itself did not state it.
        harness = _harness_from_config(config, OFFICIAL_HARNESSES)
        harness_source = "config_id" if harness else ""
    documented = next(
        (name for name in OFFICIAL_HARNESSES if harness and name.casefold() == harness.casefold()),
        "",
    )
    agent = documented
    if not documented:
        # Unknown or absent harness: keep the fact, never promote it to agent.
        review.append(REVIEW_UNKNOWN_HARNESS)
    elif harness_source == "config_id":
        review.append(REVIEW_HARNESS_FROM_CONFIG_ID)

    if not effort and config:
        # ``..._xhigh`` / ``..._medium`` suffix of the legacy config id.
        match = _CONFIG_EFFORT_RE.search(config)
        if match:
            effort = match.group(1)

    raw_score = _number(row.get("pass_at_1"))
    if raw_score is None:
        raw_score = _number(row.get("pass_rate"))
    if raw_score is None:
        raise DeepSWESourceError(f"{label} ({config or model}) has no numeric pass@1")
    if not 0.0 <= raw_score <= 1.0:
        raise DeepSWESourceError(
            f"{label} ({config or model}): pass@1 {raw_score!r} is not a 0..1 fraction"
        )
    score = 100.0 * raw_score

    # The published counts must agree with the published fraction: this is what
    # catches a unit change or a corrupted row before it looks like a score.
    n_passed, n_attempted = _integer(row.get("n_passed")), _integer(row.get("n_attempted"))
    tolerance = COUNT_TOLERANCE_PCT[source["scoring"]]
    if n_passed is not None and n_attempted:
        counted = 100.0 * n_passed / n_attempted
        if abs(counted - score) > tolerance:
            raise DeepSWESourceError(
                f"{label} ({config or model}): pass@1 {raw_score!r} disagrees with "
                f"n_passed/n_attempted ({n_passed}/{n_attempted} = {counted:.2f}%)"
            )
    n_tasks_attempted = _integer(row.get("n_tasks_attempted"))
    if n_tasks_attempted is not None and n_tasks_attempted != source["n_tasks"]:
        # A partial task set is reported and retained, but disclosed: its rate is
        # not comparable with a full 113-task run.
        review.append(REVIEW_INCOMPLETE_TASK_SET)

    row_key = config or "|".join(part for part in (model, documented or harness, effort) if part)
    locator = f"{source['id']}#field=pass_at_1;row={index}"
    if row_key:
        locator += f";config={row_key}"

    snapshot = source.get("snapshot")
    if isinstance(snapshot, dict) and snapshot.get("model") == model and snapshot.get("effort") == effort:
        published = float(snapshot["score"])
        if abs(round(score) - published) > SNAPSHOT_TOLERANCE_PCT:
            raise DeepSWESourceError(
                f"{label}: {model} [{effort}] is {score:.2f}% but the release announcement "
                f"published {published:.0f}%; the frozen board drifted"
            )
        locator += f";cell={published:.0f}%"

    record: dict[str, Any] = {
        "benchmark": source["benchmark"],
        "protocol": source["protocol"],
        "model": model,
        "agent": agent,
        "effort": effort,
        "configuration": f"{config};scoring=pass@1" if config else "scoring=pass@1",
        "score": score,
        "source_url": url,
        "locator": locator,
        "raw_score": raw_score,
        "score_status": "percent",
        "metric": "pass@1",
        "scoring_unit": "pass@1",
        "benchmark_generated_at": generated_on,
        "board_n_tasks": source["n_tasks"],
    }
    if harness:
        record["harness"] = harness
        record["harness_source"] = harness_source
    if provider:
        record["provider"] = provider
    for key in ("n_passed", "n_attempted", "n_tasks_attempted", "n_runs"):
        value = _integer(row.get(key))
        if value is not None:
            record[key] = value
    pass_at_4 = _number(row.get("pass_at_4"))
    if pass_at_4 is not None and 0.0 <= pass_at_4 <= 1.0:
        record["pass_at_4"] = 100.0 * pass_at_4
    ci_half = _number(row.get("ci_half"))
    if ci_half is not None and 0.0 <= ci_half <= 1.0:
        record["ci95_half_width_pct"] = 100.0 * ci_half
    ci_method = _clean_text(row.get("ci_method"))
    if ci_method:
        record["ci_method"] = ci_method
    if review:
        record["review"] = review
    return record


def parse_board(
    document: Any,
    *,
    source: dict[str, Any] | None = None,
    source_id: str | None = None,
    benchmark: str | None = None,
    protocol: str | None = None,
    version: str | None = None,
    n_tasks: int | None = None,
    url: str | None = None,
) -> list[dict[str, Any]]:
    """Validate one official artifact and return its records.

    ``source`` is a :data:`SOURCES` entry; the keyword arguments override or
    substitute its identity (used by tests and by callers holding their own
    whitelist).  Raises :class:`DeepSWESourceError` on any deviation.
    """
    if source is not None:
        source_id = source["id"] if source_id is None else source_id
        benchmark = source["benchmark"] if benchmark is None else benchmark
        protocol = source["protocol"] if protocol is None else protocol
        version = source["version"] if version is None else version
        n_tasks = source["n_tasks"] if n_tasks is None else n_tasks
        url = source["url"] if url is None else url
    if not version:
        raise DeepSWESourceError("a DeepSWE board can only be parsed for an explicit version")
    if not n_tasks:
        raise DeepSWESourceError("a DeepSWE board can only be parsed with the version's task count")
    label = url or source_id or "DeepSWE board"

    _check_aggregate_only(document, label)
    board, rows = _board_rows(document, label)

    set_size = _integer(board.get("n_tasks_in_set"))
    if set_size is None:
        set_size = _integer(_require_mapping(document, "response document").get("n_tasks_in_set"))
    if set_size is not None and set_size != int(n_tasks):
        raise DeepSWESourceError(
            f"{label}: board covers {set_size} tasks but {version} is registered with {n_tasks}; "
            "refusing to mix benchmark versions"
        )
    if not rows:
        raise DeepSWESourceError(f"{label}: aggregate board is empty")

    # If the board's own ``scope`` names a version, it must be the version the
    # source is registered under: a v1.1 artifact fetched as v1 would otherwise
    # be relabelled silently.  A scope that names no version (both official
    # boards describe the job run, not the version) is accepted -- the task-count
    # check above still binds it -- but a scope naming another version is not.
    scope = _clean_text(board.get("scope")) or _clean_text(
        _require_mapping(document, "response document").get("scope")
    )
    named = _versions_in(scope)
    if named and not _declares_version(scope, version):
        raise DeepSWESourceError(
            f"{label}: board scope names {sorted(named)} but the source "
            f"is registered as {version}; refusing to mix benchmark versions"
        )

    generated_on = _iso_day(board.get("generated_at")) or _iso_day(
        _require_mapping(document, "response document").get("generated_at")
    )
    identity = {
        "id": source_id or f"deepswe_{version}",
        "benchmark": benchmark or f"DeepSWE {version}",
        "protocol": protocol or f"deepswe-{version}-official",
        "n_tasks": int(set_size or n_tasks),
        "snapshot": source.get("snapshot") if source else None,
        "scoring": (source.get("scoring") if source else None) or "exact_counts",
    }
    records = []
    for index, row in enumerate(rows):
        row_map = _require_mapping(row, f"rows[{index}]")
        records.append(_record(row_map, index=index, source=identity, url=url or "", generated_on=generated_on))
    return records


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #
def fetch_source(
    source_id: str,
    *,
    url: str | None = None,
    version: str | None = None,
    n_tasks: int | None = None,
    protocol: str | None = None,
    benchmark: str | None = None,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
    opener=None,
) -> list[dict[str, Any]]:
    """Fetch and parse one version's official aggregate board."""
    entry = get_source(source_id)
    target = entry["url"] if url is None else url
    if not isinstance(target, str) or not target.startswith(f"{ORIGIN}/"):
        raise DeepSWESourceError(
            f"{source_id}: {target!r} is not an artifact on {ORIGIN}; "
            "this adapter reads only the official DeepSWE origin"
        )
    document = _http_get_json(target, timeout=timeout, opener=opener)
    return parse_board(
        document,
        source=entry,
        url=target,
        version=entry["version"] if version is None else version,
        n_tasks=entry["n_tasks"] if n_tasks is None else n_tasks,
        protocol=entry["protocol"] if protocol is None else protocol,
        benchmark=entry["benchmark"] if benchmark is None else benchmark,
    )


def fetch(source_id: str | None = None) -> list[dict[str, Any]]:
    """Read the official DeepSWE aggregate board(s).

    ``fetch()`` reads every whitelisted version in :data:`SOURCES`; each record
    keeps its own ``benchmark``/``protocol``, so versions are never averaged.
    ``fetch("<id>")`` reads one version only -- usually what you want, because it
    keeps that version's availability honest.

    Raises :class:`DeepSWESourceError` on any failure; never returns a silently
    truncated or partly parsed board.
    """
    entries = SOURCES if source_id is None else (get_source(source_id),)
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for entry in entries:
        try:
            records.extend(entry["fetch"]())
        except DeepSWESourceError as exc:
            failures.append(f"{entry['id']}: {exc}")
    if failures:
        raise DeepSWESourceError("official DeepSWE source failed: " + " | ".join(failures))
    return records


def describe() -> dict[str, Any]:
    """Report the whitelist without contacting the network."""
    return {
        "adapter": "observed_deepswe",
        "origin": ORIGIN,
        "configured_sources": len(SOURCES),
        "official_harnesses": sorted(OFFICIAL_HARNESSES),
        "sources": [
            {
                key: entry[key]
                for key in ("id", "benchmark", "protocol", "version", "url", "n_tasks", "released", "method")
            }
            for entry in SOURCES
        ],
    }


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    for _entry in SOURCES:
        try:
            _rows = _entry["fetch"]()
        except DeepSWESourceError as _error:
            print(f"{_entry['id']}: FAILED {_error}")
            continue
        print(f"{_entry['id']}: {len(_rows)} rows")
        for _row in _rows[:3]:
            print(
                f"  {_row['score']:>6.2f}%  {_row['model']:<24} "
                f"{(_row['effort'] or '-'):<7} {_row['agent'] or '(agent not stated)'}"
            )