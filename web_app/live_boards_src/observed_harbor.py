"""Read-only adapter for the **official** Terminal-Bench 4.1 leaderboard.

Purpose
-------
This module fetches the *officially published* Terminal-Bench 4.1 leaderboard
from Harbor Hub and normalises every row into the ``observed score`` contract
used by the BHI platform::

    {"benchmark":      "Terminal-Bench 4.1",
     "model":          <str>,
     "agent":          <str>,
     "score":          <float, 0..100>,
     "source_kind":    "official",
     "source_url":     <str>,
     "locator":        <str>,
     "effort":         <str>,          # optional
     "model_date":     <str>,          # optional (ISO-8601, release date)
     "protocol":       "terminal-bench-4.1-official",
     "score_status":   <str>,          # optional
     "raw_score":      <number>}       # optional

Design constraints
------------------
*   **Read-only.**  The adapter performs unauthenticated ``GET``/``POST`` reads
    against the public Harbor Hub endpoint.  Nothing is written, no account is
    used and no API key is ever sent.
*   **Official source only.**  ``source_kind`` is always ``"official"``: these
    are the numbers the benchmark maintainers publish for their own leaderboard.
    Vendor blog posts / self-reported numbers are deliberately *out of scope*
    for this module (see ``observed_vendors``), so the two never get mixed.
*   **No guessing.**  Model and agent identities come from the leaderboard's own
    ``*_display.label`` fields.  When a source row cannot be attributed to a
    single model/agent pair the row is preserved as raw payload only instead of
    being split or re-labelled (see :func:`_split_identity`).
*   **Fail loudly.**  Transport errors, HTTP errors, malformed JSON and
    unexpected payload shapes raise :class:`HarborSourceError` instead of
    yielding a silently truncated / partially parsed leaderboard.  A caller that
    wants graceful degradation must catch that error explicitly, so an empty
    result can never be mistaken for "this model scored nothing".

Public surface
--------------
``fetch() -> list[dict]``
    The single adapter entry point.

``fetch_leaderboard() -> dict``
    Returns the normalised rows plus non-row provenance
    (``as_of``, ``row_count``, ``leaderboard_id``, ``endpoint``) for auditing.

Ambiguous identities
--------------------
A row whose labels name more than one model/agent (``"A + B"``, ``"A / B"``, a
missing label …) is still returned, because the source really did publish that
score.  Its record keeps the original ``model``, ``agent`` and ``score`` at the
top level and is flagged ``multi_model: True`` so downstream code can retain the
observation without folding it into a per-model series.  Such rows are never
split into guessed component rows.

A *named* multi-model routing system (currently ``Copilot Fusion``, whose own
official documentation says it "routes and orchestrates models at runtime") is
visible as a single leaderboard entry but is likewise flagged ``multi_model``,
so it is never counted as one base model.

``configuration`` is only populated from an explicit upstream
configuration/harness-version field; this leaderboard publishes none, so the key
is normally absent.  ``model_date`` is the source's own "Release Date" column,
never the row's submission timestamp.

Upstream API (verified live 2026-12-06)
---------------------------------------
``POST https://api.harborframework.com/functions/v1/leaderboard-read``

Request body::

    {"package": "terminal-bench/terminal-bench", "name": "4-1-0",
     "page": 1, "page_size": 100}

Response::

    {"leaderboard": {...}, "rows": [...], "pagination": {...}}

The endpoint is documented as public/anonymous in the Harbor docs
(``https://docs.harborframework.com/harbor-hub/leaderboards`` →
"Display a leaderboard on your own website").  Board ``4-1-0`` is titled
"Terminal-Bench 4.1"; its ``rank_by`` is ``metrics.accuracy`` descending.
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Iterable

__all__ = [
    "BENCHMARK",
    "PROTOCOL",
    "SOURCE_KIND",
    "API_ENDPOINT",
    "DATASET_PACKAGE",
    "BOARD_NAME",
    "BOARD_TITLE",
    "PUBLIC_PAGE_URL",
    "HarborSourceError",
    "fetch",
    "fetch_leaderboard",
]

# --------------------------------------------------------------------------- #
# Constants — the officially published artefacts
# --------------------------------------------------------------------------- #
BENCHMARK = "Terminal-Bench 4.1"
PROTOCOL = "terminal-bench-4.1-official"
SOURCE_KIND = "official"

HUB_ORIGIN = "https://hub.harborframework.com"
API_ORIGIN = "https://api.harborframework.com"

#: Public, anonymous read endpoint documented under Harbor Hub → Leaderboards.
API_ENDPOINT = f"{API_ORIGIN}/functions/v1/leaderboard-read"

#: Registry coordinate of the Terminal-Bench dataset on Harbor Hub.
DATASET_PACKAGE = "terminal-bench/terminal-bench"
DATASET_REF = "latest"

#: Board slug (version tag ``4.1.0``) and its published title.
BOARD_NAME = "4-1-0"
BOARD_TITLE = BENCHMARK

#: Human facing page that renders this board (verified live: 200, board title
#: "Terminal-Bench 4.1" present, 67+ row links).  Note the ``/datasets/`` path
#: segment — ``/orgs/<org>/<name>/latest`` 404s.
PUBLIC_PAGE_URL = (
    f"{HUB_ORIGIN}/orgs/{DATASET_PACKAGE.split('/')[0]}/datasets/"
    f"{DATASET_PACKAGE.split('/')[1]}/{DATASET_REF}"
)

#: Per-row permalink template (falls back to the page when a row id is absent).
ENTRY_URL_TEMPLATE = (
    f"{HUB_ORIGIN}/orgs/{DATASET_PACKAGE.split('/')[0]}/datasets/"
    f"{DATASET_PACKAGE.split('/')[1]}/{DATASET_REF}"
    "/leaderboards/{board}/entries/{entry_id}"
)

USER_AGENT = "BHI-Daily-Platform/1.0 (observed-scores; read-only; +terminal-bench-4.1)"
DEFAULT_TIMEOUT = 20.0
PAGE_SIZE = 100
MAX_PAGES = 25  # hard stop; 70 rows currently => 1 page. Guards runaway pagination.


class HarborSourceError(RuntimeError):
    """Raised when the official Harbor source is unreachable or malformed.

    Callers must treat this as "no data", never as "no scores".
    """


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    opener=None,
) -> Any:
    """``POST`` a JSON body and return the decoded JSON document.

    Any non-2xx status, transport failure or undecodable body raises
    :class:`HarborSourceError`.  ``opener`` is injectable for tests.
    """
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(  # noqa: S310 - fixed https host
        url,
        data=body,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read()
            status = getattr(response, "status", None) or getattr(response, "code", None)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:  # noqa: BLE001 - best-effort diagnostics only
            pass
        raise HarborSourceError(
            f"Harbor API returned HTTP {exc.code} for {url}"
            + (f": {detail}" if detail else "")
        ) from exc
    except urllib.error.URLError as exc:
        raise HarborSourceError(f"Harbor API unreachable ({url}): {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise HarborSourceError(f"Harbor API request failed ({url}): {exc}") from exc

    if status is not None and not 200 <= int(status) < 300:
        raise HarborSourceError(f"Harbor API returned HTTP {status} for {url}")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HarborSourceError(f"Harbor API returned non-JSON payload ({url}): {exc}") from exc


# --------------------------------------------------------------------------- #
# Shape helpers — every deviation raises instead of being papered over
# --------------------------------------------------------------------------- #
def _require_mapping(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HarborSourceError(f"unexpected Harbor payload: {what} is {type(value).__name__}, expected object")
    return value


def _require_list(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise HarborSourceError(f"unexpected Harbor payload: {what} is {type(value).__name__}, expected array")
    return value


def _clean_text(value: Any) -> str | None:
    """Return a trimmed non-empty string, else ``None``."""
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text
    return None


def _label_spec(value: Any) -> tuple[str | None, str | None]:
    """Normalise a ``{"label": ..., "url": ...}`` descriptor.

    Accepts the documented object form and a bare string.  Returns
    ``(label, url)``.  Malformed descriptors yield ``(None, None)`` so the
    caller can decide, rather than raising for a cosmetic field.
    """
    if isinstance(value, str):
        return _clean_text(value), None
    if isinstance(value, dict):
        return _clean_text(value.get("label")), _clean_text(value.get("url"))
    return None, None


def _as_score(value: Any, field: str) -> float:
    """Coerce a leaderboard metric to a finite float in ``[0, 100]``."""
    if isinstance(value, bool) or value is None:
        raise HarborSourceError(f"unexpected Harbor payload: {field} is {value!r}, expected a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise HarborSourceError(f"unexpected Harbor payload: {field} is {value!r}, expected a number") from exc
    if not math.isfinite(number):
        raise HarborSourceError(f"unexpected Harbor payload: {field} is non-finite ({value!r})")
    if number < 0.0 or number > 100.0:
        raise HarborSourceError(f"unexpected Harbor payload: {field} out of range 0..100 ({value!r})")
    return number


def _maybe_score(value: Any) -> Any:
    """Return a raw numeric value untouched, or ``None`` when unusable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return value


def _iso_date(value: Any) -> str | None:
    """Accept ``YYYY-MM-DD`` (documented pattern) and normalise to ISO-8601."""
    text = _clean_text(value)
    if text is None:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Rows whose source label names a multi-model *system*, not one base model
# --------------------------------------------------------------------------- #
# ``Copilot Fusion`` is not a single model: GitHub's own model documentation
# linked from the row states "You select Copilot Fusion in the model picker, but
# you aren't selecting a specific model. You're choosing a system that routes
# and orchestrates models at runtime."
# (https://docs.github.com/en/copilot/concepts/models/copilot-fusion, verified
# 2026-12-06).  Such a row must be preserved but never counted as one base
# model, so it is flagged ``multi_model`` exactly like a composite label.
#
# Each rule is ``(label, url_needle)`` and requires *both* the exact published
# label and a matching official documentation URL, so a future row that merely
# reuses the name with a different provenance is not silently reclassified.
MULTI_MODEL_ROUTING = (
    ("Copilot Fusion", "docs.github.com/en/copilot/concepts/models/"),
)

def _is_known_routing_system(label: str, url: str | None) -> bool:
    """True when the label+documentation URL identify a multi-model system."""
    if url is None:
        return False
    for known_label, url_needle in MULTI_MODEL_ROUTING:
        if label.strip().lower() == known_label.lower() and url_needle in url:
            return True
    return False


def _split_identity(*parts: str) -> bool:
    """Guard against attributing a multi-model / multi-agent row to one identity.

    Harbor rows carry exactly one ``model_display`` and one ``agent_display``.
    If a label encodes several models or agents (``"A + B"``, ``"A / B"``,
    ``"A & B"``, ``"A vs B"``, ``"A or B"``, semicolon-joined ensembles …) we
    must not invent a single-model identity for it.  Such a row is preserved
    with its own score but flagged ``multi_model``.

    Returns ``True`` when the label looks like a single model/agent, ``False``
    when it looks composite.
    """
    text = parts[0]
    if any(marker in text for marker in ("+", "&", " vs ", " vs. ", " VS ", " or ")):
        return False
    if "\n" in text or "; " in text:
        return False
    if "/" in text:
        return False
    return True


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
_OPTIONAL_FIELDS = ("effort", "model_date", "protocol", "score_status", "raw_score")


def _normalise_row(row: dict[str, Any], entry_url: str) -> dict[str, Any] | None:
    """Convert one API row into an observed-score record.

    Returns ``None`` when the row cannot be attributed to a single base model
    and agent — the caller then emits an identity-preserving, ``multi_model``
    flagged record instead.
    """
    metadata = _require_mapping(row.get("metadata", {}), "row.metadata")
    metrics = _require_mapping(row.get("metrics", {}), "row.metrics")

    model_label, model_url = _label_spec(metadata.get("model_display"))
    agent_label, agent_url = _label_spec(metadata.get("agent_display"))

    if model_label is None or agent_label is None:
        return None
    if not (_split_identity(model_label) and _split_identity(agent_label)):
        return None
    # A named multi-model routing system is a valid single leaderboard entry but
    # not a single base model: preserve it, flagged.
    if _is_known_routing_system(model_label, model_url) or _is_known_routing_system(agent_label, agent_url):
        return None

    score = _as_score(metrics.get("accuracy"), "row.metrics.accuracy")

    record: dict[str, Any] = {
        "benchmark": BENCHMARK,
        "model": model_label,
        "agent": agent_label,
        "score": score,
        "source_kind": SOURCE_KIND,
        "source_url": entry_url,
        "locator": entry_url,
        "protocol": PROTOCOL,
        "raw_score": metrics.get("accuracy"),
        "metric": "resolution_rate",
    }
    if model_url:
        record["model_evidence_url"] = model_url
    if type(metrics.get("n_trials")) is int:
        record["n_attempted"] = metrics["n_trials"]

    # Preserve the upstream publication state.  ``status`` is ``"display"`` or
    # ``"hide"`` (hidden rows are not served by this public endpoint, but the
    # field is honoured if it ever appears so a regrade/restore stays visible).
    status = _clean_text(row.get("status"))
    if status is not None:
        record["score_status"] = status

    effort = _clean_text(metadata.get("reasoning_effort"))
    if effort is not None:
        record["effort"] = effort

    # Release date: the leaderboard's own "Release Date" column is ``date``;
    # ``release_date`` is the schema's alternative key.  This is a *source
    # supplied* model release date, never the row submission time
    # (``created_at`` differs from ``date`` for every row and is not used).
    model_date = _iso_date(metadata.get("date")) or _iso_date(metadata.get("release_date"))
    if model_date is not None:
        record["model_date"] = model_date

    # Harness/agent configuration string.  Only taken from an explicit upstream
    # field; this leaderboard publishes none, so it stays absent rather than
    # being inferred from the agent label.
    for key in ("configuration", "harness_version", "agent_version"):
        configuration = _clean_text(metadata.get(key)) or _clean_text(row.get(key))
        if configuration is not None:
            record["configuration"] = configuration
            break

    # ``raw_score`` stays the untouched upstream ``metrics.accuracy`` value (an
    # int upstream would otherwise be coerced to float by ``score``).
    if _maybe_score(metrics.get("accuracy_ci95_half_width")) is not None:
        record["raw_score_ci95_half_width"] = metrics.get("accuracy_ci95_half_width")
    return record


def _ambiguous_record(row: dict[str, Any], entry_url: str) -> dict[str, Any]:
    """Record for a row that cannot be attributed to a single model/agent pair.

    The *top level* keeps every fact the source published — original score and
    the original model/agent labels — but flags ``multi_model: True`` so
    downstream code can retain the observation while refusing to fold it into a
    per-model series.  A compact ``raw`` block carries the audit fields; the
    full upstream row is not echoed.
    """
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}

    model_label, model_url = _label_spec(metadata.get("model_display"))
    agent_label, agent_url = _label_spec(metadata.get("agent_display"))
    original_score = _maybe_score(metrics.get("accuracy"))

    entry_id = _clean_text(row.get("id"))
    record: dict[str, Any] = {
        "benchmark": BENCHMARK,
        "model": model_label,
        "agent": agent_label,
        "score": float(original_score) if original_score is not None else None,
        "source_kind": SOURCE_KIND,
        "source_url": entry_url,
        "locator": entry_url,
        "protocol": PROTOCOL,
        "raw_score": original_score,
        "multi_model": True,
    }

    effort = _clean_text(metadata.get("reasoning_effort"))
    if effort is not None:
        record["effort"] = effort
    model_date = _iso_date(metadata.get("date")) or _iso_date(metadata.get("release_date"))
    if model_date is not None:
        record["model_date"] = model_date

    # Audit trail without dumping the whole upstream row.
    raw: dict[str, Any] = {}
    if _clean_text(row.get("id")):
        raw["id"] = _clean_text(row.get("id"))
    if _maybe_score(metrics.get("accuracy")) is not None:
        raw["accuracy"] = metrics.get("accuracy")
    if model_label is not None:
        raw["model_label"] = model_label
    if agent_label is not None:
        raw["agent_label"] = agent_label
    if model_url is not None:
        raw["model_url"] = model_url
    if agent_url is not None:
        raw["agent_url"] = agent_url
    if isinstance(metadata, dict) and model_label is None and _clean_text(metadata.get("model_display")) is None:
        raw["missing_identity"] = True
    raw["reason"] = _ambiguity_reason(model_label, agent_label)
    record["raw"] = raw
    return record


def _ambiguity_reason(model_label: str | None, agent_label: str | None) -> str:
    if model_label is None or agent_label is None:
        return "missing model/agent identity"
    if model_label.strip().lower() in {name.lower() for name, _ in MULTI_MODEL_ROUTING}:
        return f"multi-model routing system {model_label!r}"
    return f"composite identity {model_label!r} / {agent_label!r}"


def _normalise_payload(payload: Any) -> dict[str, Any]:
    """Validate and flatten one API page into observed-score records."""
    document = _require_mapping(payload, "response document")
    leaderboard = _require_mapping(document.get("leaderboard"), "response.leaderboard")
    rows = _require_list(document.get("rows"), "response.rows")

    # Confirm we are looking at the Terminal-Bench 4.1 board and not silently
    # at some other board that a typo/rename would redirect us to.
    title = _clean_text(leaderboard.get("title"))
    board = _clean_text(leaderboard.get("name"))
    if title is not None and title.strip().lower() != BOARD_TITLE.lower():
        raise HarborSourceError(
            f"unexpected Harbor payload: leaderboard title is {title!r}, expected {BOARD_TITLE!r}"
        )
    if board is not None and board != BOARD_NAME:
        raise HarborSourceError(
            f"unexpected Harbor payload: leaderboard name is {board!r}, expected {BOARD_NAME!r}"
        )
    if _clean_text(leaderboard.get("package")) not in (None, DATASET_PACKAGE):
        raise HarborSourceError(
            "unexpected Harbor payload: package is "
            f"{leaderboard.get('package')!r}, expected {DATASET_PACKAGE!r}"
        )

    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise HarborSourceError(
                f"unexpected Harbor payload: rows[{index}] is {type(row).__name__}, expected object"
            )
        entry_id = _clean_text(row.get("id"))
        entry_url = (
            ENTRY_URL_TEMPLATE.format(board=BOARD_NAME, entry_id=entry_id)
            if entry_id
            else PUBLIC_PAGE_URL
        )
        try:
            record = _normalise_row(row, entry_url)
        except HarborSourceError as exc:
            raise HarborSourceError(f"rows[{index}] ({entry_id or '?'}): {exc}") from exc
        if record is None:
            # Ambiguous attribution: keep the source's own score/labels at the
            # top level, flagged ``multi_model`` -- never fan out or re-label.
            records.append(_ambiguous_record(row, entry_url))
        else:
            records.append(record)
    return {"records": records, "leaderboard": leaderboard}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _request_body(page: int) -> dict[str, Any]:
    return {
        "package": DATASET_PACKAGE,
        "name": BOARD_NAME,
        "page": page,
        "page_size": PAGE_SIZE,
    }


def fetch_leaderboard(
    *,
    endpoint: str = API_ENDPOINT,
    timeout: float = DEFAULT_TIMEOUT,
    opener=None,
) -> dict[str, Any]:
    """Fetch and normalise the full public Terminal-Bench 4.1 leaderboard.

    Walks ``pagination.total_pages`` so a growth of the board never truncates the
    result.  Returns::

        {"benchmark": ..., "protocol": ..., "source_kind": ...,
         "source_url": ..., "endpoint": ..., "as_of": ..., "row_count": int,
         "leaderboard_id": str | None, "rows": [record, ...]}

    Raises :class:`HarborSourceError` on any transport/shape problem.
    """
    collected: list[dict[str, Any]] = []
    leaderboard_meta: dict[str, Any] = {}
    total_pages = 1
    page = 1

    while page <= total_pages:
        if page > MAX_PAGES:
            raise HarborSourceError(f"Harbor pagination exceeded {MAX_PAGES} pages; refusing to continue")
        payload = _http_post_json(endpoint, _request_body(page), timeout=timeout, opener=opener)
        page_data = _normalise_payload(payload)

        if page == 1:
            leaderboard_meta = page_data["leaderboard"]
        elif _clean_text(leaderboard_meta.get("id")) not in (None, _clean_text(page_data["leaderboard"].get("id"))):
            raise HarborSourceError("unexpected Harbor payload: leaderboard id changed between pages")

        collected.extend(page_data["records"])

        pagination = payload.get("pagination")
        if pagination is None:
            total_pages = 1
        else:
            pagination = _require_mapping(pagination, "response.pagination")
            try:
                total_pages = int(pagination.get("total_pages") or 1)
            except (TypeError, ValueError) as exc:
                raise HarborSourceError(
                    f"unexpected Harbor payload: pagination.total_pages is {pagination.get('total_pages')!r}"
                ) from exc
            if total_pages < 1:
                raise HarborSourceError(
                    f"unexpected Harbor payload: pagination.total_pages is {total_pages}"
                )
        page += 1

    # De-duplicate by entry locator (defensive: pagination drift).
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for record in collected:
        locator = record.get("locator")
        if locator in seen:
            continue
        seen.add(locator)
        unique.append(record)

    return {
        "benchmark": BENCHMARK,
        "protocol": PROTOCOL,
        "source_kind": SOURCE_KIND,
        "source_url": PUBLIC_PAGE_URL,
        "endpoint": endpoint,
        "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "row_count": len(unique),
        "leaderboard_id": _clean_text(leaderboard_meta.get("id")),
        "rows": unique,
    }


def fetch(
    *,
    endpoint: str = API_ENDPOINT,
    timeout: float = DEFAULT_TIMEOUT,
    opener=None,
) -> list[dict[str, Any]]:
    """Adapter entry point: observed Terminal-Bench 4.1 scores.

    Returns one dict per leaderboard row, each with the fields

    ``benchmark``, ``model``, ``agent``, ``score``, ``source_kind``,
    ``source_url``, ``locator`` and, when the source supplies them,
    ``effort``, ``model_date``, ``protocol``, ``score_status``, ``raw_score``,
    ``configuration``.

    Rows that cannot be attributed to a single model/agent pair are returned
    with the source's original ``model``/``agent``/``score`` and
    ``multi_model: True`` so they can be retained without being treated as
    per-model evidence.  Rows whose score cannot be parsed at all raise instead
    of being dropped.

    ``source_url``/``locator`` are https permalinks to the row's official Harbor
    Hub entry page.

    Raises :class:`HarborSourceError` on upstream failures or unexpected shape.
    """
    return fetch_leaderboard(endpoint=endpoint, timeout=timeout, opener=opener)["rows"]


def identified(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter a :func:`fetch` result down to scorer-usable rows.

    Convenience for downstream code: drops ambiguous (``multi_model``) and
    score-less rows.
    """
    return [
        record
        for record in records
        if record.get("score") is not None and not record.get("multi_model")
    ]


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    try:
        rows = fetch()
    except HarborSourceError as error:
        raise SystemExit(f"Harbor source unavailable: {error}")
    usable = identified(rows)
    print(f"{len(usable)} identified rows / {len(rows)} total")
    for record in usable[:5]:
        print(
            f"  {record['score']:>6.2f}  {record['model']:<24} via {record['agent']:<18}"
            f" effort={record.get('effort')} date={record.get('model_date')}"
        )
