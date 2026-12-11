"""Observed-only provenance and quality gate for the daily ranking matrix.

The daily matrix (``data/input/daily_ranking_input.csv``) is a *wide* table:
``Benchmark`` | one column per model | metadata columns.  Some cells are
observed -- a publisher printed that number, or a vendor report table did --
and some are synthesised by the demo seeder or drifted by the incremental
updater.  BHI cannot tell them apart afterwards, so this module builds:

* ``observed_frame`` -- the same row/column layout with every cell that lacks
  exact cell-level provenance blanked out, plus per-row class tags.  Rows with
  fewer than three observed scores are **retained** (blank cells only); the
  downstream coverage/discrimination gates decide whether a row is usable and
  it must stay visible to the sandbox and the exclusion report.
* ``ledger`` -- a JSON-safe dict with

  - ``cells``        one entry per *non-empty* ranking cell, ``observed`` true
                     only when an exact evidence cell was found;
  - ``rows``         per-row classification, status and observed coverage;
  - ``diagnostics``  coverage, rejection and protocol-evidence counts.

Ground rules implemented here
-----------------------------
1. **Exact joins only.** A ranking cell is matched by exact row name and exact
   model column (or by an explicit ``ranking_aliases`` mapping that the
   producer recorded, and by a normalised model identity key because
   ``vendor_reports.merge_into_matrix`` writes ``_model_identity(...)`` column
   names).  There is no fuzzy row matching, no nearest-score matching and no
   "best guess"; an unmatched evidence record is *reported*, never used.
2. **Missing provenance is not an assertion.** A legacy or demo row has no
   publication/harness metadata, but that is not evidence that a number was
   fabricated or measured.  Absence of provenance produces a ``legacy`` or
   ``demo``/``unknown`` *classification* and a ``protocol_evidence_missing``
   diagnostic; the only thing that blanks a cell is "this cell's only
   possible owner is a class whose scores are not observations".
3. **No similarity maths.** Classification uses explicit membership lists and
   explicit syntax in the matrix itself.  Nothing here touches correlation or
   similarity scores, and the observed values are passed through unchanged
   (percent-scale input is preserved; ``src/preprocessor.py`` performs the only
   ``0-1 -> percent`` normalisation, per row).

Evidence input (coordinate with the producer; every key is optional)
---------------------------------------------------------------------
``evidence`` is the dict written as ``vendor_report_evidence.json``::

    {
      "rows": {ranking_row: [observation, ...]},   # vendor reports (current form)
      "vendor_rows": {...},                        # accepted alias
      "official_board_cells": [ {benchmark, model_column, value_written,
                                 score, raw_score, source_id, publisher,
                                 source_url, locator, observed_at,
                                 protocol, status}, ... ],
      "live_board_cells": [...same keys...],
      "official_boards": [ {id, benchmark, status, url, metric, ...}, ... ],
      "sources": [ {id, url, stats: {vendor, ...}}, ... ],
      "ranking_aliases": {legacy_row: evidence_row},
    }

A vendor observation contributes a cell when it carries ``status ==
"accepted"`` (conflict/``alternate_effort`` records are kept in the ledger as
rejected alternates so they can be audited).  Its value is ``score / 100``
(percent, ``0-100``) because ``merge_into_matrix`` writes
``score / 100`` with fifteen decimals.  ``model_column`` (falling back to
``matrix_model``) names the matrix column.  Official/live board cells supply
``value_written``; when it is absent the cell is still *identified* exactly but
its value check is reported as unavailable instead of being guessed.

Row labels that are known to be synthetic/demo regardless of content can be
declared by the caller through ``legacy_sources``::

    legacy_sources = {
        "demo_rows": ["Demo A"],          # explicit synthetic/demo rows
        "legacy_rows": ["Old Bench"],     # legacy rows, provenance unknown
        "retired_rows": ["Terminal-Bench-V3"],  # withdrawn proxy rows
        "official_rows": ["SWE-bench Verified"],# rows fed by official boards
    }

Rows outside those lists are ``unknown``: no provenance inference is made
from the row name, the value distribution or the similarity to another row.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd

#: Matrix columns that describe the benchmark itself, never a model score.
#: Mirrors ``live_boards.MATRIX_METADATA``; kept local so this module has no
#: import cycle and can be reused by the sandbox/audit scripts.
METADATA_COLUMNS: tuple[str, ...] = (
    "GitHub", "HuggingFace", "ModelScope", "benchmark_date",
    "gh_likes", "gh_forks", "hf_likes", "hf_downloads", "Category",
)
SCORE_COLUMNS: tuple[str, ...] = ("S_Disc", "S_Sat", "S_Imp", "BHI")

ROW_COLUMN = "Benchmark"
#: Sentinel rows of the raw matrix; they hold attributes, not scores.
ATTRIBUTE_ROWS: frozenset[str] = frozenset({"Vendor", "Release Date"})
#: Minimum observed cells for a row to be usable in the BHI pipeline.
MIN_OBSERVED_CELLS = 3
#: Naming convention of observed vendor-report rows (see vendor_reports).
REPORT_MARKER = " [Vendor report: "

# --- row classes -----------------------------------------------------------
OBSERVED = "observed"
LEGACY = "legacy"
DEMO = "demo"
UNKNOWN = "unknown"
ROW_CLASSES: tuple[str, ...] = (OBSERVED, LEGACY, DEMO, UNKNOWN)
#: Rows whose scores may enter the observed matrix.
OBSERVED_CLASSES: frozenset[str] = frozenset({OBSERVED})

# --- per-cell outcomes -----------------------------------------------------
OBSERVED_CELL = "observed"
LEGACY_CELL = "legacy"          # no cell evidence; owner row is legacy-classed
DEMO_CELL = "demo"              # no cell evidence; owner row is demo-classed
UNKNOWN_CELL = "unknown"        # no cell evidence; owner row is unknown-classed
REJECTED_CELL = "rejected"      # cell evidence exists but was not accepted

# --- ledger statuses -------------------------------------------------------
ACCEPTED = "accepted"

#: Diagnostics that describe *presence* of information, never fraud.
PROTOCOL_MISSING = "protocol_evidence_missing"
PUBLISHER_MISSING = "publisher_evidence_missing"
SOURCE_URL_MISSING = "source_url_evidence_missing"
LOCATOR_MISSING = "locator_evidence_missing"
VALUE_WRITTEN_MISSING = "value_written_missing"

_MISSING = {"", "n/a", "na", "none", "null", "-", "—", "–", "unknown", "?"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _text(value: Any) -> str:
    """Strip to text; blank-like / NaN scalars become ``""``.

    ``pd.isna`` is only consulted for scalars: for array-likes it returns an
    array whose truth value is ambiguous (and in pandas 3 returns a Series).
    """
    if value is None or isinstance(value, (list, tuple, dict, set, pd.Series,
                                            pd.DataFrame, pd.Index)):
        return "" if value is None else str(value).strip()
    if isinstance(value, float) and math.isnan(value):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _model_key(name: Any) -> str:
    """Column identity used by ``vendor_reports._model_identity`` (superset)."""
    text = " ".join(_text(name).replace("_", " ").replace("-", " ").split()).casefold()
    return text


def is_report_row(name: Any) -> bool:
    """Observed vendor-report row label (same convention as vendor_reports)."""
    text = _text(name)
    return REPORT_MARKER in text and text.endswith("]")


def present(value: Any) -> bool:
    """Whether an evidence attribute carries information (not blank/unknown)."""
    text = _text(value)
    return bool(text) and text.casefold() not in _MISSING


def _score_scale(value: float, raw: Any) -> str:
    """How a written value reads on its own; no row-level inference."""
    if not math.isfinite(value):
        return "non_finite"
    raw_text = _text(raw)
    if re.fullmatch(r"-?\d+/\d+", raw_text):
        return "fraction"
    if 0.0 <= value <= 1.0:
        return "unit_interval"
    if 0.0 <= value <= 100.0:
        return "percent"
    return "unbounded"


def parse_cell(raw: Any, *, unit_interval: bool = False) -> dict[str, Any]:
    """Decode a matrix cell the way ``src/preprocessor.py`` does.

    ``""`` (or any blank-like token) is a missing observation.  ``"a/b"`` cells
    carry a pair of indicators; like the preprocessor, a unit-interval pair is
    percent-scaled.  Other cells are kept as-is: the observed matrix must not
    re-normalise values, so ``0.42`` stays ``0.42``.
    """
    text = _text(raw)
    if not text or text.casefold() in _MISSING:
        return {"raw": "", "value": None, "pair": None, "scale": "missing", "parsed": False}
    fraction = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", text)
    if fraction:
        left, right = float(fraction.group(1)), float(fraction.group(2))
        scale = "fraction"
        if unit_interval and all(0.0 <= v <= 1.0 for v in (left, right)):
            left, right, scale = left * 100.0, right * 100.0, "fraction_percent_scaled"
        elif unit_interval:
            scale = "fraction_unit_interval"
        return {"raw": text, "value": left, "pair": (left, right), "scale": scale, "parsed": True}
    match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
    if not match:
        return {"raw": text, "value": None, "pair": None, "scale": "unparseable", "parsed": False}
    return {"raw": text, "value": float(match.group(0)), "pair": None,
            "scale": _score_scale(float(match.group(0)), raw), "parsed": True}


def _value_matches(written_msg: Any, evidence: Mapping[str, Any]) -> bool:
    """Exact numeric agreement between a matrix cell and its evidence cell."""
    written = parse_cell(written_msg)
    if not written["parsed"]:
        return False
    if evidence.get("pair"):
        pair = evidence["pair"]
        return (written["pair"] is not None
                and not written["scale"].endswith("percent_scaled")
                and not evidence.get("scale", "").endswith("percent_scaled")
                and math.isclose(written["pair"][0], pair[0], rel_tol=1e-9, abs_tol=1e-9)
                and math.isclose(written["pair"][1], pair[1], rel_tol=1e-9, abs_tol=1e-9))
    expected = evidence.get("value")
    if expected is None or written["value"] is None:
        return False
    return math.isclose(written["value"], float(expected), rel_tol=1e-9, abs_tol=1e-12)


def _norm_sources(legacy_sources: Mapping[str, Any] | None) -> dict[str, frozenset[str]]:
    data = dict(legacy_sources or {})
    out: dict[str, frozenset[str]] = {}
    for key in ("demo_rows", "legacy_rows", "retired_rows", "official_rows"):
        value = data.get(key) or ()
        if isinstance(value, str):
            value = (value,)
        out[key] = frozenset(_text(item) for item in value if _text(item))
    return out


# --------------------------------------------------------------------------- #
# Evidence normalisation
# --------------------------------------------------------------------------- #
@dataclass
class _Evidence:
    """Flattened evidence: accepted cells plus rejected/alternate records."""

    cells: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    #: evidence rows that could not be attached to any ranking cell
    orphan: list[dict[str, Any]] = field(default_factory=list)
    #: rows for which the producer published a cell-level ledger at all
    cell_rows: set[str] = field(default_factory=set)
    #: source metadata by source id
    publishers: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    #: official board summaries (no per-cell scores; coverage/protocol only)
    boards: list[dict[str, Any]] = field(default_factory=list)
    #: benchmark rows an official board summary claims to publish
    board_rows: set[str] = field(default_factory=set)

    def offer(self, row: str, model: str, cell: dict[str, Any]) -> None:
        key = (row, model)
        current = self.cells.get(key)
        if current is None or _richer(cell, current):
            if current is not None:
                self.rejected.append(dict(current, reason="superseded_by_richer_record"))
            self.cells[key] = cell
        else:
            self.rejected.append(dict(cell, reason="superseded_by_richer_record"))


_RICHNESS_KEYS = ("publisher", "source_url", "locator", "protocol", "observed_at")


def _richer(candidate: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Stable, content-based order for two evidence records of one cell.

    A record whose cell value cannot be checked is never preferred; after
    that, a fully attributed record loses to a fully attributed one only when
    it carries more source identifiers (deterministic, no value proximity).
    """
    def rank(cell: Mapping[str, Any]) -> tuple:
        return (bool(cell.get("value_written") or cell.get("pair")),
                sum(present(cell.get(k)) for k in _RICHNESS_KEYS))

    if rank(candidate) != rank(current):
        return rank(candidate) > rank(current)
    return (str(candidate.get("source_id")), str(candidate.get("locator")),
            str(candidate.get("raw_benchmark"))) < (str(current.get("source_id")),
                                                    str(current.get("locator")),
                                                    str(current.get("raw_benchmark")))


def _base_cell(kind: str, row: str, model: str, **extra: Any) -> dict[str, Any]:
    return {
        "row": row, "model_column": model, "source_kind": kind,
        "source_id": "", "publisher": "", "source_url": "", "locator": "",
        "observed_at": "", "protocol": "", "status": "", "value_written": "",
        "score_raw": "", "score": None, "protocol_source": "",
        "raw_benchmark": "", "report_benchmark": "", "condition": "",
        "vendor": "", "release_date": "",
        **extra,
    }


def _alias_targets(aliases: Mapping[str, str], row_set: Iterable[str],
                   normalize: Callable[[str], str]) -> dict[str, str]:
    """Invert ``{legacy_row: evidence_row}`` into ``{evidence_row: legacy_row}``.

    ``ranking_aliases`` is recorded by the producer as "the legacy label X was
    replaced by the evidence row Y"; the ledger walks evidence rows, so the
    inverse mapping is what attaches Y's observations to X.
    """
    known = set(row_set)
    out: dict[str, str] = {}
    for legacy, target in aliases.items():
        if legacy in known and target and target not in known:
            out.setdefault(target, legacy)
    return out


def _collect_vendor(evidence: Mapping[str, Any], aliases: Mapping[str, str],
                    cols: Mapping[str, str], rows: Iterable[str],
                    normalize: Callable[[str], str] | None = None) -> _Evidence:
    out = _Evidence()
    rows_payload = evidence.get("rows") if isinstance(evidence.get("rows"), dict) else None
    if rows_payload is None and isinstance(evidence.get("vendor_rows"), dict):
        rows_payload = evidence["vendor_rows"]
    row_set = set(rows)
    targets = _alias_targets(aliases, row_set, normalize or (lambda text: text))
    for source_row, observations in (rows_payload or {}).items():
        if not isinstance(observations, (list, tuple)):
            continue
        for obs in observations:
            if not isinstance(obs, Mapping):
                continue
            column = _text(obs.get("model_column")) or _text(obs.get("matrix_model"))
            target_row = _text(obs.get("row")) or targets.get(_text(source_row), _text(source_row))
            record = _base_cell(
                "vendor_report", target_row, column,
                source_id=_text(obs.get("source_id")),
                publisher=_text(obs.get("publisher")),
                source_url=_text(obs.get("source_url")),
                locator=_text(obs.get("locator")),
                observed_at=_text(obs.get("observed_at")),
                protocol=_text(obs.get("protocol")),
                status=_text(obs.get("status")) or ACCEPTED,
                value_written=_text(obs.get("value_written")),
                score_raw=obs.get("score"),
                raw_benchmark=_text(obs.get("raw_benchmark")),
                report_benchmark=_text(obs.get("report_benchmark") or source_row),
                condition=_text(obs.get("condition")),
                vendor=_text(obs.get("vendor")),
                release_date=_text(obs.get("release_date")),
                source_status=_text(obs.get("source_status")),
                protocol_source=_text(obs.get("protocol_source")),
            )
            try:
                record["score"] = float(obs["score"])
            except (KeyError, TypeError, ValueError):
                record["score"] = None
            unbounded = obs.get('score_unit') in {'elo', 'unbounded_index'} and '(no limited)' in target_row.casefold()
            record['value'] = (record['score'] if unbounded else record['score'] / 100.0) if record['score'] is not None else None
            record['scale'] = obs['score_unit'] if unbounded else 'percent_scale_source'
            record["from_row"] = _text(source_row)
            if record["status"] != ACCEPTED:
                out.rejected.append(dict(record, reason=f"vendor_status_{record['status']}"))
                continue
            if record["value"] is None or not math.isfinite(record["value"]):
                out.rejected.append(dict(record, reason="unreadable_score"))
                continue
            if target_row not in row_set:
                out.orphan.append(dict(record, reason="row_not_in_ranking_frame"))
                continue
            model = cols.get(_model_key(column))
            if model is None:
                out.orphan.append(dict(record, reason="model_column_not_in_ranking_frame"))
                continue
            out.offer(target_row, model, record)
            out.cell_rows.add(target_row)
    return out


def _collect_board_cells(evidence: Mapping[str, Any], key: str, kind: str,
                         cols: Mapping[str, str], rows: Iterable[str]) -> _Evidence:
    out = _Evidence()
    payload = evidence.get(key)
    if isinstance(payload, Mapping):
        payload = payload.get("cells") or payload.get("rows") or []
    row_set = set(rows)
    for item in payload or ():
        if not isinstance(item, Mapping):
            continue
        row = _text(item.get("benchmark"))
        column = _text(item.get("model_column"))
        record = _base_cell(
            kind, row, column,
            source_id=_text(item.get("source_id")),
            publisher=_text(item.get("publisher")),
            source_url=_text(item.get("source_url")),
            locator=_text(item.get("locator")),
            observed_at=_text(item.get("observed_at")),
            protocol=_text(item.get("protocol")),
            status=_text(item.get("status")) or ACCEPTED,
            value_written=_text(item.get("value_written")),
            score_raw=item.get("score"),
            protocol_source=_text(item.get("protocol_source")),
            board_id=_text(item.get("board_id")),
        )
        try:
            record["score"] = float(item["score"])
        except (KeyError, TypeError, ValueError):
            record["score"] = None
        written = parse_cell(item.get("value_written"))
        record["value"] = written["value"]
        record["pair"] = written["pair"]
        record["scale"] = written["scale"]
        if record["status"] != ACCEPTED:
            out.rejected.append(dict(record, reason=f"board_status_{record['status']}"))
            continue
        if row not in row_set:
            out.orphan.append(dict(record, reason="row_not_in_ranking_frame"))
            continue
        model = cols.get(_model_key(column))
        if model is None:
            out.orphan.append(dict(record, reason="model_column_not_in_ranking_frame"))
            continue
        out.offer(row, model, record)
        out.cell_rows.add(row)
    return out


def _collect_evidence(evidence: Mapping[str, Any] | None, rows: Sequence[str],
                      cols: Mapping[str, str]) -> _Evidence:
    data = dict(evidence or {})
    aliases = data.get("ranking_aliases") if isinstance(data.get("ranking_aliases"), dict) else {}
    aliases = {_text(k): _text(v) for k, v in aliases.items()}
    merged = _collect_vendor(data, aliases, cols, rows, _model_key)
    for key, kind in (("official_board_cells", "official_board"), ("live_board_cells", "live_board")):
        other = _collect_board_cells(data, key, kind, cols, rows)
        merged.rejected.extend(other.rejected)
        merged.orphan.extend(other.orphan)
        merged.cell_rows |= other.cell_rows
        for cell_key, cell in other.cells.items():
            merged.offer(*cell_key, cell)
    for source in data.get("sources") or ():
        if isinstance(source, Mapping) and _text(source.get("id")):
            stats = source.get("stats") if isinstance(source.get("stats"), Mapping) else {}
            merged.publishers[_text(source["id"])] = _text(stats.get("vendor"))
            merged.sources[_text(source["id"])] = _text(source.get("url"))
    boards = [dict(b) for b in (data.get("official_boards") or ()) if isinstance(b, Mapping)]
    merged.boards = boards
    merged.board_rows = {_text(b.get("benchmark")) for b in boards if _text(b.get("benchmark"))}
    return merged


# --------------------------------------------------------------------------- #
# Row classification
# --------------------------------------------------------------------------- #
def classify_rows(rows: Sequence[str], *, evidence: _Evidence, lists: Mapping[str, frozenset[str]],
                  row_status: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Explicit classification; no value-shape or similarity inference."""
    row_status = row_status or {}
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row in ATTRIBUTE_ROWS:
            result[row] = {"class": OBSERVED, "basis": "attribute_row", "note": "matrix attribute row"}
            continue
        has_ledger = row in evidence.cell_rows or (row, "*") in evidence.cells
        if has_ledger:
            result[row] = {"class": OBSERVED, "basis": "cell_ledger",
                           "note": "producer published a per-cell provenance ledger for this row"}
        elif is_report_row(row):
            result[row] = {"class": OBSERVED, "basis": "vendor_report_row",
                           "note": "row label marks a vendor report row"}
        elif row in lists["retired_rows"]:
            result[row] = {"class": DEMO, "basis": "retired_row",
                           "note": "withdrawn placeholder/proxy row declared by the caller"}
        elif row in lists["demo_rows"]:
            result[row] = {"class": DEMO, "basis": "declared_demo_row",
                           "note": "declared demo/synthetic row"}
        elif row in lists["official_rows"]:
            result[row] = {"class": OBSERVED, "basis": "declared_official_row",
                           "note": "declared official-board row"}
        elif row in lists["legacy_rows"]:
            result[row] = {"class": LEGACY, "basis": "declared_legacy_row",
                           "note": "declared legacy row; provenance unavailable, not asserted synthetic"}
        elif (status := row_status.get(row)) and status.get("class") in OBSERVED_CLASSES:
            result[row] = dict(status, basis=status.get("basis") or "cell_ledger")
        else:
            result[row] = {"class": UNKNOWN, "basis": "no_provenance",
                           "note": "no ledger entry and no caller declaration; not classed as synthetic"}
    return result


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def build_score_provenance(ranking_frame: pd.DataFrame, evidence: Mapping[str, Any] | None = None, *,
                           legacy_sources: Mapping[str, Any] | None = None,
                           metadata_columns: Iterable[str] = METADATA_COLUMNS,
                           score_columns: Iterable[str] = SCORE_COLUMNS,
                           unit_interval: bool = False,
                           min_observed: int = MIN_OBSERVED_CELLS,
                           ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Split the daily ranking matrix into an observed-only frame and a ledger.

    Parameters
    ----------
    ranking_frame
        Daily ranking assembled frame (``Benchmark`` + model columns + metadata).
    evidence
        Evidence dict as written by the daily pipeline (see module docstring).
    legacy_sources
        Explicit ``demo_rows`` / ``legacy_rows`` / ``retired_rows`` /
        ``official_rows`` declarations.
    metadata_columns, score_columns
        Columns that are not model scores.  Metadata columns are copied
        through untouched (``Vendor``/``Release Date`` cells included).
        ``ranking_frame`` assembled with the ``final_bhi_rankings.csv``
        indicators also carries ``S_Disc``/``S_Sat``/``S_Imp``/``BHI``: those
        are derived indicators, not observations, so they are listed as
        ``derived_columns`` and blanked in the observed frame.
    unit_interval
        When true, unit-interval fraction pairs (``"0.5/0.8"``) are
        percent-scaled exactly like ``src/preprocessor.py``.  Never applied to
        single values.
    min_observed
        Per-row threshold below which a row is reported as
        ``insufficient_observed_cells`` (the row is kept either way).

    Returns
    -------
    (observed_frame, ledger)
        ``observed_frame`` has the same rows and columns as the input, with
        non-observed cells blanked to ``""``.  ``ledger`` is JSON-serialisable.
    """
    if not isinstance(ranking_frame, pd.DataFrame):
        raise TypeError("ranking_frame must be a pandas DataFrame")
    if ROW_COLUMN not in ranking_frame.columns:
        raise KeyError(f"ranking_frame has no {ROW_COLUMN!r} column")
    if not len(ranking_frame):
        raise ValueError("ranking_frame has no benchmark rows")
    # Blanking a cell must not fail on a numeric column of the caller's frame,
    # so the whole matrix is handled as text (the on-disk ranking CSV is text).
    frame = ranking_frame.astype(str).replace({"nan": "", "None": "", "<NA>": "", "NaT": ""})

    lists = _norm_sources(legacy_sources)
    metadata = [str(c) for c in metadata_columns]
    scores = [str(c) for c in score_columns]
    excluded = set(metadata) | set(scores) | {ROW_COLUMN}
    model_columns = [str(c) for c in frame.columns if c not in excluded]
    cols = {_model_key(c): c for c in model_columns}

    rows = [_text(v) for v in frame[ROW_COLUMN]]
    # The raw matrix may repeat a benchmark label on separate (disjoint)
    # rows; attribute each cell to the occurrence that holds it and never
    # merge occurrences, so the provenance stays per physical row.
    occurrences: dict[str, list[int]] = {}
    for position, row in enumerate(rows):
        occurrences.setdefault(row, []).append(position)
    logical_rows = list(occurrences)

    ev = _collect_evidence(evidence, logical_rows, cols)
    row_status = None
    if ev.board_rows:
        row_status = {row: {"class": OBSERVED, "basis": "official_board_summary"}
                      for row in ev.board_rows if row in occurrences}
    classes = classify_rows(logical_rows, evidence=ev, lists=lists, row_status=row_status)

    # ---- walk every non-empty cell ----------------------------------------
    ledger_cells: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    observed: dict[str, dict[str, Any]] = {row: {} for row in logical_rows}
    issues: dict[str, int] = {}
    missing_protocol: list[dict[str, Any]] = []
    missing_attribute: dict[str, list[dict[str, Any]]] = {
        PROTOCOL_MISSING: [], PUBLISHER_MISSING: [], SOURCE_URL_MISSING: [],
        LOCATOR_MISSING: [], VALUE_WRITTEN_MISSING: [],
    }
    derived_names = [c for c in scores if c in frame.columns]
    column_positions = {column: frame.columns.get_loc(column) for column in model_columns}
    for row, positions in occurrences.items():
        info = classes[row]
        row_class = info["class"]
        # Attribute rows (Vendor / Release Date) carry metadata, never scores.
        if info.get("basis") == "attribute_row":
            continue
        for column in model_columns:
            for position in positions:
                raw = frame.iat[position, column_positions[column]]
                parsed = parse_cell(raw, unit_interval=unit_interval)
                if parsed["scale"] == "missing":
                    continue
                cell = ev.cells.get((row, column))
                entry = {
                    "row": row, "model_column": column, "row_class": row_class,
                    "raw": parsed["raw"], "parsed": parsed["parsed"], "value": parsed["value"],
                    "scale": parsed["scale"],
                }
                if cell is not None:
                    ok = bool(parsed["parsed"]) and _value_matches(raw, cell)
                    entry.update(
                        state=OBSERVED_CELL if ok else REJECTED_CELL,
                        observed=ok, owner="cell_ledger",
                        source_kind=cell["source_kind"], source_id=cell["source_id"],
                        publisher=cell["publisher"] or ev.publishers.get(cell["source_id"], ""),
                        source_url=cell["source_url"] or ev.sources.get(cell["source_id"], ""),
                        locator=cell["locator"], observed_at=cell["observed_at"],
                        protocol=cell["protocol"], status=cell["status"],
                        value_written=cell["value_written"],
                        evidence_score=cell["score"], condition=cell["condition"],
                    )
                    for code in _cell_issue_codes(entry):
                        entry.setdefault("issues", []).append(code)
                        issues[code] = issues.get(code, 0) + 1
                        missing_attribute[code].append({"row": row, "model_column": column,
                                                        "source_id": entry["source_id"]})
                    if ok:
                        observed[row][column] = parsed["value"]
                        for code in entry.get("issues", ()):
                            if code == PROTOCOL_MISSING:
                                missing_protocol.append({"row": row, "model_column": column,
                                                         "source_kind": entry["source_kind"],
                                                         "source_id": entry["source_id"]})
                    else:
                        reasons = ["value_mismatch"]
                        if not parsed["parsed"]:
                            reasons = ["unparseable_cell"]
                        rejections.append({
                            "row": row, "model_column": column, "raw": parsed["raw"],
                            "value": parsed["value"], "reasons": reasons,
                            "evidence_value": cell["value"], "source_kind": cell["source_kind"],
                            "source_id": cell["source_id"], "status": cell["status"],
                        })
                        issues["value_mismatch"] = issues.get("value_mismatch", 0) + int(parsed["parsed"])
                        issues["unparseable_cell"] = issues.get("unparseable_cell", 0) + int(not parsed["parsed"])
                else:
                    state = {
                        LEGACY: LEGACY_CELL, DEMO: DEMO_CELL,
                        OBSERVED: UNKNOWN_CELL, UNKNOWN: UNKNOWN_CELL,
                    }[row_class]
                    entry.update(state=state, observed=False, owner=f"row_class:{row_class}",
                                 issues=["cell_without_provenance"])
                    if row_class == OBSERVED:
                        rejections.append({
                            "row": row, "model_column": column, "raw": parsed["raw"],
                            "value": parsed["value"], "reasons": ["no_cell_evidence_for_observed_row"],
                            "row_class": row_class,
                        })
                        issues["observed_row_cell_without_evidence"] = (
                            issues.get("observed_row_cell_without_evidence", 0) + 1)
                ledger_cells.append(entry)

    # ---- observed frame ---------------------------------------------------
    # Every occurrence keeps its row and metadata; only non-observed model
    # cells are blanked, and derived indicator columns never survive.
    observed_frame = frame.copy()
    observed_positions = {column: observed_frame.columns.get_loc(column) for column in model_columns}
    derived_positions = {column: observed_frame.columns.get_loc(column) for column in derived_names}
    for column in [*model_columns, *derived_names]:
        observed_frame[column] = observed_frame[column].astype(object)
    for row, positions in occurrences.items():
        kept = observed[row]
        # Vendor/Release-Date cells are model attributes, not scores.
        attribute = classes[row].get("basis") == "attribute_row"
        for column in model_columns:
            if not attribute and column not in kept:
                for position in positions:
                    observed_frame.iat[position, observed_positions[column]] = ""
        for column in derived_names:
            for position in positions:
                observed_frame.iat[position, derived_positions[column]] = ""

    # ---- per-row ledger ---------------------------------------------------
    row_entries: list[dict[str, Any]] = []
    cells_by_row: dict[str, list[dict[str, Any]]] = {}
    for entry in ledger_cells:
        cells_by_row.setdefault(entry["row"], []).append(entry)
    for row in logical_rows:
        info = classes[row]
        kept = observed[row]
        cells_seen = cells_by_row.get(row, [])
        row_entries.append({
            "row": row,
            "class": info["class"],
            "basis": info["basis"],
            "note": info.get("note", ""),
            "row_status": info.get("row_status", ""),
            "coverage_note": info.get("coverage_note", ""),
            "nonzero_cells": len(cells_seen),
            "observed_cells": len(kept),
            "accepted_cells": len(kept),
            "rejected_cells": sum(e["state"] == REJECTED_CELL for e in cells_seen),
            "unobserved_cells": sum(e["state"] in (LEGACY_CELL, DEMO_CELL, UNKNOWN_CELL)
                                    for e in cells_seen),
            "observed_coverage": round(len(kept) / len(cells_seen), 6) if cells_seen else None,
            "observed_mean": round(sum(kept.values()) / len(kept), 6) if kept else None,
            "sufficient_observed": len(kept) >= min_observed,
            "sources": sorted({e["source_id"] for e in cells_seen if e.get("source_id")
                               and e["state"] == OBSERVED_CELL}),
            "protocol_evidence_missing": sum(PROTOCOL_MISSING in e.get("issues", ()) for e in cells_seen),
        })

    observed_rows = [r for r in row_entries if r["class"] == OBSERVED]
    diagnostics = _diagnostics(frame, rows, model_columns, derived_names, row_entries,
                               ledger_cells, rejections, issues, ev, missing_attribute,
                               missing_protocol, min_observed, observed_rows)
    label_counts = _occurrence_counts(rows)
    ledger = {
        "schema": "bhi.score_provenance/v1",
        "policy": {
            "exact_joins_only": True,
            "fuzzy_or_nearest_value_matching": False,
            "missing_provenance_implies_synthetic": False,
            "min_observed_cells": min_observed,
            "rows_retained_below_min_observed": True,
            "unit_interval_pairs_percent_scaled": bool(unit_interval),
            "percent_scale_source_divided_by_100": True,
            "metadata_passthrough_columns": [c for c in metadata if c in frame.columns],
            "attribute_rows": sorted(ATTRIBUTE_ROWS),
        },
        "rows_total": len(logical_rows),
        "physical_rows": len(rows),
        "duplicate_labels": {row: n for row, n in label_counts.items() if n > 1},
        "model_columns": model_columns,
        "derived_columns": derived_names,
        # One entry per non-empty ranking cell (attribute rows excluded).
        "cells": ledger_cells,
        # One entry per benchmark label in ranking_frame order.
        "rows": row_entries,
        "rejections": rejections,
        # Evidence that names no ranking cell; reported, never used.
        "unmatched_evidence": ev.orphan,
        "rejected_evidence": ev.rejected,
        "diagnostics": diagnostics,
    }
    observed_frame.attrs.update(_summarise(row_entries, diagnostics, logical_rows))
    return observed_frame, ledger


def _cell_issue_codes(entry: Mapping[str, Any]) -> list[str]:
    """Attribute *presence* diagnostics; never a fabrication claim."""
    codes = []
    if not present(entry.get("protocol")):
        codes.append(PROTOCOL_MISSING)
    if not present(entry.get("publisher")):
        codes.append(PUBLISHER_MISSING)
    if not present(entry.get("source_url")):
        codes.append(SOURCE_URL_MISSING)
    if not present(entry.get("locator")):
        codes.append(LOCATOR_MISSING)
    if not present(entry.get("value_written")):
        codes.append(VALUE_WRITTEN_MISSING)
    return codes


def _diagnostics(frame, rows, model_columns, derived_names, row_entries, ledger_cells,
                 rejections, issues, ev, missing_attribute, missing_protocol,
                 min_observed, observed_rows) -> dict[str, Any]:
    nonzero = len(ledger_cells)
    observed_n = sum(e["state"] == OBSERVED_CELL for e in ledger_cells)
    state_counts: dict[str, int] = {}
    for entry in ledger_cells:
        state_counts[entry["state"]] = state_counts.get(entry["state"], 0) + 1
    class_counts: dict[str, int] = {c: 0 for c in ROW_CLASSES}
    for entry in row_entries:
        class_counts[entry["class"]] = class_counts.get(entry["class"], 0) + 1
    coverage = {
        cls: {
            "rows": sum(1 for r in row_entries if r["class"] == cls),
            "nonzero_cells": sum(r["nonzero_cells"] for r in row_entries if r["class"] == cls),
            "observed_cells": sum(r["observed_cells"] for r in row_entries if r["class"] == cls),
        }
        for cls in ROW_CLASSES
    }
    for cls, item in coverage.items():
        item["observed_coverage"] = (round(item["observed_cells"] / item["nonzero_cells"], 6)
                                     if item["nonzero_cells"] else None)
    # Every row mean only counts its observed cells, so weighting the row
    # means by their non-empty cell count is the global observed-cell mean.
    with_mean = [r for r in row_entries if r["observed_mean"] is not None]
    total_weight = sum(r["nonzero_cells"] for r in row_entries)
    weighted_mean = (sum(r["observed_mean"] * r["nonzero_cells"] for r in with_mean)
                     / sum(r["nonzero_cells"] for r in with_mean) if with_mean else None)
    observed_in_observed_rows = sum(r["observed_cells"] for r in observed_rows)
    observed_mean_observed_rows = (
        sum(r["observed_mean"] * r["observed_cells"] for r in observed_rows
            if r["observed_mean"] is not None) / observed_in_observed_rows
        if observed_in_observed_rows else None)
    ranking_cells = (int(frame[model_columns].astype(str).map(
        lambda value: parse_cell(value)["scale"] != "missing").to_numpy().sum())
        if model_columns else 0)
    return {
        "rows_total": len(row_entries),
        "physical_rows": len(rows),
        "duplicate_labels": {r: n for r, n in _occurrence_counts(rows).items() if n > 1},
        "class_basis_counts": _count(r["basis"] for r in row_entries),
        "model_columns": len(model_columns),
        "ranking_cells": ranking_cells,
        "nonzero_cells": nonzero,
        "observed_cells": observed_n,
        "unobserved_cells": nonzero - observed_n,
        # Coverage is only defined when there is something to cover.
        "observed_coverage": round(observed_n / nonzero, 6) if nonzero else None,
        "cell_state_counts": dict(sorted(state_counts.items())),
        "class_counts": class_counts,
        "class_coverage": coverage,
        "observed_rows": len(observed_rows),
        "rows_with_min_observed": sum(r["observed_cells"] >= min_observed for r in row_entries),
        "insufficient_observed_rows": [r["row"] for r in row_entries
                                       if r["class"] == OBSERVED and r["observed_cells"] < min_observed],
        # Mean over every observed cell (both restricted to observed cells only).
        "observed_mean_all_rows": round(weighted_mean, 6) if weighted_mean is not None else None,
        "observed_mean_observed_rows": (round(observed_mean_observed_rows, 6)
                                        if observed_mean_observed_rows is not None else None),
        "demo_share_of_row_mean_scores": _share(row_entries, DEMO, total_weight),
        "unknown_share_of_row_mean_scores": _share(row_entries, UNKNOWN, total_weight),
        "legacy_share_of_row_mean_scores": _share(row_entries, LEGACY, total_weight),
        "derived_columns_blanked": list(derived_names),
        "evidence": {
            "accepted_cells": len(ev.cells),
            "cell_ledger_rows": len(ev.cell_rows),
            "rejected_alternates": sum(1 for r in ev.rejected if str(r.get("reason", "")).startswith("vendor_status")
                                       or str(r.get("reason", "")).startswith("board_status")),
            "rejected_reasons": _count(r.get("reason", "unknown") for r in ev.rejected),
            "unmatched_evidence": len(ev.orphan),
            "unmatched_by_reason": _count(r.get("reason", "unknown") for r in ev.orphan),
        },
        "rejections": len(rejections),
        "rejection_reasons": _count(reason for r in rejections for reason in r.get("reasons", ())),
        "issue_counts": dict(sorted(issues.items())),
        "missing_protocol_cells": sum(PROTOCOL_MISSING in e.get("issues", ()) for e in ledger_cells),
        "observed_cells_without_protocol": sum(
            PROTOCOL_MISSING in e.get("issues", ()) for e in ledger_cells if e["state"] == OBSERVED_CELL),
        "missing_attribute_counts": {k: len(v) for k, v in missing_attribute.items()},
        "protocol_evidence_gap_rows": sorted({m["row"] for m in missing_protocol}),
        "known_retired_rows_present": sorted({r["row"] for r in row_entries
                                              if r["basis"] == "retired_row"}),
    }


def _occurrence_counts(rows: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row] = counts.get(row, 0) + 1
    return counts


def _count(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def _share(row_entries, cls, total_weight):
    """Share of all non-empty ranking cells owned by rows of ``cls``."""
    if not total_weight:
        return None
    weight = sum(r["nonzero_cells"] for r in row_entries if r["class"] == cls)
    return round(weight / total_weight, 6)


def _summarise(row_entries, diagnostics, rows) -> dict[str, Any]:
    """Compact ``DataFrame.attrs`` summary for callers that only need counts."""
    return {
        "score_provenance": {
            "rows_retained": len(rows),
            "rows_with_observed_scores": sum(1 for e in row_entries if e["observed_cells"]),
            "class_by_row": {entry["row"]: entry["class"] for entry in row_entries},
            "observed_coverage": diagnostics["observed_coverage"],
            "insufficient_observed_rows": diagnostics["insufficient_observed_rows"],
            "policy": "exact provenance joins; no fuzzy or value-proximity matching",
        },
    }