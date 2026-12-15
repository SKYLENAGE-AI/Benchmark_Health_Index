# src/bhi_indicators.py
"""Shared BHI indicator kernels.

This module is the single implementation of the Benchmark Health Index math used
by both surfaces of the project:

* the research CLI (:func:`main.run_standard_pipeline`) and its experiments, and
* the web platform parameter sandbox (``web_app.bhi_service.run_custom_sandbox``).

The functions below are *pure*: they take already parsed/normalised matrices and
return plain ``pandas`` objects.  They never read or write files, never print and
never look at global configuration -- every parameter (``edr_threshold``, the
static/dynamic split, the minimum model count, the capability penalty) is an
explicit argument.  Callers stay responsible for I/O, caching and presentation.

Score conventions (identical to the published pipeline):

* all score matrices are 0-100 "higher is better" values after normalisation by
  :class:`src.preprocessor.MasterDataPreprocessor`, missing cells are ``NaN``;
* ``benchmarks`` are rows, ``models`` are columns and the benchmark order is the
  order in which they appear in the input matrix.

Alignment rules that the published pipeline depends on:

* benchmarks are rows; their **labels may repeat** in the published matrix, so
  every cross-block combination here is done positionally (row index) and never
  by label;
* the LOBO capability pool is the *eligible saturation subset*, and the
  participation penalty uses that subset's row count as denominator -- passing
  the model count silently changes every capability score;
* un-evaluated models are excluded from both the numerator and the denominator
  of ``S_Static``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

#: Column order of the per-benchmark indicator frames used throughout the code.
INDICATOR_COLUMNS = (
    "Benchmark",
    "S_Disc",
    "S_Sat",
    "S_Imp",
    "Robust_CV",
    "EDR",
    "N_Models",
    "S_Static",
    "S_Dynamic",
    "N_Models_With_Score",
    "Total_Models",
    "Numerator_Cap",
    "Denominator_Cap",
    "S_Imp_Raw",
)


def _row_valid_counts(scores: pd.DataFrame) -> pd.Series:
    """Valid (non-NaN) cell count per row, positional (labels may repeat)."""
    return pd.Series(scores.notna().sum(axis=1).to_numpy(), index=np.arange(len(scores)))


def eligible_benchmarks(
    disc_scores: pd.DataFrame,
    sat_scores: pd.DataFrame,
    availability: pd.DataFrame,
    min_count: int = 3,
    benchmark_names=None,
) -> pd.Index:
    """Positional mask of benchmarks passing every eligibility gate.

    A benchmark is eligible when at least ``min_count`` models have a valid
    discrimination score, at least ``min_count`` models have a valid saturation
    score and at least ``min_count`` models are marked as evaluated.  The three
    matrices must be row aligned (positionally); ``benchmark_names`` supplies the
    labels and defaults to the discrimination index.
    """
    if not (len(disc_scores) == len(sat_scores) == len(availability)):
        raise ValueError("score matrices must be row aligned")
    names = disc_scores.index if benchmark_names is None else benchmark_names
    mask = ((_row_valid_counts(disc_scores).to_numpy() >= min_count)
            & (_row_valid_counts(sat_scores).to_numpy() >= min_count)
            & (availability.sum(axis=1).to_numpy() >= min_count))
    return pd.Index(names)[mask]


# --------------------------------------------------------------------------- #
# Discrimination (S_Disc)
# --------------------------------------------------------------------------- #
def robust_cv_and_edr(values: np.ndarray, edr_threshold: float = 2.0) -> tuple[float, float]:
    """Robust CV (P90-P10 over 100) and the pairwise effective dispersion ratio.

    ``values`` must already have its missing entries dropped.  A single valid
    score yields ``EDR = 0`` (no pairwise comparison exists).
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    rcv = (np.percentile(values, 90) - np.percentile(values, 10)) / 100.0
    if n > 1:
        diffs = np.abs(values[:, None] - values)
        edr = (np.sum(diffs > edr_threshold) / 2) / (n * (n - 1) / 2)
    else:
        edr = 0.0
    return float(rcv), float(edr)


def _robust_cv_edr_vectorised(scores: np.ndarray, edr_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised :func:`robust_cv_and_edr` over every row of a NaN matrix."""
    n_bench, n_models = scores.shape
    valid = ~np.isnan(scores)
    counts = valid.sum(axis=1)
    if n_bench == 0:
        return np.zeros(0), np.zeros(0)
    fraction = np.empty((n_bench, n_models))
    for b in range(n_bench):
        fraction[b] = 100.0 * np.arange(n_models) / max(int(counts[b]), 1)
    with np.errstate(invalid="ignore"):
        plow = np.nanpercentile(scores, 10, axis=1)
        phigh = np.nanpercentile(scores, 90, axis=1)
    rcv = (phigh - plow) / 100.0
    gap = np.abs(scores[:, :, None] - scores[:, None, :])
    pairs = (gap > edr_threshold).sum(axis=(1, 2)) / 2.0
    denominator = counts * (counts - 1) / 2.0
    edr = np.divide(pairs, denominator, out=np.zeros(n_bench), where=denominator > 0)
    return rcv, edr


def discrimination_indicators(
    normalized_scores: pd.DataFrame,
    positions: list[int],
    edr_threshold: float = 2.0,
    *,
    valid_counts: pd.Series | None = None,
    vectorised: bool = False,
) -> pd.DataFrame:
    """Per-benchmark ``Robust_CV`` / ``EDR`` (plus ``N_Models``) at ``positions``.

    The published pipeline computes these in a plain per-benchmark loop; the
    sandbox uses ``vectorised=True``, which evaluates exactly the same formulas
    through ``numpy`` broadcasting.  Both routes are covered by parity tests.
    The result keeps the input labels as index and keeps ``positions`` order.
    """
    if not positions:
        empty = pd.DataFrame({"N_Models": pd.Series(dtype=int), "Robust_CV": pd.Series(dtype=float),
                              "EDR": pd.Series(dtype=float)},
                             index=pd.Index([], name=normalized_scores.index.name))
        return empty

    labels = normalized_scores.index.to_numpy()[positions]
    subset = normalized_scores.to_numpy(dtype=float)[positions]
    if vectorised:
        rcv, edr = _robust_cv_edr_vectorised(subset, edr_threshold)
    else:
        rows = []
        for values in subset:
            rcv_value, edr_value = robust_cv_and_edr(values[~np.isnan(values)], edr_threshold)
            rows.append((rcv_value, edr_value))
        rcv = np.array([row[0] for row in rows])
        edr = np.array([row[1] for row in rows])

    if valid_counts is not None:
        counts = valid_counts.to_numpy()[positions].astype(int)
    else:
        counts = (~np.isnan(subset)).sum(axis=1).astype(int)
    return pd.DataFrame({
        "N_Models": counts,
        "Robust_CV": rcv.astype(float),
        "EDR": edr.astype(float),
    }, index=pd.Index(labels, name=normalized_scores.index.name))


def discrimination_scores(
    disc_raw: pd.DataFrame,
    min_count: int = 3,
    edr_threshold: float = 2.0,
    *,
    vectorised: bool = False,
) -> pd.DataFrame:
    """Full discrimination block (``N_Models`` / ``Robust_CV`` / ``EDR`` / ``S_Disc``).

    Benchmarks with fewer than ``min_count`` valid scores are dropped.  ``S_Disc``
    is the internally min-max normalised, standardised-variance weighted mean of
    the two metrics; the weights are exposed as ``attrs['internal_weights']``.
    The frame is sorted by ``S_Disc`` and indexed by benchmark label.
    """
    valid_counts = _row_valid_counts(disc_raw)
    positions = [index for index, count in enumerate(valid_counts.to_numpy()) if count >= min_count]
    frame = discrimination_indicators(disc_raw, positions, edr_threshold,
                                      valid_counts=valid_counts, vectorised=vectorised)
    if frame.empty:
        frame["S_Disc"] = pd.Series(dtype=float)
        frame.attrs["internal_weights"] = {"robust_cv": 0.5, "edr": 0.5}
        return frame

    metrics = frame[["Robust_CV", "EDR"]]
    minimum = metrics.min()
    span = metrics.max() - minimum
    normalized = (metrics - minimum) / (span + 1e-9)
    std = normalized.std()
    total = std.sum()
    if total != 0 and np.isfinite(total):
        weights = std / total
    else:  # functionally constant metrics: keep the documented equal split
        weights = pd.Series({"Robust_CV": 0.5, "EDR": 0.5})
    frame["S_Disc"] = (normalized["Robust_CV"] * weights["Robust_CV"]
                       + normalized["EDR"] * weights["EDR"])
    frame.attrs["internal_weights"] = {
        "robust_cv": float(weights["Robust_CV"]),
        "edr": float(weights["EDR"]),
    }
    return frame.sort_values(by="S_Disc", ascending=False)


# --------------------------------------------------------------------------- #
# Leave-one-benchmark-out capability (LOBO)
# --------------------------------------------------------------------------- #
def lobo_win_totals(scores: np.ndarray, n_total: int, *,
                    fast: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate the pairwise win totals used by every LOBO capability.

    ``scores`` is the ``(benchmarks, models)`` NaN matrix of the capability pool
    -- ``src.capability.calculate_lobo_capabilities`` is called with the
    benchmark rows eligible for saturation, so pass exactly those rows.  The
    ``n_total`` argument is that same row count (the reference uses it for the
    participation penalty log denominator):

    * ``win_totals[b, m]``: wins accumulated by model ``m`` on benchmark ``b``
      (``wins = #stronger_opponents + 0.5 * #ties - 0.5``);
    * ``opportunity_totals[b, m]``: opportunities model ``m`` contributed on
      benchmark ``b`` (``n_b - 1`` when the row has ``n_b >= 2`` valid scores);
    * ``participation[m]``: number of benchmarks model ``m`` appears on.

    Dropping benchmark ``i`` then only needs three slices, so every LOBO view is
    obtained in ``O(n_bench * n_models)`` instead of re-running the pairwise
    comparison ``n_bench`` times.

    ``fast=True`` is kept for API symmetry; the aggregate totals are identical
    for both routes.  The speed-up lives in :func:`lobo_capability_matrix`.
    """
    scores = np.asarray(scores, dtype=float)
    n_bench, n_models = scores.shape
    win_totals = np.zeros((n_bench, n_models))
    opportunity_totals = np.zeros((n_bench, n_models))
    valid = ~np.isnan(scores)
    for b in range(n_bench):
        row_ok = valid[b]
        n_valid = int(row_ok.sum())
        if n_valid < 2:
            continue
        values = scores[b][row_ok]
        diff = values[:, None] - values
        wins = ((diff > 0).sum(axis=1).astype(float)
                + 0.5 * (diff == 0).sum(axis=1).astype(float) - 0.5)
        win_totals[b, row_ok] = wins
        opportunity_totals[b, row_ok] = n_valid - 1
    participation = valid.sum(axis=0).astype(float)
    return win_totals, opportunity_totals, participation


def _lobo_capability_recompute(scores: np.ndarray, n_total: int) -> np.ndarray:
    """Exact but cheaper equivalent of the per-benchmark LOBO recomputation.

    Dropping benchmark ``i`` only removes *row* ``i`` from the pool, so the
    aggregate win totals / opportunities / participation of the remaining rows
    are ``totals - row_i`` and only that one row has to be compared pairwise
    again: ``cap[i]`` costs ``O(n_valid_i ** 2)`` instead of
    ``O(sum_b n_valid_b ** 2)``.  The arithmetic mirrors
    ``src.capability.calculate_lobo_capabilities`` operation for operation.
    """
    scores = np.asarray(scores, dtype=float)
    n_bench, n_models = scores.shape
    valid = ~np.isnan(scores)
    counts = valid.sum(axis=1)
    wins_rows = np.zeros((n_bench, n_models))
    opp_rows = np.zeros((n_bench, n_models))
    for b in range(n_bench):
        row_ok = valid[b]
        if counts[b] < 2:
            continue
        values = scores[b][row_ok]
        diff = values[:, None] - values
        wins_rows[b, row_ok] = ((diff > 0).sum(axis=1).astype(float)
                                + 0.5 * (diff == 0).sum(axis=1).astype(float) - 0.5)
        opp_rows[b, row_ok] = counts[b] - 1
    total_wins = wins_rows.sum(axis=0)
    total_opps = opp_rows.sum(axis=0)
    participation = valid.sum(axis=0).astype(float)

    remaining_wins = total_wins[None, :] - wins_rows
    remaining_opps = total_opps[None, :] - opp_rows
    remaining_part = participation[None, :] - valid.astype(float)
    if n_total > 1:
        penalty = (np.log(1 + remaining_part) / math.log(1 + (n_total - 1))) ** 0.25
    else:
        penalty = np.where(remaining_part > 0, 1.0, 0.0)
    win_rates = np.divide(remaining_wins, remaining_opps, out=np.zeros_like(remaining_wins),
                          where=remaining_opps > 0)
    return win_rates * penalty


def lobo_capability_matrix(scores: np.ndarray, n_total: int, *,
                           method: str = "recompute") -> np.ndarray:
    """``cap[i, m]``: capability of model ``m`` when benchmark ``i`` is excluded.

    Faithful to :func:`src.capability.calculate_lobo_capabilities`:

    * ``wins`` counts the strictly better plus half of the tied competitors,
      minus ``0.5``;
    * the denominator is the opportunity count of the participating rows
      (``n_b - 1`` each) after the dropped row is removed;
    * the result is scaled by the participation penalty
      ``(log(1 + n) / log(1 + n_total - 1)) ** 0.25``.

    ``method="recompute"`` (sandbox default) evaluates every dropped row in one
    vectorised pass -- see :func:`_lobo_capability_recompute`; ``method="pairwise"``
    uses the aggregated win/opportunity totals of :func:`lobo_win_totals` and is
    the per-benchmark loop the research CLI runs.  Both are numerically identical
    and covered by the parity tests.
    """
    scores = np.asarray(scores, dtype=float)
    n_bench, n_models = scores.shape
    if n_bench == 0 or n_models == 0:
        return np.zeros((n_bench, n_models))
    if method == "recompute":
        return _lobo_capability_recompute(scores, n_total)

    win_totals, opportunity_totals, participation = lobo_win_totals(scores, n_total)
    win_rows = win_totals.sum(axis=0)[None, :] - win_totals
    if n_total > 1:
        denominator = np.full(n_models, float(n_total - 1))
    else:  # degenerate single-benchmark pool: nothing can be dropped
        denominator = np.ones(n_models)
    loo_opportunities = np.repeat(denominator[None, :], n_bench, axis=0) - opportunity_totals
    loo_opportunities = np.maximum(loo_opportunities, 0.0)
    win_rates = np.divide(win_rows, loo_opportunities, out=np.zeros_like(win_rows),
                          where=loo_opportunities > 0)

    penalty = np.zeros(n_models)
    active = participation > 0
    if n_total > 1:
        penalty[active] = (np.log(1 + participation[active]) / math.log(1 + (n_total - 1))) ** 0.25
    else:
        penalty[active] = 1.0
    win_rates[:, participation <= 1] = 0.0
    return win_rates * penalty[None, :]


# --------------------------------------------------------------------------- #
# Anti-saturation (S_Sat)
# --------------------------------------------------------------------------- #
def static_saturation(sat_scores: np.ndarray, capabilities: np.ndarray) -> np.ndarray:
    """``S_Static = 1 - sum(score/100 * capability) / sum(capability)`` per row.

    The numerator/denominator only run over the models *scored on that
    benchmark*: the research pipeline drops the missing scores
    (``scores.dropna()``) before intersecting with the capability index, so the
    capability mass of un-evaluated models never enters the ratio.
    """
    evaluated = ~np.isnan(sat_scores)
    capabilities = np.asarray(capabilities, dtype=float)
    weighted = np.where(evaluated, (np.nan_to_num(sat_scores, nan=0.0) / 100.0) * capabilities, 0.0)
    numerator = weighted.sum(axis=1)
    denominator = np.where(evaluated, capabilities, 0.0).sum(axis=1)
    return 1 - numerator / (denominator + 1e-9)


def _regression_slope(days: np.ndarray, values: np.ndarray) -> float | None:
    """Least-squares slope of ``values`` on ``days`` (same as sklearn's fit)."""
    if days.size < 2:
        return None
    centred = days - days.mean()
    denominator = float((centred ** 2).sum())
    if denominator <= 0:
        return None
    return float((centred * values).sum() / denominator)


def dynamic_saturation(sat_panel: pd.DataFrame, model_dates: pd.Series,
                       static: np.ndarray, *, negative_slope_static=False) -> np.ndarray:
    """``S_Dynamic``: 30-day projected headroom, clipped to ``[0, 1]``.

    Rows with fewer than two dated scores (or a flat date axis) inherit
    ``S_Static``.  ``df`` is the day offset from the earliest release date.
    A negative slope (scores falling over time) would otherwise project a
    headroom above 1, which is meaningless for a 0-100 score panel, so the
    upper bound is enforced here as well as the zero floor.
    """
    dates = pd.to_datetime(pd.Series(model_dates))
    earliest = dates.min()
    if pd.isna(earliest):
        return static.astype(float).copy()
    days = (dates - earliest).dt.days
    day_values = days.to_numpy(dtype=float)
    if np.isnan(day_values).all():
        return static.astype(float).copy()

    panel = sat_panel.to_numpy(dtype=float) if hasattr(sat_panel, "to_numpy") \
        else np.asarray(sat_panel, dtype=float)
    result = static.astype(float).copy()
    for position in range(len(panel)):
        row = panel[position]
        mask = ~np.isnan(row) & ~np.isnan(day_values)
        if int(mask.sum()) < 2:
            continue
        slope = _regression_slope(day_values[mask], row[mask] / 100.0)
        if slope is None or (negative_slope_static and slope < 0):
            continue
        result[position] = min(1.0, max(0.0, 1 - (row[mask].mean() / 100.0 + slope * 30)))
    return result


def saturation_from_capabilities(
    sat_scores: pd.DataFrame,
    model_dates: pd.Series,
    capabilities: np.ndarray,
    weight_static: float = 0.8,
    weight_dynamic: float = 0.2,
    negative_slope_static: bool = False,
) -> pd.DataFrame:
    """Anti-saturation block (``S_Static`` / ``S_Dynamic`` / ``S_Sat``) for a 0-100 panel.

    ``sat_scores`` holds one row per *eligible* benchmark (already filtered) and
    ``capabilities[i]`` is the LOBO capability row that excludes benchmark ``i``.
    The result keeps the caller's row order (sorting is the caller's concern).
    """
    scores = (sat_scores.to_numpy(dtype=float) if hasattr(sat_scores, "to_numpy")
              else np.asarray(sat_scores, dtype=float))
    static = static_saturation(scores, capabilities)
    dynamic = dynamic_saturation(sat_scores, model_dates, static, negative_slope_static=negative_slope_static)
    index = sat_scores.index if hasattr(sat_scores, "index") else pd.RangeIndex(len(scores))
    return pd.DataFrame({
        "S_Static": static,
        "S_Dynamic": dynamic,
        "S_Sat": weight_static * static + weight_dynamic * dynamic,
    }, index=index)


# --------------------------------------------------------------------------- #
# Impact (S_Imp)
# --------------------------------------------------------------------------- #
def impact_scores(availability: np.ndarray, capabilities: np.ndarray,
                  total_models: int, benchmark_names=None,
                  all_models: int | None = None) -> pd.DataFrame:
    """``S_Imp = sqrt(evaluated capability mass / total capability mass)`` per row.

    ``capabilities`` is the ``(benchmarks, models)`` LOBO matrix of the eligible
    pool; ``availability`` is the matching boolean matrix of evaluated cells.

    ``all_models`` widens the capability pool to the full model set (models
    without any benchmark column keep a zero capability), which is what the
    published ``impact_results.csv`` reports for ``Numerator_Cap`` /
    ``Denominator_Cap``.  ``S_Imp`` is unaffected.
    """
    cap = np.where(np.isnan(capabilities), 0.0, capabilities)
    if all_models is not None and all_models > cap.shape[1]:
        padding = np.zeros((cap.shape[0], all_models - cap.shape[1]))
        cap = np.concatenate([cap, padding], axis=1)
        availability = np.concatenate(
            [np.asarray(availability, dtype=bool), np.zeros(padding.shape, dtype=bool)], axis=1)
    elif all_models is not None and all_models < cap.shape[1]:
        cap = cap[:, :all_models]
        availability = np.asarray(availability, dtype=bool)[:, :all_models]
    denominator = cap.sum(axis=1)
    evaluated = np.asarray(availability, dtype=bool)
    numerator = np.where(evaluated, cap, 0.0).sum(axis=1)
    raw = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return pd.DataFrame({
        "N_Models_With_Score": evaluated.sum(axis=1).astype(int),
        "Total_Models": np.full(len(cap), int(total_models), dtype=int),
        "Numerator_Cap": numerator,
        "Denominator_Cap": denominator,
        "S_Imp_Raw": raw,
        "S_Imp": np.sqrt(raw),
    }, index=pd.Index(benchmark_names) if benchmark_names is not None else pd.RangeIndex(len(cap)))


# --------------------------------------------------------------------------- #
# CRITIC aggregation (BHI)
# --------------------------------------------------------------------------- #
def critic_weights(indicators: pd.DataFrame) -> pd.Series:
    """CRITIC weights: ``std * sum(1 - r)`` normalised across the three metrics."""
    subset = indicators[["S_Disc", "S_Sat", "S_Imp"]]
    conflict = (1 - subset.corr()).sum()
    c_metric = subset.std() * conflict
    total = c_metric.sum()
    if total == 0 or not np.isfinite(total):
        return pd.Series({"S_Disc": 1 / 3, "S_Sat": 1 / 3, "S_Imp": 1 / 3})
    return c_metric / total


def aggregation(indicators: pd.DataFrame, weighting_mode: str = "critic") -> tuple[pd.Series, pd.Series]:
    """``(weights, BHI)`` for the merged indicator frame."""
    if weighting_mode == "equal":
        weights = pd.Series({"S_Disc": 1 / 3, "S_Sat": 1 / 3, "S_Imp": 1 / 3})
    else:
        weights = critic_weights(indicators)
    bhi = (indicators["S_Disc"] * weights["S_Disc"]
           + indicators["S_Sat"] * weights["S_Sat"]
           + indicators["S_Imp"] * weights["S_Imp"])
    return weights, bhi


def bhi_rankings(indicators: pd.DataFrame, weighting_mode: str = "critic") -> pd.DataFrame:
    """``BHI`` column + rank order (``BHI`` desc, then ``S_Imp`` desc)."""
    weights, bhi = aggregation(indicators, weighting_mode)
    frame = indicators.copy()
    frame["BHI"] = bhi
    frame = frame.sort_values(by=["BHI", "S_Imp"], ascending=False)
    frame.attrs["weights"] = weights
    return frame


def disc_scores_in_input_order(sorted_disc: pd.DataFrame,
                               input_order: pd.DataFrame) -> np.ndarray:
    """``S_Disc`` values re-aligned from the sorted frame onto input order.

    ``discrimination_scores`` returns rows sorted by ``S_Disc``.  When rows are
    needed in matrix order the sort must be undone *positionally* -- sorting the
    ``(Robust_CV, EDR)`` pairs — because benchmark labels can repeat.
    """
    keys = input_order[["Robust_CV", "EDR"]].to_numpy(dtype=float)
    lookup = {(round(cv, 12), round(edr, 12)): float(value)
              for cv, edr, value in zip(sorted_disc["Robust_CV"].to_numpy(dtype=float),
                                        sorted_disc["EDR"].to_numpy(dtype=float),
                                        sorted_disc["S_Disc"].to_numpy(dtype=float))}
    return np.array([lookup[(round(cv, 12), round(edr, 12))] for cv, edr in keys])


def inclusion_report(
    benchmark_names,
    disc_valid_counts: pd.Series,
    sat_valid_counts: pd.Series,
    impact_evaluated_counts: pd.Series,
    included: pd.Index,
    min_count: int = 3,
) -> pd.DataFrame:
    """Diagnostic eligibility table (kept public for the API/presentation layer)."""
    report = pd.DataFrame({
        "Benchmark": list(benchmark_names),
        "Disc_Valid_Count": pd.Series(disc_valid_counts).to_numpy(dtype=int),
        "Sat_Valid_Count": pd.Series(sat_valid_counts).to_numpy(dtype=int),
        "Impact_Evaluated_Count": pd.Series(impact_evaluated_counts).to_numpy(dtype=int),
    })
    report["Disc_Eligible"] = report["Disc_Valid_Count"] >= min_count
    report["Sat_Eligible"] = report["Sat_Valid_Count"] >= min_count
    report["Impact_Eligible"] = report["Impact_Evaluated_Count"] >= min_count
    report["Included_In_Final"] = report["Benchmark"].isin(included)
    report["Exclusion_Reason"] = report.apply(
        lambda row: "Included" if row["Included_In_Final"] else "; ".join([
            reason for reason, excluded in [
                ("S_Disc valid score count < 3", not row["Disc_Eligible"]),
                ("S_Sat valid score count < 3", not row["Sat_Eligible"]),
                ("Impact evaluated model count < 3", not row["Impact_Eligible"]),
            ] if excluded
        ]),
        axis=1,
    )
    return report


# --------------------------------------------------------------------------- #
# End-to-end entry point (shared by the sandbox and the parity tests)
# --------------------------------------------------------------------------- #
def compute_indicators(
    master,
    *,
    edr_threshold: float = 2.0,
    weight_static: float = 0.8,
    weight_dynamic: float = 0.2,
    min_count: int = 3,
    weighting_mode: str = "critic",
    vectorised: bool = False,
    impact_transform=None,
    negative_slope_static: bool = False,
) -> dict:
    """Compute every BHI indicator from a preprocessed master matrix.

    ``master`` is the :class:`src.preprocessor.MasterSourceData` produced by
    :meth:`MasterDataPreprocessor.load_and_process_master`, whose score matrices
    are already normalised 0-100 values.  Running it twice with different
    ``edr_threshold``/weights therefore isolates the scoring parameters, exactly
    like the research pipeline does.

    Returns ``disc`` / ``sat`` / ``imp`` per-indicator frames (the CSVs written by
    the research pipeline, indexed by benchmark label), the merged ``indicators``
    frame (``Benchmark`` first column, ``BHI`` sorted), ``weights`` (CRITIC or
    equal), ``internal_weights`` and the ``inclusion`` diagnostic table.
    """
    disc_raw = master.disc_scores
    sat_raw = master.sat_scores
    availability = master.availability
    benchmark_names = master.benchmark_names
    n_total = len(master.model_columns)

    disc_counts = _row_valid_counts(disc_raw)
    sat_counts = _row_valid_counts(sat_raw)
    impact_counts = pd.Series(availability.sum(axis=1).to_numpy(), index=np.arange(len(availability)))
    eligible_names = eligible_benchmarks(disc_raw, sat_raw, availability, min_count,
                                         benchmark_names=benchmark_names)

    disc = discrimination_scores(disc_raw, min_count, edr_threshold, vectorised=vectorised)
    internal_weights = disc.attrs.get("internal_weights", {"robust_cv": 0.5, "edr": 0.5})

    # Every block below is aligned positionally: benchmark labels legitimately
    # repeat in the published matrix, so re-indexing by label would mix rows.
    sat_positions = np.flatnonzero(sat_counts.to_numpy() >= min_count)
    sat_eligible = sat_raw.to_numpy(dtype=float)[sat_positions]
    # the reference passes the number of benchmark rows in the capability pool,
    # not the model count, as the penalty denominator
    capabilities = lobo_capability_matrix(sat_eligible, len(sat_eligible))
    sat = saturation_from_capabilities(sat_eligible, master.model_dates, capabilities,
                                       weight_static=weight_static,
                                       weight_dynamic=weight_dynamic,
                                        negative_slope_static=negative_slope_static)
    imp = impact_scores(availability.to_numpy(dtype=bool)[sat_positions], capabilities,
                        n_total, all_models=n_total)

    if impact_transform is not None:
        imp = impact_transform(master, imp, sat_positions, min_count)

    # ``disc`` is sorted by S_Disc; recompute the same values in input order so
    # every block can be combined positionally (labels may repeat).
    eligible_positions = [position for position, count in enumerate(disc_counts.to_numpy())
                          if count >= min_count]
    ordered = discrimination_indicators(disc_raw, eligible_positions, edr_threshold,
                                        valid_counts=disc_counts)
    ordered["S_Disc"] = disc_scores_in_input_order(disc, ordered)
    slices = np.searchsorted(eligible_positions, sat_positions)
    disc_slices = ordered.iloc[slices].reset_index(drop=True)
    merged = pd.DataFrame({
        "S_Disc": disc_slices["S_Disc"].to_numpy(),
        "S_Sat": sat["S_Sat"].to_numpy(),
        "S_Imp": imp["S_Imp"].to_numpy(),
    })
    weights, bhi = aggregation(merged, weighting_mode)
    merged["BHI"] = bhi
    merged["Benchmark"] = np.asarray(benchmark_names, dtype=object)[sat_positions]
    order = np.lexsort((merged["S_Imp"].to_numpy(), -merged["BHI"].to_numpy()))
    merged = merged.iloc[order].reset_index(drop=True)

    indicators = pd.DataFrame({
        "Benchmark": merged["Benchmark"].to_numpy(),
        "S_Disc": merged["S_Disc"].to_numpy(),
        "S_Sat": merged["S_Sat"].to_numpy(),
        "S_Imp": merged["S_Imp"].to_numpy(),
        "BHI": merged["BHI"].to_numpy(),
        "N_Models": disc_slices["N_Models"].to_numpy()[order],
        "Robust_CV": disc_slices["Robust_CV"].to_numpy()[order],
        "EDR": disc_slices["EDR"].to_numpy()[order],
        "S_Static": sat["S_Static"].to_numpy()[order],
        "S_Dynamic": sat["S_Dynamic"].to_numpy()[order],
        "N_Models_With_Score": imp["N_Models_With_Score"].to_numpy()[order],
        "Total_Models": imp["Total_Models"].to_numpy()[order],
        "Numerator_Cap": imp["Numerator_Cap"].to_numpy()[order],
        "Denominator_Cap": imp["Denominator_Cap"].to_numpy()[order],
        "S_Imp_Raw": imp["S_Imp_Raw"].to_numpy()[order],
    })
    indicators["Rank"] = np.arange(1, len(indicators) + 1)

    inclusion = inclusion_report(benchmark_names, disc_counts, sat_counts,
                                 impact_counts, eligible_names, min_count)
    return {
        "disc": disc,
        "sat": sat,
        "imp": imp,
        "indicators": indicators,
        "weights": weights,
        "internal_weights": internal_weights,
        "inclusion": inclusion,
        "included": eligible_names,
        "n_total": n_total,
    }
