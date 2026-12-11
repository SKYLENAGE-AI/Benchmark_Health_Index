"""Deterministic tests for :mod:`web_app.score_provenance`.

Run with::

    python -m unittest web_app.test_score_provenance -v

All fixtures are small in-memory frames and plain dicts: no network, no real
snapshot, no writes to ``data/``.  They pin the two rules that matter most:

* the ledger only ever attributes a cell through an **exact** row/column join
  (aliases and model-identity normalisation are explicit, never fuzzy);
* a missing publication/harness attribute is a *presence* diagnostic, never a
  claim that the number is fabricated.
"""
from __future__ import annotations

import json
import math
import unittest

import pandas as pd

from web_app import score_provenance as sp

META = ["GitHub", "HuggingFace", "ModelScope", "benchmark_date", "gh_likes",
        "gh_forks", "hf_likes", "hf_downloads", "Category"]


def frame_of(rows: list[dict], models: list[str], *, meta: bool = True) -> pd.DataFrame:
    """Build a ranking frame in the daily matrix layout."""
    records = []
    for row in rows:
        record = {"Benchmark": row["Benchmark"]}
        record.update({m: row.get(m, "") for m in models})
        if meta:
            record.update({"GitHub": "https://github.com/example/x", "HuggingFace": "x/y",
                           "ModelScope": "x-y", "benchmark_date": "2026-12-07",
                           "gh_likes": "10", "gh_forks": "2", "hf_likes": "3",
                           "hf_downloads": "40", "Category": "coding"})
        records.append(record)
    return pd.DataFrame(records, columns=["Benchmark", *models, *(META if meta else [])])


def observation(model_column: str, score: float, *, status: str = "accepted",
                source_id: str = "src_a", protocol: str = "", **extra) -> dict:
    return {
        "benchmark": "Reported [Vendor report: shared]", "raw_benchmark": "Reported",
        "model": f"{model_column} (max)", "matrix_model": model_column,
        "score": score, "raw_score": f"{score}", "status": status,
        "source_id": source_id, "publisher": "Vendor", "source_url": "https://example.test/report",
        "locator": "table=1;row=2;column=3", "observed_at": "2026-12-08T05:01:25+00:00",
        "protocol": protocol, **extra,
    }


def board_cell(benchmark: str, model_column: str, value_written: str, *, status: str = "accepted",
               protocol: str = "", **extra) -> dict:
    return {
        "benchmark": benchmark, "model_column": model_column, "value_written": value_written,
        "score": None, "raw_score": value_written, "source_id": "official_x",
        "publisher": "Official", "source_url": "https://example.test/board",
        "locator": "row=3", "observed_at": "2026-12-08T00:00:00+00:00",
        "protocol": protocol, "status": status, **extra,
    }


class ParsingTests(unittest.TestCase):
    def test_blank_like_tokens_are_missing(self):
        for raw in ("", "   ", "N/A", "—", "-", "unknown", None, float("nan")):
            self.assertEqual(sp.parse_cell(raw)["scale"], "missing", msg=repr(raw))

    def test_single_values_are_never_rescaled(self):
        self.assertEqual(sp.parse_cell("42.5")["value"], 42.5)
        self.assertEqual(sp.parse_cell("0.42")["value"], 0.42)
        self.assertEqual(sp.parse_cell("0.42")["scale"], "unit_interval")

    def test_fraction_pairs_are_percent_scaled_only_when_requested(self):
        self.assertEqual(sp.parse_cell("0.5/0.8")["pair"], (0.5, 0.8))
        self.assertEqual(sp.parse_cell("0.5/0.8", unit_interval=True)["pair"], (50.0, 80.0))
        self.assertEqual(sp.parse_cell("12/40", unit_interval=True)["pair"], (12.0, 40.0))

    def test_attribute_presence_ignores_placeholders(self):
        self.assertFalse(sp.present(""))
        self.assertFalse(sp.present("N/A"))
        self.assertTrue(sp.present("https://example.test"))


class ExactJoinTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame_of(
            [{"Benchmark": "Reported [Vendor report: shared]", "Model A": "0.75", "Model B": "0.5"},
             {"Benchmark": "Legacy Row", "Model A": "55.0", "Model B": "44.0"},
             {"Benchmark": "Demo Row", "Model A": "12.0", "Model B": "13.0"}],
            ["Model A", "Model B"])
        self.evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0), observation("Model B", 50.0)]}}

    def test_observed_values_are_kept_and_others_blanked(self):
        out, ledger = sp.build_score_provenance(self.frame, self.evidence)
        self.assertEqual(out.loc[0, "Model A"], "0.75")
        self.assertEqual(out.loc[0, "Model B"], "0.5")
        self.assertEqual(out.loc[1, "Model A"], "")
        self.assertEqual(out.loc[2, "Model B"], "")
        self.assertEqual(len(out), len(self.frame))

    def test_ledger_shape_and_value(self):
        _, ledger = sp.build_score_provenance(self.frame, self.evidence)
        json.dumps(ledger)  # JSON-safe
        keys = [(c["row"], c["model_column"]) for c in ledger["cells"]]
        self.assertEqual(keys, [("Reported [Vendor report: shared]", "Model A"),
                                ("Reported [Vendor report: shared]", "Model B"),
                                ("Legacy Row", "Model A"), ("Legacy Row", "Model B"),
                                ("Demo Row", "Model A"), ("Demo Row", "Model B")])
        first = ledger["cells"][0]
        self.assertEqual(first["value"], 0.75)
        self.assertTrue(first["observed"])
        self.assertEqual(first["state"], sp.OBSERVED_CELL)
        self.assertEqual(first["source_id"], "src_a")
        self.assertEqual(first["locator"], "table=1;row=2;column=3")
        self.assertEqual(first["status"], sp.ACCEPTED)

    def test_metadata_columns_are_passed_through(self):
        out, _ = sp.build_score_provenance(self.frame, self.evidence)
        for column in META:
            self.assertEqual(out.loc[1, column], self.frame.loc[1, column], msg=column)

    def test_no_value_proximity_matching(self):
        # Both cells are exact-join candidates, but neither value agrees with
        # the evidence (75.0 vs 0.75, 55.5 vs 55.0): both are rejected.
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 76.0)], "Legacy Row": [observation("Model A", 55.5)]}}
        out, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(out.loc[0, "Model A"], "")
        self.assertEqual(out.loc[1, "Model A"], "")
        reasons = [r["reasons"] for r in ledger["rejections"]
                   if "value_mismatch" in r["reasons"]]
        self.assertEqual(reasons, [["value_mismatch"], ["value_mismatch"]])
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 0)

    def test_no_fuzzy_row_matching(self):
        evidence = {"rows": {"Reported  [Vendor report: shared]": [observation("Model A", 75.0)],
                             "Reported [vendor report: shared]": [observation("Model A", 75.0)]}}
        out, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(out.loc[0, "Model A"], "")
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 0)
        self.assertEqual(len(ledger["unmatched_evidence"]), 2)
        self.assertTrue(all(u["reason"] == "row_not_in_ranking_frame"
                            for u in ledger["unmatched_evidence"]))

    def test_evidence_for_absent_model_is_reported_not_used(self):
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0), observation("Model Z", 60.0)]}}
        _, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 1)
        self.assertEqual([u["reason"] for u in ledger["unmatched_evidence"]],
                         ["model_column_not_in_ranking_frame"])


class AliasTests(unittest.TestCase):
    def test_ranking_alias_maps_legacy_label_to_evidence_row(self):
        frame = frame_of([{"Benchmark": "AA-LCR", "Model A": "0.7"}], ["Model A"])
        evidence = {"rows": {"AA-LCR [Vendor report: shared]": [observation("Model A", 70.0)]},
                    "ranking_aliases": {"AA-LCR": "AA-LCR [Vendor report: shared]"}}
        out, ledger = sp.build_score_provenance(frame, evidence)
        self.assertEqual(out.loc[0, "Model A"], "0.7")
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 1)

    def test_model_identity_normalisation_is_exact_key_equality(self):
        frame = frame_of([{"Benchmark": "Reported [Vendor report: shared]",
                           "GPT-4o mini": "0.5", "OpenAI o1": "0.4"}],
                         ["GPT-4o mini", "OpenAI o1"])
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("GPT-4o mini", 50.0), observation("OpenAI o1", 41.0)]}}
        out, ledger = sp.build_score_provenance(frame, evidence)
        self.assertEqual(out.loc[0, "GPT-4o mini"], "0.5")
        self.assertEqual(out.loc[0, "OpenAI o1"], "")
        self.assertIn(["value_mismatch"], [r["reasons"] for r in ledger["rejections"]])


class RowClassificationTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame_of(
            [{"Benchmark": "Reported [Vendor report: shared]", "Model A": "0.75"},
             {"Benchmark": "Official Row", "Model A": "61.0"},
             {"Benchmark": "Legacy Row", "Model A": "55.0"},
             {"Benchmark": "Demo Row", "Model A": "12.0"},
             {"Benchmark": "Retired Proxy", "Model A": "18.0"},
             {"Benchmark": "Mystery Row", "Model A": "31.0"}],
            ["Model A"])
        self.evidence = {"rows": {"Reported [Vendor report: shared]": [observation("Model A", 75.0)]}}

    def test_explicit_classes(self):
        _, ledger = sp.build_score_provenance(
            self.frame, self.evidence,
            legacy_sources={"demo_rows": ["Demo Row"], "legacy_rows": ["Legacy Row"],
                            "retired_rows": ["Retired Proxy"], "official_rows": ["Official Row"]})
        classes = {row["row"]: (row["class"], row["basis"]) for row in ledger["rows"]}
        report = "Reported [Vendor report: shared]"
        self.assertEqual(classes[report], (sp.OBSERVED, "cell_ledger"))
        self.assertEqual(classes["Official Row"], (sp.OBSERVED, "declared_official_row"))
        self.assertEqual(classes["Legacy Row"], (sp.LEGACY, "declared_legacy_row"))
        self.assertEqual(classes["Demo Row"], (sp.DEMO, "declared_demo_row"))
        self.assertEqual(classes["Retired Proxy"], (sp.DEMO, "retired_row"))
        self.assertEqual(classes["Mystery Row"], (sp.UNKNOWN, "no_provenance"))

    def test_unknown_rows_are_not_called_synthetic(self):
        out, ledger = sp.build_score_provenance(self.frame, self.evidence)
        mystery = next(r for r in ledger["rows"] if r["row"] == "Mystery Row")
        self.assertEqual(mystery["class"], sp.UNKNOWN)
        self.assertIn("not classed as synthetic", mystery["note"])
        mystery_cell = next(c for c in ledger["cells"] if c["row"] == "Mystery Row")
        self.assertEqual(mystery_cell["state"], sp.UNKNOWN_CELL)
        self.assertFalse(mystery_cell["observed"])
        self.assertEqual(out.loc[out["Benchmark"] == "Mystery Row", "Model A"].item(), "")
        # No inference from the value itself: 61.0 is not treated as a rate.
        official_like = next(c for c in ledger["cells"] if c["row"] == "Official Row")
        self.assertEqual(official_like["state"], sp.UNKNOWN_CELL)

    def test_legacy_and_unknown_share_diagnostics(self):
        _, ledger = sp.build_score_provenance(
            self.frame, self.evidence, legacy_sources={"legacy_rows": ["Legacy Row"]})
        diagnostics = ledger["diagnostics"]
        self.assertEqual(diagnostics["class_counts"][sp.LEGACY], 1)
        self.assertEqual(diagnostics["class_counts"][sp.UNKNOWN], 4)
        self.assertAlmostEqual(diagnostics["unknown_share_of_row_mean_scores"], 4 / 6, places=6)
        self.assertEqual(diagnostics["legacy_share_of_row_mean_scores"], round(1 / 6, 6))
        self.assertEqual(diagnostics["demo_share_of_row_mean_scores"], 0.0)

    def test_attribute_rows_are_metadata_not_scores(self):
        frame = frame_of([{"Benchmark": "Vendor", "Model A": "OpenAI"},
                          {"Benchmark": "Release Date", "Model A": "2026-01-01"},
                          {"Benchmark": "Reported [Vendor report: shared]", "Model A": "0.75"}],
                         ["Model A"])
        out, ledger = sp.build_score_provenance(frame, self.evidence)
        self.assertEqual(out.loc[0, "Model A"], "OpenAI")
        self.assertEqual(out.loc[1, "Model A"], "2026-01-01")
        self.assertEqual(out.loc[0, "Category"], "coding")
        classes = {row["row"]: row["basis"] for row in ledger["rows"]}
        self.assertEqual(classes["Vendor"], "attribute_row")
        self.assertEqual(len(ledger["cells"]), 1)

    def test_official_board_summary_row_counts_as_observed(self):
        frame = frame_of([{"Benchmark": "Board Row", "Model A": "61.0"}], ["Model A"])
        evidence = {"official_boards": [{"id": "b1", "benchmark": "Board Row", "status": "online"}]}
        _, ledger = sp.build_score_provenance(frame, evidence)
        row = ledger["rows"][0]
        self.assertEqual(row["class"], sp.OBSERVED)
        self.assertEqual(row["basis"], "official_board_summary")
        cell = ledger["cells"][0]
        # Classified observed, but a class is not cell-level provenance.
        self.assertEqual(cell["state"], sp.UNKNOWN_CELL)
        self.assertIn("no_cell_evidence_for_observed_row",
                      [r for r in ledger["diagnostics"]["rejection_reasons"]])


class ProtocolDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame_of([{"Benchmark": "Reported [Vendor report: shared]",
                                "Model A": "0.75", "Model B": "0.5"}], ["Model A", "Model B"])

    def test_missing_protocol_is_presence_diagnostic_not_assertion(self):
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0)]}}
        out, ledger = sp.build_score_provenance(self.frame, evidence)
        cell = ledger["cells"][0]
        self.assertTrue(cell["observed"])
        self.assertIn(sp.PROTOCOL_MISSING, cell["issues"])
        self.assertEqual(ledger["diagnostics"]["protocol_evidence_gap_rows"],
                         ["Reported [Vendor report: shared]"])
        self.assertEqual(ledger["diagnostics"]["observed_cells_without_protocol"], 1)
        # The score is still observed: missing protocol is not "synthetic".
        self.assertEqual(out.loc[0, "Model A"], "0.75")

    def test_protocol_present_clears_the_gap(self):
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0, protocol="pass@1, 1 shot, official harness")]}}
        _, ledger = sp.build_score_provenance(self.frame, evidence)
        cell = ledger["cells"][0]
        self.assertNotIn(sp.PROTOCOL_MISSING, cell.get("issues", []))
        self.assertEqual(ledger["diagnostics"]["missing_protocol_cells"], 0)
        self.assertEqual(ledger["diagnostics"]["protocol_evidence_gap_rows"], [])

    def test_missing_publisher_and_locator_are_counted(self):
        obs = observation("Model A", 75.0)
        obs.update(publisher="N/A", locator="")
        evidence = {"rows": {"Reported [Vendor report: shared]": [obs]}}
        _, ledger = sp.build_score_provenance(self.frame, evidence)
        counts = ledger["diagnostics"]["missing_attribute_counts"]
        self.assertEqual(counts[sp.PUBLISHER_MISSING], 1)
        self.assertEqual(counts[sp.LOCATOR_MISSING], 1)
        self.assertEqual(counts[sp.SOURCE_URL_MISSING], 0)

    def test_source_index_fills_publisher_and_url(self):
        obs = observation("Model A", 75.0)
        obs.update(publisher="", source_url="")
        evidence = {"rows": {"Reported [Vendor report: shared]": [obs]},
                    "sources": [{"id": "src_a", "url": "https://example.test/report",
                                 "stats": {"vendor": "Vendor"}}]}
        _, ledger = sp.build_score_provenance(self.frame, evidence)
        cell = ledger["cells"][0]
        self.assertEqual(cell["publisher"], "Vendor")
        self.assertEqual(cell["source_url"], "https://example.test/report")
        self.assertNotIn(sp.PUBLISHER_MISSING, cell["issues"])


class OfficialAndLiveBoardTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame_of([{"Benchmark": "Board Row", "Model A": "61.0", "Model B": "0.42"}],
                              ["Model A", "Model B"])

    def test_official_board_cells_with_value_written(self):
        evidence = {"official_board_cells": [
            board_cell("Board Row", "Model A", "61.0", protocol="pct resolved, official harness"),
            board_cell("Board Row", "Model B", "0.42", protocol="mean score 0-1")]}
        out, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(out.loc[0, "Model A"], "61.0")
        self.assertEqual(out.loc[0, "Model B"], "0.42")
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 2)
        self.assertEqual(ledger["diagnostics"]["missing_protocol_cells"], 0)
        kinds = {c["model_column"]: c["source_kind"] for c in ledger["cells"]}
        self.assertEqual(kinds, {"Model A": "official_board", "Model B": "official_board"})

    def test_live_board_cells_and_value_mismatch(self):
        evidence = {"live_board_cells": [board_cell("Board Row", "Model A", "60.0")]}
        out, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(out.loc[0, "Model A"], "")
        self.assertIn(["value_mismatch"], [r["reasons"] for r in ledger["rejections"]])
        self.assertEqual([c.get("source_kind") for c in ledger["cells"] if not c["observed"]],
                         ["live_board", None])

    def test_missing_value_written_is_identified_but_not_guessed(self):
        cell = board_cell("Board Row", "Model A", "")
        cell["score"] = 61.0
        _, ledger = sp.build_score_provenance(self.frame, {"official_board_cells": [cell]})
        entry = ledger["cells"][0]
        self.assertFalse(entry["observed"])
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 0)
        self.assertIn(["value_mismatch"], [r["reasons"] for r in ledger["rejections"]])

    def test_non_accepted_board_cells_are_rejected(self):
        evidence = {"official_board_cells": [
            board_cell("Board Row", "Model A", "61.0", status="conflict")]}
        out, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(out.loc[0, "Model A"], "")
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 0)
        self.assertEqual([r["reason"] for r in ledger["rejected_evidence"]],
                         ["board_status_conflict"])


class VendorStatusTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame_of([{"Benchmark": "Reported [Vendor report: shared]",
                                "Model A": "0.75", "Model B": "0.5"}], ["Model A", "Model B"])

    def test_conflict_and_alternate_effort_are_not_used(self):
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0),
            observation("Model B", 50.0, status="conflict"),
            observation("Model B", 50.0, status="alternate_effort", source_id="src_b")]}}
        out, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(out.loc[0, "Model A"], "0.75")
        self.assertEqual(out.loc[0, "Model B"], "")
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 1)
        self.assertEqual(ledger["diagnostics"]["evidence"]["rejected_alternates"], 2)

    def test_alternate_effort_does_not_mask_an_accepted_record(self):
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0, status="alternate_effort"),
            observation("Model A", 75.0)]}}
        _, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual(ledger["diagnostics"]["observed_cells"], 1)

    def test_value_written_is_preferred_when_present(self):
        obs = observation("Model A", 75.0)
        obs["value_written"] = "0.75"
        evidence = {"rows": {"Reported [Vendor report: shared]": [obs]}}
        _, ledger = sp.build_score_provenance(self.frame, evidence)
        cell = ledger["cells"][0]
        self.assertEqual(cell["value_written"], "0.75")
        self.assertNotIn(sp.VALUE_WRITTEN_MISSING, cell["issues"])

    def test_percent_scale_division_by_one_hundred(self):
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0), observation("Model B", 50.0)]}}
        _, ledger = sp.build_score_provenance(self.frame, evidence)
        self.assertEqual([c["value"] for c in ledger["cells"]], [0.75, 0.5])
        self.assertEqual(ledger["policy"]["percent_scale_source_divided_by_100"], True)


class RetentionTests(unittest.TestCase):
    def test_rows_below_min_observed_are_retained(self):
        frame = frame_of([{"Benchmark": "Thin [Vendor report: shared]",
                           "Model A": "0.7", "Model B": "0.6", "Model C": ""}],
                         ["Model A", "Model B", "Model C"])
        evidence = {"rows": {"Thin [Vendor report: shared]": [observation("Model A", 70.0)]}}
        out, ledger = sp.build_score_provenance(frame, evidence)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.loc[0, "Model A"], "0.7")
        self.assertEqual(ledger["rows"][0]["observed_cells"], 1)
        self.assertFalse(ledger["rows"][0]["sufficient_observed"])
        self.assertEqual(ledger["diagnostics"]["insufficient_observed_rows"],
                         ["Thin [Vendor report: shared]"])
        self.assertEqual(ledger["diagnostics"]["rows_with_min_observed"], 0)
        self.assertTrue(ledger["policy"]["rows_retained_below_min_observed"])

    def test_derived_indicator_columns_are_blanked_not_classified(self):
        frame = frame_of([{"Benchmark": "Reported [Vendor report: shared]", "Model A": "0.75"}],
                         ["Model A"])
        frame["S_Disc"] = [0.61]
        frame["BHI"] = [0.55]
        evidence = {"rows": {"Reported [Vendor report: shared]": [observation("Model A", 75.0)]}}
        out, ledger = sp.build_score_provenance(frame, evidence)
        self.assertEqual(out.loc[0, "S_Disc"], "")
        self.assertEqual(out.loc[0, "BHI"], "")
        self.assertEqual(ledger["derived_columns"], ["S_Disc", "BHI"])
        self.assertEqual(len(ledger["cells"]), 1)

    def test_duplicate_benchmark_labels_are_kept_per_occurrence(self):
        frame = frame_of([{"Benchmark": "Dup", "Model A": "1.0"},
                          {"Benchmark": "Other", "Model A": "2.0"},
                          {"Benchmark": "Dup", "Model A": "3.0"}], ["Model A"])
        out, ledger = sp.build_score_provenance(frame, {})
        self.assertEqual(len(out), 3)
        self.assertEqual(ledger["diagnostics"]["duplicate_labels"], {"Dup": 2})
        self.assertEqual(ledger["diagnostics"]["physical_rows"], 3)
        self.assertEqual(ledger["diagnostics"]["rows_total"], 2)
        self.assertEqual(sorted(c["raw"] for c in ledger["cells"]), ["1.0", "2.0", "3.0"])

    def test_empty_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            sp.build_score_provenance(frame_of([], ["Model A"]), {})
        with self.assertRaises(KeyError):
            sp.build_score_provenance(pd.DataFrame({"Model A": ["1"]}), {})


class OutcomeTests(unittest.TestCase):
    def test_demo_and_legacy_cells_are_dropped_but_unknown_kept_in_diagnostics(self):
        frame = frame_of([{"Benchmark": "Demo Row", "Model A": "12.0", "Model B": "13.0"},
                          {"Benchmark": "Legacy Row", "Model A": "55.0", "Model B": ""}],
                         ["Model A", "Model B"])
        out, ledger = sp.build_score_provenance(frame, {}, legacy_sources={
            "demo_rows": ["Demo Row"], "legacy_rows": ["Legacy Row"]})
        self.assertEqual(list(out["Model A"]), ["", ""])
        states = [c["state"] for c in ledger["cells"]]
        self.assertEqual(states, [sp.DEMO_CELL, sp.DEMO_CELL, sp.LEGACY_CELL])
        diagnostics = ledger["diagnostics"]
        self.assertEqual(diagnostics["nonzero_cells"], 3)
        self.assertEqual(diagnostics["observed_cells"], 0)
        # 0 % coverage over the three non-empty cells (None only when no cells).
        self.assertEqual(diagnostics["observed_coverage"], 0.0)
        self.assertEqual(diagnostics["cell_state_counts"], {sp.DEMO_CELL: 2, sp.LEGACY_CELL: 1})
        self.assertEqual(diagnostics["observed_rows"], 0)

    def test_ledger_aggregates_are_consistent(self):
        frame = frame_of(
            [{"Benchmark": "Reported [Vendor report: shared]", "Model A": "0.75", "Model B": "0.5"},
             {"Benchmark": "Demo Row", "Model A": "12.0"}], ["Model A", "Model B"])
        evidence = {"rows": {"Reported [Vendor report: shared]": [
            observation("Model A", 75.0), observation("Model B", 50.0)]}}
        _, ledger = sp.build_score_provenance(frame, evidence, legacy_sources={"demo_rows": ["Demo Row"]})
        diagnostics = ledger["diagnostics"]
        states = diagnostic_sum = sum(diagnostics["cell_state_counts"].values())
        self.assertEqual(diagnostic_sum, diagnostics["nonzero_cells"])
        self.assertEqual(diagnostics["observed_cells"], 2)
        self.assertAlmostEqual(diagnostics["observed_coverage"], 2 / 3, places=6)
        observed = [c for c in ledger["cells"] if c["observed"]]
        self.assertEqual(sum(r["observed_cells"] for r in ledger["rows"]), len(observed))
        self.assertEqual(diagnostics["class_counts"], {sp.OBSERVED: 1, sp.LEGACY: 0, sp.DEMO: 1,
                                                       sp.UNKNOWN: 0})
        # Mean over the two observed cells only; the demo cell carries no value.
        self.assertAlmostEqual(diagnostics["observed_mean_all_rows"], 0.625, places=6)
        self.assertAlmostEqual(diagnostics["observed_mean_observed_rows"], 0.625, places=6)

    def test_frame_attrs_carry_the_summary(self):
        frame = frame_of([{"Benchmark": "Reported [Vendor report: shared]", "Model A": "0.75"}],
                         ["Model A"])
        evidence = {"rows": {"Reported [Vendor report: shared]": [observation("Model A", 75.0)]}}
        out, ledger = sp.build_score_provenance(frame, evidence)
        summary = out.attrs["score_provenance"]
        self.assertEqual(summary["rows_retained"], 1)
        self.assertEqual(summary["class_by_row"]["Reported [Vendor report: shared]"], sp.OBSERVED)
        self.assertEqual(summary["observed_coverage"], ledger["diagnostics"]["observed_coverage"])
        # the input frame is never mutated
        self.assertEqual(frame.loc[0, "Model A"], "0.75")


class RealSnapshotShapeTests(unittest.TestCase):
    """The daily ranking frame reaches us as a wide matrix joined to rankings."""

    def test_wide_frame_with_ranking_columns(self):
        frame = frame_of([{"Benchmark": "Reported [Vendor report: shared]", "Model A": "0.75"}],
                         ["Model A"])
        frame["S_Disc"] = [0.6]
        frame["S_Sat"] = [0.5]
        frame["S_Imp"] = [0.4]
        frame["BHI"] = [0.5]
        frame["Rank"] = [1]
        evidence = {"rows": {"Reported [Vendor report: shared]": [observation("Model A", 75.0)]}}
        # Extra ranking columns stay in place; they are new model-named columns
        # and are described explicitly through metadata_columns/score_columns.
        out, ledger = sp.build_score_provenance(
            frame, evidence, score_columns=["S_Disc", "S_Sat", "S_Imp", "BHI", "Rank"])
        self.assertEqual(ledger["model_columns"], ["Model A"])
        self.assertEqual(out.loc[0, "Model A"], "0.75")
        self.assertEqual(ledger["derived_columns"], ["S_Disc", "S_Sat", "S_Imp", "BHI", "Rank"])
        self.assertEqual(out.loc[0, "S_Disc"], "")
        self.assertEqual(out.loc[0, "Rank"], "")
        # Ranking metadata columns are passed through untouched.
        self.assertEqual(out.loc[0, "Category"], "coding")


if __name__ == "__main__":
    unittest.main()