"""Deterministic regression tests for :mod:`web_app.official_secondary_boards`.

Run with::

    python -m unittest web_app.test_official_secondary_boards -v

``_get``/``_get_json`` are stubbed, so the suite makes **no network requests**
and needs no credentials.  Fixtures mirror the shape of each official artifact
(a JSON board dataset, a gviz CSV export, an .xlsx workbook built in memory, a
per-release CSV pair and a HELM group table) and carry aggregate scores only --
no benchmark task text, prompts or model output appears anywhere here.

The one live check is opt-in: set ``BHI_LIVE_SECONDARY_BOARDS=1`` to also probe
the real sources (it is skipped by default so CI never depends on the network).
"""
from __future__ import annotations

import io
import json
import os
import unittest
import zipfile
from datetime import datetime, timezone
from unittest.mock import patch

from web_app import official_secondary_boards as boards

MS = lambda text: int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)  # noqa: E731


def _ok(payload):
    """A ``_get``/``_get_json`` stub returning a canned document."""
    def stub(url, timeout=None, accept=None):  # noqa: ANN001
        return payload
    return stub


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
LIVECODEBENCH_PAYLOAD = {
    "performances": [
        # clean models inside the default window
        {"question_id": "1_A", "model": "Clean One", "date": MS("2024-11-10"),
         "difficulty": "easy", "pass@1": 80.0},
        {"question_id": "1_B", "model": "Clean One", "date": MS("2024-11-10"),
         "difficulty": "hard", "pass@1": 40.0},
        {"question_id": "1_A", "model": "Clean Two", "date": MS("2024-12-01"),
         "difficulty": "easy", "pass@1": 60.0},
        # released INSIDE the window -> contaminated by the board's own rule
        {"question_id": "1_A", "model": "Fresh Model", "date": MS("2025-01-15"),
         "difficulty": "easy", "pass@1": 95.0},
        # outside both windows
        {"question_id": "0_A", "model": "Old Model", "date": MS("2023-01-01"),
         "difficulty": "easy", "pass@1": 10.0},
        # out-of-range value must be dropped, not rescaled
        {"question_id": "1_C", "model": "Clean One", "date": MS("2024-11-10"),
         "difficulty": "easy", "pass@1": 140.0},
        # a second clean model that is present in BOTH windows
        {"question_id": "0_B", "model": "Clean Two", "date": MS("2023-08-01"),
         "difficulty": "medium", "pass@1": 50.0},
        {"question_id": "0_C", "model": "Clean Two", "date": MS("2023-09-01"),
         "difficulty": "hard", "pass@1": 30.0},
    ],
    "models": [
        {"model_name": "clean-one", "model_repr": "Clean One",
         "release_date": MS("2024-01-01"), "link": "https://example.invalid/clean-one"},
        {"model_name": "clean-two", "model_repr": "Clean Two",
         "release_date": MS("2023-03-01"), "link": ""},
        {"model_name": "fresh", "model_repr": "Fresh Model",
         "release_date": MS("2025-01-10"), "link": ""},
        {"model_name": "old", "model_repr": "Old Model",
         "release_date": MS("2022-01-01"), "link": ""},
    ],
    "date_marks": [MS("2023-05-01"), MS("2024-10-01"), MS("2025-05-01")],
}

WEBARENA_CSV = (
    "a,Open?,Model Size (billion),Model,Success Rate (%),Result Source,Work,Traj,Note\n"
    '09/2026,✗,-,Alpha Agent,86.1,Alpha Lab,Alpha Lab,Link,\n'
    '02/2026,✔,-,Deepseek v3.2,74.3,WebTactix,WebTactix,Link,\n'
    '09/2025,✗,7,Broken Row,not-a-number,Self,Broken,,\n'
    '06/2023,✔,-,gpt-4-0613,14.9,WebArena,GPT,Link,\n'
    # a row whose optional size cell was dropped by the export (columns shift)
    '03/2024,-,Shifted Agent,43.7,,Shifted,,\n'
)


def _xlsx_fixture(rows: list[list[str]]) -> bytes:
    """Build a minimal single-sheet .xlsx in memory (sharedStrings + inline)."""
    def column(index: int) -> str:
        letters = ""
        index += 1
        while index:
            index, remainder = divmod(index - 1, 26)
            letters = chr(ord("A") + remainder) + letters
        return letters

    strings: list[str] = []
    row_xml: list[str] = []
    for row_number, row in enumerate(rows, start=1):
        cells = []
        for column_index, value in enumerate(row):
            reference = f"{column(column_index)}{row_number}"
            if value == "":
                continue
            strings.append(value)
            cells.append(f'<c r="{reference}" t="s"><v>{len(strings) - 1}</v></c>')
        row_xml.append(f'<row r="{row_number}">{"".join(cells)}</row>')

    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    shared = "".join(f"<si><t>{text}</t></si>" for text in strings)
    parts = {
        "[Content_Types].xml": (
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
            'package/2006/content-types"><Default Extension="xml" '
            'ContentType="application/xml"/></Types>'
        ),
        "xl/sharedStrings.xml": f'<?xml version="1.0"?><sst {main}>{shared}</sst>',
        "xl/worksheets/sheet1.xml": (
            f'<?xml version="1.0"?><worksheet {main}><sheetData>'
            f'{"".join(row_xml)}</sheetData></worksheet>'
        ),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


OSWORLD_XLSX = _xlsx_fixture([
    ["Model", "Institution", "PaperLink", "Approach type", "Max steps",
     "Additional a11y tree used", "Additional coding-based action",
     "Multiple rollout", "Date", "Success rate"],
    ["Alpha Agent", "Alpha", "https://example.invalid/a", "Agentic framework",
     "50", "No", "Yes", "No", "45866", "42.5"],
    ["Needs Fix", "Beta", "", "Unknown", "", "No", "No", "No", "", "🚧"],
    ["Beta Agent", "Beta", "", "Specialized model", "15", "Yes", "No", "Yes", "", "61.25"],
])

LIVEBENCH_V2_TABLE = (
    "model,long_agentic,reasoning,coding\n"
    "claude-fable-5.1,74.2,91.7,89.7\n"
    "gpt-6-astra,74.7,92.7,n/a\n"
    "bad-model,999,55.0,60.0\n"
)
LIVEBENCH_V2_CATEGORIES = {
    "Long Agentic": ["long_agentic"],
    "Reasoning": ["reasoning"],
    "Coding": ["coding"],
    "_overall_weights": {"Long Agentic": 2.0, "Coding": 1.5},
}
LIVEBENCH_V2_NOTES = ["Each cell is the model's mean task score for the suite, 0-100."]
LIVEBENCH_V1_TABLE = (
    "model,code_generation,math_comp\n"
    "claude-opus-4-5-thinking,78.873,95.098\n"
)
LIVEBENCH_V1_CATEGORIES = {"Coding": ["code_generation"], "Mathematics": ["math_comp"]}

HELM_GROUP = [
    {
        "name": "accuracy",
        "title": "Accuracy",
        "header": [
            {"value": "Model"},
            {"value": "Mean score"},
            {"value": "MMLU-Pro - COT correct"},
            {"value": "GPQA - COT correct"},
            {"value": "Omni-MATH - Acc"},
        ],
        "rows": [
            [{"value": "Alpha One"},
             {"value": 0.6},
             {"value": 0.5, "run_spec_names": ["mmlu_pro:model=alpha"]},
             {"value": 0.25, "run_spec_names": ["gpqa:model=alpha"]},
             {"value": 0.125, "run_spec_names": ["omni_math:model=alpha"]}],
        ],
    },
    {"name": "efficiency", "title": "Efficiency",
     "header": [{"value": "Model"}, {"value": "Mean score"}], "rows": []},
]


def _json_stub(mapping: dict):
    """``_get_json`` stub keyed by URL substring."""
    def stub(url, timeout=None):
        for fragment, payload in mapping.items():
            if fragment in url:
                return payload
        raise boards.SourceError(f"HTTP 404 for {url}")
    return stub


def _bytes_stub(mapping: dict):
    def stub(url, timeout=None, accept=None):
        for fragment, payload in mapping.items():
            if fragment in url:
                return payload.encode("utf-8") if isinstance(payload, str) else payload
        raise boards.SourceError(f"HTTP 404 for {url}")
    return stub


# --------------------------------------------------------------------------- #
# Contract shape
# --------------------------------------------------------------------------- #
class Case(unittest.TestCase):
    """Base for every test case here.  Carries the shared contract assertions
    (kept in :meth:`check_contract`) so subclasses do not inherit and re-run the
    standalone tests below under their own stubs."""

    def check_contract(self, result: dict) -> None:
        for key in ("id", "name", "url", "status", "error", "metric", "benchmark",
                    "scores", "versions", "protocols"):
            self.assertIn(key, result)
        self.assertIn(result["status"], {"ok", "partial", "unsupported", "error"})
        self.assertEqual(result["error"] is None, result["status"] == "ok")
        for row in result["scores"]:
            self.assertIsInstance(row["score"], float)
            self.assertGreaterEqual(row["score"], 0.0)
            self.assertLessEqual(row["score"], 100.0)
            self.assertTrue(row["model"])
            self.assertIsInstance(row["vendor"], str)
            self.assertIn(row["protocol"], result["protocols"])
            self.assertIn(row["version"], result["versions"])


class ContractTests(Case):
    def test_all_five_p1_boards_are_registered(self):
        self.assertEqual(
            [source["id"] for source in boards.SOURCES],
            ["livecodebench", "webarena", "osworld_verified", "livebench", "helm_capabilities"],
        )
        self.assertEqual(set(boards.supported_ids()), {
            "livecodebench", "webarena", "osworld_verified", "livebench", "helm_capabilities"})

    def test_result_record_has_the_agreed_keys(self):
        record = boards._result("x", "X", "https://e.invalid", "error", "boom")
        for key in ("id", "name", "url", "status", "error", "metric", "benchmark",
                    "scores", "versions", "protocols"):
            self.assertIn(key, record)
        self.assertEqual(record["scores"], [])
        self.assertEqual(record["versions"], [])
        self.assertEqual(record["protocols"], [])

    def test_versions_and_protocols_derive_from_rows(self):
        rows = [
            {"model": "A", "vendor": "", "score": 1.0, "version": "v2", "protocol": "p2"},
            {"model": "B", "vendor": "", "score": 2.0, "version": "v1", "protocol": "p1"},
            {"model": "C", "vendor": "", "score": 3.0, "version": "v2", "protocol": "p1"},
        ]
        record = boards._result("x", "X", "https://e.invalid", "ok", None, scores=rows)
        self.assertEqual(record["versions"], ["v1", "v2"])
        self.assertEqual(record["protocols"], ["p1", "p2"])

    def test_a_bad_source_never_hides_the_others(self):
        def explode(timeout):
            raise RuntimeError("kaboom")

        def fine(timeout):
            return boards._result("fine", "Fine", "https://e.invalid", "ok", None,
                                  scores=[{"model": "A", "vendor": "", "score": 1.0}])

        sources = (
            {"id": "boom", "name": "Boom", "url": "https://e.invalid/boom", "fetch": explode},
            {"id": "fine", "name": "Fine", "url": "https://e.invalid/fine", "fetch": fine},
        )
        with patch.object(boards, "SOURCES", sources):
            results = boards.fetch_secondary_boards(timeout=1)
        self.assertEqual([r["id"] for r in results], ["boom", "fine"])
        self.assertEqual(results[0]["status"], "error")
        self.assertIn("kaboom", results[0]["error"])
        self.assertEqual(results[0]["scores"], [])
        self.assertEqual(results[1]["status"], "ok")

    def test_timeout_is_normalised(self):
        with patch.object(boards, "SOURCES", ()):
            self.assertEqual(boards.fetch_secondary_boards(timeout=0), [])


# --------------------------------------------------------------------------- #
# LiveCodeBench
# --------------------------------------------------------------------------- #
class LiveCodeBenchTests(Case):
    def fetch(self):
        with patch.object(boards, "_get_json", _ok(LIVECODEBENCH_PAYLOAD)):
            return boards._never_raises(boards._livecodebench_source)(1.0)

    def test_clean_window_means_are_averaged(self):
        result = self.fetch()
        scores = {(row["model"], row["version"]): row for row in result["scores"]}
        # Clean One: (80 + 40) / 2 over its two clean questions in the window
        self.assertAlmostEqual(scores[("Clean One", "lc-2024-10-01_2025-05-01")]["score"], 60.0, places=4)
        self.assertAlmostEqual(scores[("Clean Two", "lc-2024-10-01_2025-05-01")]["score"], 60.0, places=4)

    def test_contaminated_model_is_excluded(self):
        result = self.fetch()
        models = {row["model"] for row in result["scores"]}
        self.assertNotIn("Fresh Model", models)      # released inside the window
        self.assertNotIn("Old Model", models)        # outside every window

    def test_out_of_range_values_are_dropped_and_reported(self):
        result = self.fetch()
        self.assertEqual(result["status"], "partial")
        self.assertIn("outside 0..100", result["error"])
        clean = [row for row in result["scores"] if row["model"] == "Clean One"]
        self.assertTrue(all(row["score"] <= 100 for row in clean))

    def test_windows_are_distinct_protocols(self):
        result = self.fetch()
        self.assertEqual(len(result["protocols"]), 2)
        self.assertEqual(sorted(result["versions"]),
                         ["lc-2023-05-01_2025-05-01", "lc-2024-10-01_2025-05-01"])

    def test_difficulty_breakdown_is_published(self):
        result = self.fetch()
        row = next(r for r in result["scores"]
                   if r["model"] == "Clean One" and r["version"].startswith("lc-2024"))
        self.assertEqual(row["pass_at_1_by_difficulty"], {"easy": 80.0, "hard": 40.0})

    def test_malformed_dataset_reports_an_error(self):
        with patch.object(boards, "_get_json", _ok({"performances": "nope", "models": []})):
            result = boards._never_raises(boards._livecodebench_source)(1.0)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["scores"], [])


# --------------------------------------------------------------------------- #
# WebArena
# --------------------------------------------------------------------------- #
class WebArenaTests(Case):
    def fetch(self):
        with patch.object(boards, "_get", _bytes_stub({"gviz/tq": WEBARENA_CSV})):
            return boards._never_raises(boards._webarena_source)(1.0)

    def test_scores_are_read_from_the_success_rate_column(self):
        result = self.fetch()
        scores = {row["model"]: row["score"] for row in result["scores"]}
        self.assertEqual(scores["Alpha Agent"], 86.1)
        self.assertEqual(scores["Deepseek v3.2"], 74.3)
        self.assertEqual(scores["gpt-4-0613"], 14.9)

    def test_unparsable_score_is_dropped_not_guessed(self):
        result = self.fetch()
        self.assertEqual(result["status"], "partial")
        self.assertNotIn("Broken Row", {row["model"] for row in result["scores"]})

    def test_row_with_dropped_size_cell_still_parses(self):
        result = self.fetch()
        row = next(r for r in result["scores"] if r["model"] == "Shifted Agent")
        self.assertEqual(row["score"], 43.7)
        self.assertTrue(row["column_shifted"])
        self.assertEqual(row["result_source"], "Shifted")

    def test_provenance_and_entry_type_travel_with_each_row(self):
        result = self.fetch()
        row = next(r for r in result["scores"] if r["model"] == "Alpha Agent")
        self.assertEqual(row["result_source"], "Alpha Lab")
        self.assertIn("agent system", row["entry_type"])
        self.assertEqual(row["version"], "09/2026")     # the workbook's publication month
        self.assertEqual(row["release_date"], "")       # a month is not an ISO date

    def test_multi_model_entry_is_never_split(self):
        csv_text = WEBARENA_CSV + '06/2026,✔,32 + 7,GLM-4-32B + Qwen2.5-VL,56.3,WebChallenger,W,Link,\n'
        with patch.object(boards, "_get", _bytes_stub({"gviz/tq": csv_text})):
            result = boards._never_raises(boards._webarena_source)(1.0)
        row = next(r for r in result["scores"] if "GLM-4-32B" in r["model"])
        self.assertEqual(row["model"], "GLM-4-32B + Qwen2.5-VL")
        self.assertEqual(row["score"], 56.3)

    def test_header_change_is_reported(self):
        with patch.object(boards, "_get", _bytes_stub({"gviz/tq": "a,b,c\n1,2,3\n"})):
            result = boards._never_raises(boards._webarena_source)(1.0)
        self.assertEqual(result["status"], "error")
        self.assertIn("header changed", result["error"])


# --------------------------------------------------------------------------- #
# OSWorld-Verified
# --------------------------------------------------------------------------- #
class OSWorldTests(Case):
    def fetch(self):
        with patch.object(boards, "_get", _bytes_stub({"osworld_verified_results": OSWORLD_XLSX})):
            return boards._never_raises(boards._osworld_verified_source)(1.0)

    def test_xlsx_is_read_with_the_standard_library(self):
        grid = boards._xlsx_first_sheet_rows(OSWORLD_XLSX)
        self.assertEqual(grid[0][0], "Model")
        self.assertEqual(grid[1][0], "Alpha Agent")
        self.assertEqual(grid[1][9], "42.5")

    def test_scores_and_configuration_protocol(self):
        result = self.fetch()
        scores = {row["model"]: row for row in result["scores"]}
        self.assertEqual(scores["Alpha Agent"]["score"], 42.5)
        self.assertEqual(scores["Beta Agent"]["score"], 61.25)
        self.assertIn("max_steps=50", scores["Alpha Agent"]["protocol"])
        self.assertIn("multi_rollout=Yes", scores["Beta Agent"]["protocol"])

    def test_no_numeric_rate_rows_are_dropped(self):
        result = self.fetch()
        self.assertNotIn("Needs Fix", {row["model"] for row in result["scores"]})
        self.assertEqual(result["status"], "partial")

    def test_workbook_missing_the_header_reports_an_error(self):
        payload = _xlsx_fixture([["nope"], ["nope"]])
        with patch.object(boards, "_get", _bytes_stub({"osworld_verified_results": payload})):
            result = boards._never_raises(boards._osworld_verified_source)(1.0)
        self.assertEqual(result["status"], "error")

    def test_non_zip_payload_reports_an_error(self):
        with patch.object(boards, "_get", _bytes_stub({"osworld_verified_results": b"not a zip"})):
            result = boards._never_raises(boards._osworld_verified_source)(1.0)
        self.assertEqual(result["status"], "error")
        self.assertIn("xlsx", result["error"])


# --------------------------------------------------------------------------- #
# LiveBench
# --------------------------------------------------------------------------- #
class LiveBenchTests(Case):
    def fetch(self):
        # Keyed on the release segment: both templates end in table.csv /
        # categories.json, so the stub must distinguish the release, not the name.
        json_map = {
            "/data/20261106/categories.json": LIVEBENCH_V2_CATEGORIES,
            "/data/20261106/notes.json": LIVEBENCH_V2_NOTES,
            "/v1/categories_2026_06_25.json": LIVEBENCH_V1_CATEGORIES,
        }
        bytes_map = {
            "/data/20261106/table.csv": LIVEBENCH_V2_TABLE,
            "/v1/table_2026_06_25.csv": LIVEBENCH_V1_TABLE,
        }
        with patch.object(boards, "_get", _bytes_stub(bytes_map)), \
                patch.object(boards, "_get_json", _json_stub(json_map)):
            return boards._never_raises(boards._livebench_source)(1.0)

    def test_both_generations_are_read_as_separate_versions(self):
        result = self.fetch()
        # 'partial': one fixture row carries an out-of-range score and is skipped whole.
        self.assertEqual(result["status"], "partial")
        self.assertIn("skipped whole", result["error"])
        self.assertEqual(sorted(result["versions"]),
                         ["livebench-1.0-2026-06-25", "livebench-2.0-20261106"])

    def test_suites_become_named_protocols(self):
        result = self.fetch()
        rows = [r for r in result["scores"]
                if r["model"] == "claude-fable-5.1" and r["version"].startswith("livebench-2.0")]
        self.assertEqual({r["protocol"] for r in rows},
                         {"LiveBench 2.0 | suite=Long Agentic",
                          "LiveBench 2.0 | suite=Reasoning",
                          "LiveBench 2.0 | suite=Coding"})
        reasoning = next(r for r in rows if r["suite"] == "Reasoning")
        self.assertEqual(reasoning["score"], 91.7)
        self.assertIsNone(reasoning["suite_weight"])     # Reasoning is not weighted

    def test_official_weight_is_carried_not_recomputed(self):
        result = self.fetch()
        row = next(r for r in result["scores"]
                   if r["model"] == "claude-fable-5.1" and r["suite"] == "Long Agentic")
        self.assertEqual(row["suite_weight"], 2.0)

    def test_na_cells_are_dropped_and_out_of_range_dropped(self):
        result = self.fetch()
        models = {row["model"] for row in result["scores"]}
        self.assertNotIn("bad-model", models)
        gpt = [r for r in result["scores"] if r["model"] == "gpt-6-astra"]
        self.assertEqual(len(gpt), 2)          # the 'n/a' coding cell is absent

    def test_one_generation_failing_keeps_the_other(self):
        bytes_map = {"/data/20261106/table.csv": LIVEBENCH_V2_TABLE}   # v1 table missing
        json_map = {"/data/20261106/categories.json": LIVEBENCH_V2_CATEGORIES,
                    "/data/20261106/notes.json": LIVEBENCH_V2_NOTES}
        with patch.object(boards, "_get", _bytes_stub(bytes_map)), \
                patch.object(boards, "_get_json", _json_stub(json_map)):
            result = boards._never_raises(boards._livebench_source)(1.0)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["versions"], ["livebench-2.0-20261106"])
        self.assertTrue(result["scores"])


# --------------------------------------------------------------------------- #
# Stanford HELM
# --------------------------------------------------------------------------- #
class HelmTests(Case):
    def fetch(self, group=None):
        json_map = {
            "project_metadata.json": [{"id": "capabilities", "releases": ["v9.9.9", "v9.9.8"]}],
            "groups/core_scenarios.json": HELM_GROUP if group is None else group,
        }
        with patch.object(boards, "_get_json", _json_stub(json_map)):
            return boards._never_raises(boards._helm_capabilities_source)(1.0)

    def test_fraction_columns_are_scaled_to_0_100(self):
        result = self.fetch()
        row = next(r for r in result["scores"] if "GPQA" in r["metric"])
        self.assertAlmostEqual(row["score"], 25.0, places=4)
        self.assertAlmostEqual(row["published_value"], 0.25, places=6)
        self.assertEqual(row["published_scale"], 100.0)

    def test_every_configured_column_is_emitted(self):
        result = self.fetch()
        metrics = {row["metric"].split(" | ")[1] for row in result["scores"]}
        self.assertEqual(metrics, {"MMLU-Pro - COT correct", "GPQA - COT correct",
                                   "Omni-MATH - Acc"})

    def test_percentage_columns_are_passed_through_unscaled(self):
        group = json.loads(json.dumps(HELM_GROUP))
        group[0]["rows"][0][2] = {"value": 63.0}       # a true percentage
        group[0]["rows"][0][3] = {"value": 41.0}
        group[0]["rows"][0][4] = {"value": 12.5}
        result = self.fetch(group)
        row = next(r for r in result["scores"] if "MMLU-Pro" in r["metric"])
        self.assertEqual(row["score"], 63.0)
        self.assertEqual(row["published_scale"], 1.0)

    def test_mean_score_is_not_emitted(self):
        result = self.fetch()
        self.assertFalse(any("Mean score" in row["metric"] for row in result["scores"]))

    def test_only_the_accuracy_group_is_read(self):
        result = self.fetch()
        self.assertIn("#table=accuracy", result["scores"][0]["locator"])
        self.assertFalse(any("efficiency" in row["locator"] for row in result["scores"]))

    def test_run_spec_identifies_the_exact_run(self):
        result = self.fetch()
        row = next(r for r in result["scores"] if "GPQA" in r["metric"])
        self.assertEqual(row["run_spec"], "gpqa:model=alpha")

    def test_release_comes_from_helm_metadata(self):
        result = self.fetch()
        self.assertEqual(result["versions"], ["helm-v9.9.9"])

    def test_missing_group_table_reports_an_error(self):
        result = self.fetch([{"name": "efficiency", "header": [], "rows": []}])
        self.assertEqual(result["status"], "error")
        self.assertIn("accuracy", result["error"])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class HelperTests(Case):
    def test_percent_guard(self):
        self.assertTrue(boards._is_percent(0))
        self.assertTrue(boards._is_percent(100.0))
        self.assertFalse(boards._is_percent(-1))
        self.assertFalse(boards._is_percent(100.1))
        self.assertFalse(boards._is_percent(True))
        self.assertFalse(boards._is_percent(float("nan")))
        self.assertFalse(boards._is_percent("50"))

    def test_iso_date_rejects_impossible_dates(self):
        self.assertEqual(boards._iso_date("2026-06-25"), "2026-06-25")
        self.assertEqual(boards._iso_date("20260625"), "2026-06-25")
        self.assertEqual(boards._iso_date("09/2026"), "")
        self.assertEqual(boards._iso_date(45866), "")

    def test_vendor_mapping_never_invents_a_manufacturer(self):
        self.assertEqual(boards._vendor_for("gpt-6-astra"), "OpenAI")
        self.assertEqual(boards._vendor_for("claude-fable-5.1"), "Anthropic")
        self.assertEqual(boards._vendor_for("gemini-4-neon"), "Google")
        self.assertEqual(boards._vendor_for("A Totally Unknown Agent"), "")
        self.assertEqual(boards._vendor_for(""), "")

    def test_xlsx_column_index(self):
        self.assertEqual(boards._xlsx_column_index("A1"), 0)
        self.assertEqual(boards._xlsx_column_index("C12"), 2)
        self.assertEqual(boards._xlsx_column_index("AA3"), 26)

    def test_http_guard_refuses_non_https(self):
        with self.assertRaises(boards.SourceError):
            boards._get("http://example.invalid/x", 1.0)

    def test_unimplemented_register_records_reasons(self):
        self.assertTrue(boards.UNIMPLEMENTED)
        for entry in boards.UNIMPLEMENTED:
            self.assertTrue(entry["reason"].strip())
            self.assertNotIn(entry["id"], boards.supported_ids())


@unittest.skipUnless(os.environ.get("BHI_LIVE_SECONDARY_BOARDS") == "1",
                     "set BHI_LIVE_SECONDARY_BOARDS=1 to probe the real sources")
class LiveProbeTests(unittest.TestCase):
    """Opt-in probe against the real official sources (never runs in CI)."""

    def test_every_board_fetches_or_reports_an_error_honestly(self):
        results = boards.fetch_secondary_boards(timeout=30)
        self.assertEqual(len(results), len(boards.SOURCES))
        for result in results:
            self.assertIn(result["status"], {"ok", "partial", "unsupported", "error"})
            if result["status"] == "ok":
                self.assertTrue(result["scores"])
                for row in result["scores"]:
                    self.assertTrue(0.0 <= row["score"] <= 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)