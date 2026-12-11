"""Tests for :mod:`web_app.official_priority_boards` (offline, deterministic).

Run with::

    python -m unittest web_app.test_official_priority_boards -v

Every network call is stubbed by replacing the module's ``_get``/``_get_json``
helpers, so the suite makes no requests and needs no credentials.  Fixtures are
trimmed copies of the *shape* of the official documents (percent fields,
flight-payload rows, ARC table rows); they contain aggregate scores only -- no
task statements, prompts, tests, patches or solutions.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from web_app import official_priority_boards as boards

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def metadata_yaml(resolved: object = 76.8, *, name: str = "Claude 4.5 Opus",
                  effort: str = "high", version: str = "2.0.0",
                  release: str = "2025-11-24", include_resolved: bool = True) -> str:
    resolved_line = f"  resolved: {resolved}\n" if include_resolved else ""
    return (
        "assets:\n  logs: null\n"
        "info:\n"
        f"  model_release_date: {release}\n"
        f"  mini-swe-agent_version: {version}\n"
        f"  name: {name}\n"
        f"{resolved_line}"
        "  site: https://example.invalid\n"
        "tags:\n"
        "  model:\n"
        "  - claude-4-5-opus\n"
        "  org: Anthropic\n"
        "  agent: mini-SWE-agent\n"
        "  model_display: " + name + "\n"
        "  model_org: Anthropic\n"
        "  reasoning_effort: " + effort + "\n"
        "  system:\n"
        "    attempts: 1\n"
    )


def tree_page(split: str, *runs: str) -> str:
    links = "".join(f'href="https://github.com/swe-bench/experiments/tree/main/evaluation/{split}/{run}"'
                    for run in runs)
    return f"<html><body><div>{links}</div></body></html>"


def flight_page(models: list[dict]) -> str:
    """Render models the way swe-rebench.com ships them (Next.js flight chunks)."""
    payload = '7:["$","div",null,{"items":' + json.dumps(models, separators=(",", ":")) + "}]"
    # Split across chunks to mirror the real page (escaping is what matters).
    half = len(payload) // 2
    parts = [payload[:half], payload[half:]]
    scripts = "".join(
        '<script>self.__next_f.push([1,' + json.dumps(part)[1:-1].join(['"', '"']) + "])</script>"
        for part in parts
    )
    return f"<!DOCTYPE html><html><body>{scripts}</body></html>"


def swe_rebench_model(model_name: str, rate: float, *, developer: str = "anthropic",
                      agent: str = "tools", release: str = "2026-01-05",
                      include_range: bool = True) -> dict:
    window = {"from": 1735689600000, "to": 1754006400000}
    stats = {f"{window['from']}:{window['to']}": {
        "resolvedRate": rate, "sem": 0.5, "passN": 43.3,
        "instanceCosts": 0, "totalTokenUsage": 0, "cachedTokenPercentage": None}}
    if not include_range:
        stats = {"1:1": {"resolvedRate": rate, "sem": 0.5, "passN": 43.3}}
    return {
        "modelId": f"{model_name.lower().replace(' ', '-')}__{agent}",
        "modelName": model_name,
        "release": {"timestamp": 1766966400000, "date": release},
        "taskRangeTimestamp": window,
        "agentVersion": agent,
        "meta": {"developer": developer, "instance_type": "model"},
        "rangeStats": {"all": stats},
    }


def arc_row(name: str, subtitle: str, authors: str, benchmark: str, score: str,
            date: str = "2026-10-07", publication: str = "Public Demo") -> str:
    return (
        '<tr class="border-t border-neutral-800">'
        '<td><div><span class="font-medium text-neutral-100">' + name + "</span>"
        '<span class="block text-xs text-neutral-400">' + subtitle + "</span></div></td>"
        '<td><span class="block text-neutral-300"><span><a href="https://example.invalid" '
        'class="hover:underline">' + authors + "</a></span></span></td>"
        '<td><div class="text-neutral-300">' + benchmark +
        '<span class="block text-[0.7rem] italic text-neutral-500">' + publication + "</span></div></td>"
        '<td><span><span class="block font-semibold text-[var(--yellow)]">' + score + "</span></span></td>"
        '<td><span class="text-neutral-300">$158</span></td>'
        '<td><span class="text-neutral-300">' + date + "</span></td>"
        '<td><a class="text-blue-400 hover:underline">scorecard</a></td>'
        "</tr>"
    )


def arc_page(*rows: str) -> str:
    head = ("<table><thead><tr><th>Name</th><th>Authors</th><th>Benchmark</th>"
            "<th>Score</th><th>Cost</th><th>Date</th><th>Links</th></tr></thead><tbody>")
    return f"<html><body>{head}{''.join(rows)}</tbody></table></body></html>"


def metadata_route(translations: dict[str, dict | None], *, split: str = "verified",
                   listing: list[str] | None = None):
    """Build a fake ``_get`` covering the tree page and every metadata document.

    ``translations`` maps a run name to ``{"text": ..., "filename": ...}`` or to
    ``None`` when the run directory exists but carries no metadata document.
    """
    runs = listing if listing is not None else sorted(translations)
    page = tree_page(split, *runs)

    def fake_get(url: str, timeout: float, accept: str = "") -> bytes:
        if "/contents/evaluation/" in url:
            raise boards.SourceError("HTTP 403 for contents API")
        if "/tree/main/evaluation/" in url:
            return page.encode()
        prefix = f"/evaluation/{split}/"
        if prefix in url:
            rest = url.split(prefix, 1)[1]
            run, _, suffix = rest.partition("/")
            body = translations.get(run)
            if body is not None and suffix == body.get("filename", "metadata.yaml"):
                return body["text"].encode()
            raise boards.SourceError(f"HTTP 404 for {url}")
        raise boards.SourceError(f"unexpected URL {url}")

    return fake_get


def source(results: list[dict], source_id: str) -> dict:
    return next(result for result in results if result["id"] == source_id)


# --------------------------------------------------------------------------- #
# SWE-bench Verified / Multilingual
# --------------------------------------------------------------------------- #
class SweBenchTests(unittest.TestCase):
    def run_split(self, translations, *, split="verified", listing=None, timeout=5.0):
        table = translations
        if listing is None:
            listing = sorted(
                run for run, body in translations.items()
                if body is not None
            )
        # body may be a raw string; normalise to the route format
        normalised = {}
        for run, body in table.items():
            if body is None:
                normalised[run] = None
            elif isinstance(body, str):
                normalised[run] = {"text": body, "filename": "metadata.yaml"}
            else:
                normalised[run] = body
        fake = metadata_route(normalised, split=split, listing=listing)
        with patch.object(boards, "_get", fake):
            return boards._swe_bench_source(split, timeout)

    def test_percent_and_protocol_are_read_from_official_metadata(self):
        result = self.run_split({"20260217_run_a": metadata_yaml(76.8)})
        self.assertEqual(result["id"], "swe_bench_verified")
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["error"])
        self.assertEqual(result["metric"], "resolved rate (%)")
        self.assertIn("SWE-bench Verified", result["benchmark"])
        self.assertEqual(len(result["scores"]), 1)
        row = result["scores"][0]
        self.assertEqual(row["model"], "Claude 4.5 Opus")
        self.assertEqual(row["vendor"], "Anthropic")
        self.assertAlmostEqual(row["score"], 76.8)
        self.assertEqual(row["release_date"], "2025-11-24")
        self.assertIn("mini-SWE-agent", row["protocol"])
        self.assertIn("effort=high", row["protocol"])
        self.assertIn("mini-swe-agent=2.0.0", row["protocol"])

    def test_score_is_float_within_0_100(self):
        result = self.run_split({"a": metadata_yaml(100), "b": metadata_yaml(0, name="Zero Model")})
        for row in result["scores"]:
            self.assertIsInstance(row["score"], float)
            self.assertGreaterEqual(row["score"], 0.0)
            self.assertLessEqual(row["score"], 100.0)

    def test_legacy_run_without_resolved_is_skipped_and_reported(self):
        result = self.run_split({
            "20260217_run_a": metadata_yaml(70.0, name="Model A"),
            "20231010_legacy": metadata_yaml(include_resolved=False, name="Legacy Model"),
        })
        self.assertEqual(result["status"], "partial")
        self.assertEqual([row["model"] for row in result["scores"]], ["Model A"])
        self.assertIn("info.resolved", result["error"])
        self.assertEqual(result["runs_skipped_legacy"], 1)
        self.assertEqual(result["runs_parsed"], 1)

    def test_missing_resolved_never_becomes_a_zero(self):
        result = self.run_split({"20231010_legacy": metadata_yaml(include_resolved=False)})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["scores"], [])
        self.assertIsNotNone(result["error"])

    def test_metadata_yml_spelling_is_accepted(self):
        body = {"text": metadata_yaml(55.5, name="Yml Model"), "filename": "metadata.yml"}
        result = self.run_split({"20250101_yml": body})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["scores"][0]["model"], "Yml Model")

    def test_best_run_per_model_and_per_row_protocol(self):
        # Same model, two harness efforts -> one row (the best published figure),
        # while both effort labels stay visible in ``protocols``.
        high = metadata_yaml(61.0, name="Model X", effort="high")
        low = metadata_yaml(52.0, name="Model X", effort="low")
        result = self.run_split({"20260101_run_high": high, "20260102_run_low": low})
        self.assertEqual(len(result["scores"]), 1)
        self.assertAlmostEqual(result["scores"][0]["score"], 61.0)
        self.assertIn("effort=high", result["scores"][0]["protocol"])
        # both harnesses are surfaced so callers can tell them apart
        joined = " ".join(result["protocols"])
        self.assertIn("effort=high", joined)
        self.assertIn("effort=low", joined)

    def test_distinct_models_are_not_collapsed(self):
        a = metadata_yaml(61.0, name="Model X", effort="high")
        b = metadata_yaml(52.0, name="Model Y", effort="high")
        result = self.run_split({"20260217_run_a": a, "20260218_run_b": b})
        self.assertEqual([row["model"] for row in result["scores"]], ["Model X", "Model Y"])

    def test_unexpected_percent_type_is_rejected(self):
        # ``'"76.8"'`` is a *quoted string* in YAML, so the value arrives as a
        # string and must not be silently coerced into a score.
        for bad in ('"76.8"', None, True, 120, -1):
            with self.subTest(bad=bad):
                result = self.run_split({"20260101_run": metadata_yaml(bad)})
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["scores"], [])

    def test_listing_falls_back_to_api_when_tree_page_empty(self):
        payload = json.dumps([{"name": "20260217_run_a", "type": "dir"}]).encode()

        def fake_get(url, timeout, accept=""):
            if "/tree/main/evaluation/" in url:
                return b"<html><body>no links</body></html>"
            if "raw.githubusercontent.com" in url:
                return metadata_yaml(42.0, name="Api Model").encode()
            raise AssertionError(f"unexpected {url}")

        def fake_json(url, timeout):
            return json.loads(payload)

        with patch.object(boards, "_get", fake_get), patch.object(boards, "_get_json", fake_json):
            result = boards._swe_bench_source("verified", 5.0)
        self.assertEqual(result["status"], "partial")   # listing note reported
        self.assertEqual(result["scores"][0]["model"], "Api Model")
        self.assertIn("contents API", result["error"])

    def test_multilingual_uses_its_own_label_and_matches_source_ids(self):
        result = self.run_split({"20260213_run": metadata_yaml(72.7)}, split="multilingual")
        self.assertEqual(result["id"], "swe_bench_multilingual")
        self.assertIn("Multilingual", result["benchmark"])
        self.assertIn("Multilingual", result["name"])


# --------------------------------------------------------------------------- #
# SWE-rebench
# --------------------------------------------------------------------------- #
class SweRebenchTests(unittest.TestCase):
    def run_page(self, models):
        page = flight_page(models)
        with patch.object(boards, "_get", lambda url, timeout, accept="": page.encode()):
            return boards._swe_rebench_source(5.0)

    def test_cumulative_resolved_rate_is_read(self):
        result = self.run_page([swe_rebench_model("Fable 5", 64.5045)])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["metric"], "resolved rate (%)")
        self.assertEqual(len(result["scores"]), 1)
        row = result["scores"][0]
        self.assertEqual(row["model"], "Fable 5")
        self.assertEqual(row["vendor"], "Anthropic")
        self.assertAlmostEqual(row["score"], 64.5045)
        self.assertEqual(row["release_date"], "2026-01-05")
        self.assertIn("agentVersion=tools", row["protocol"])

    def test_rows_are_sorted_desc_by_score(self):
        result = self.run_page([
            swe_rebench_model("Low", 11.0),
            swe_rebench_model("High", 63.0),
            swe_rebench_model("Mid", 40.0),
        ])
        self.assertEqual([row["model"] for row in result["scores"]], ["High", "Mid", "Low"])

    def test_row_without_cumulative_range_is_skipped_not_guessed(self):
        result = self.run_page([
            swe_rebench_model("Good", 30.0),
            swe_rebench_model("NoRange", 99.0, include_range=False),
        ])
        self.assertEqual(result["status"], "partial")
        self.assertEqual([row["model"] for row in result["scores"]], ["Good"])
        self.assertIn("skipped", result["error"])

    def test_missing_payload_is_an_error_not_an_empty_ok(self):
        with patch.object(boards, "_get", lambda url, timeout, accept="": b"<html>nope</html>"):
            result = boards._swe_rebench_source(5.0)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["scores"], [])
        self.assertIsNotNone(result["error"])


# --------------------------------------------------------------------------- #
# ARC-AGI-3
# --------------------------------------------------------------------------- #
class ArcAgi3Tests(unittest.TestCase):
    def run_page(self, *rows):
        page = arc_page(*rows)
        with patch.object(boards, "_get", lambda url, timeout, accept="": page.encode()):
            return boards._arc_agi3_source(5.0)

    def test_only_arc_agi_3_rows_are_kept(self):
        result = self.run_page(
            arc_row("Entry A", "gpt-6.1-sol", "Alice", "ARC-AGI-3", "42.5%"),
            arc_row("Entry B", "some solver", "Bob", "ARC-AGI-2", "99.0%"),
            arc_row("Entry C", "another solver", "Cara", "ARC-AGI-1", "10.0%"),
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual([row["model"] for row in result["scores"]], ["Entry A"])
        self.assertAlmostEqual(result["scores"][0]["score"], 42.5)

    def test_entry_name_is_not_mistaken_for_a_model(self):
        result = self.run_page(arc_row("Asterion Prime P7", "gpt-6.1-sol", "Jiangwen Su",
                                       "ARC-AGI-3", "100.0%"))
        row = result["scores"][0]
        self.assertEqual(row["model"], "Asterion Prime P7")
        self.assertEqual(row["model_id"], "gpt-6.1-sol")
        self.assertEqual(row["vendor"], "")
        self.assertEqual(row["submitter"], "Jiangwen Su")
        self.assertIn("community", row["entry_type"])
        self.assertIn("agents/systems", " ".join(result["notes"]))
        self.assertIn("separate evaluation protocols", " ".join(result["notes"]))

    def test_provider_parenthetical_is_stripped_from_model_id(self):
        result = self.run_page(arc_row("OY1 AGI", "OpenAI gpt-6-astra (high reasoning effort, Standard service)",
                                       "OY Labs", "ARC-AGI-3", "100.0%"))
        self.assertEqual(result["scores"][0]["model_id"], "gpt-6-astra")

    def test_description_only_subtitle_yields_no_model_id(self):
        result = self.run_page(arc_row("Saient ARC Gremlin", "Saient ARC Gremlin (symbolic, no pretrained weights)",
                                       "SaientAI", "ARC-AGI-3", "0.7%"))
        self.assertEqual(result["scores"][0]["model_id"] if result["scores"] else "", "")

    def test_rows_without_percentage_are_skipped_and_reported(self):
        result = self.run_page(
            arc_row("Good", "solver", "A", "ARC-AGI-3", "12.0%"),
            arc_row("NoScore", "solver", "B", "ARC-AGI-3", "-"),
        )
        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["scores"]), 1)
        self.assertIn("lacked a parsable Score", result["error"])

    def test_absence_of_arc_agi_3_rows_is_an_error(self):
        result = self.run_page(arc_row("OnlyV2", "solver", "A", "ARC-AGI-2", "5.0%"))
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["scores"], [])

    def test_page_without_table_is_an_error(self):
        with patch.object(boards, "_get", lambda url, timeout, accept="": b"<html></html>"):
            result = boards._arc_agi3_source(5.0)
        self.assertEqual(result["status"], "error")
        self.assertIn("no HTML table", result["error"])


# --------------------------------------------------------------------------- #
# BFCL v4 -- honestly unsupported
# --------------------------------------------------------------------------- #
class BfclTests(unittest.TestCase):
    def test_reports_unsupported_without_scores(self):
        with patch.object(boards, "_get", lambda url, timeout, accept="": b"<html>BFCL leaderboard</html>"):
            result = boards._bfcl_v4_source(5.0)
        self.assertEqual(result["status"], "unsupported")
        self.assertEqual(result["scores"], [])
        self.assertIn("no official machine-readable", result["error"])
        self.assertIsNotNone(result["url"])

    def test_claims_absence_only_after_a_successful_probe(self):
        def boom(url, timeout, accept=""):
            raise boards.SourceError("network down")

        with patch.object(boards, "_get", boom):
            result = boards._bfcl_v4_source(5.0)
        self.assertEqual(result["status"], "error")
        self.assertIn("probe failed", result["error"])

    def test_static_table_appearing_upstream_is_reported_as_unparsed(self):
        page = b"<html><table>BFCL</table> 1.5%</html>"
        with patch.object(boards, "_get", lambda url, timeout, accept="": page):
            result = boards._bfcl_v4_source(5.0)
        self.assertEqual(result["status"], "error")
        self.assertIn("no guesses", result["error"])
        self.assertEqual(result["scores"], [])


# --------------------------------------------------------------------------- #
# Contract of the public entry point
# --------------------------------------------------------------------------- #
class ContractTests(unittest.TestCase):
    REQUIRED = {"id", "name", "url", "status", "error", "metric", "benchmark", "scores"}

    def test_all_sources_present_in_stable_order(self):
        with patch.object(boards, "_get", lambda url, timeout, accept="": b""), \
             patch.object(boards, "_get_json", lambda url, timeout: []):
            results = boards.fetch_priority_boards(timeout=1.0)
        self.assertEqual([r["id"] for r in results],
                         ["swe_bench_verified", "swe_bench_multilingual",
                          "swe_rebench", "arc_agi_3", "bfcl_v4"])
        self.assertEqual(tuple(r["id"] for r in results), boards.supported_ids())

    def test_every_result_carries_the_documented_keys(self):
        with patch.object(boards, "_get", lambda url, timeout, accept="": b""), \
             patch.object(boards, "_get_json", lambda url, timeout: []):
            results = boards.fetch_priority_boards(timeout=1.0)
        for result in results:
            self.assertTrue(self.REQUIRED <= set(result), result["id"])
            self.assertIn(result["status"], {"ok", "partial", "unsupported", "error"})
            self.assertIsInstance(result["scores"], list)
            for row in result["scores"]:
                self.assertTrue({"model", "vendor", "score"} <= set(row))
                self.assertIsInstance(row["score"], float)

    def test_a_raising_source_does_not_sink_the_others(self):
        def fetch(timeout):
            raise RuntimeError("kaboom")

        broken = {"id": "broken", "name": "Broken", "url": "https://example.invalid", "fetch": fetch}
        good = {"id": "good", "name": "Good", "url": "https://example.invalid",
                "fetch": lambda timeout: boards._result("good", "Good", "https://example.invalid",
                                                        "ok", None, scores=[{"model": "M", "vendor": "V",
                                                                            "score": 1.0}])}
        with patch.object(boards, "SOURCES", (broken, good)):
            results = boards.fetch_priority_boards(timeout=1.0)
        self.assertEqual(results[0]["status"], "error")
        self.assertIn("kaboom", results[0]["error"])
        self.assertEqual(results[1]["status"], "ok")
        self.assertEqual(len(results[1]["scores"]), 1)

    def test_error_status_never_carries_scores(self):
        results = boards.fetch_priority_boards(timeout=1.0)
        live = [r for r in results if r["id"] in ("swe_rebench", "arc_agi_3")]
        for result in live:  # network-dependent; only structural claims here
            if result["status"] in ("error", "unsupported"):
                self.assertEqual(result["scores"], [])

    def test_timeout_argument_is_forwarded(self):
        seen = []

        def fake_get(url, timeout, accept=""):
            seen.append(timeout)
            raise boards.SourceError("stop")

        with patch.object(boards, "_get", fake_get), \
             patch.object(boards, "SOURCES", (boards.SOURCES[2], boards.SOURCES[3])):
            boards.fetch_priority_boards(timeout=2.5)
        self.assertTrue(seen)
        self.assertTrue(all(t == 2.5 for t in seen))

    def test_non_positive_timeout_falls_back_to_default(self):
        with patch.object(boards, "SOURCES", ()):
            self.assertEqual(boards.fetch_priority_boards(timeout=0), [])

    def test_https_only(self):
        with self.assertRaises(boards.SourceError):
            boards._get("http://example.invalid/x", 1.0)


if __name__ == "__main__":
    unittest.main()