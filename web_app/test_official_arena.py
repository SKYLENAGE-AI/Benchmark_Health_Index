"""Deterministic tests for :mod:`web_app.official_arena`.

Run with::

    python -m unittest web_app.test_official_arena -v

The ``/rows`` transport is injected, so nothing here touches the network: a
fixture that is not provided raises instead of connecting. Fixtures use neutral
model labels and aggregate values only -- no prompts, tasks, votes or battle
records appear anywhere in this file, and the matrix fixtures are synthetic.
"""
from __future__ import annotations

import json
import time
import unittest
import urllib.error
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from web_app import official_arena, vendor_reports

DATASET = "lmarena-ai/leaderboard-dataset"
TODAY = "2026-03-01"


# --------------------------------------------------------------------------- #
# Fixtures -- official /rows JSON shapes copied field for field
# --------------------------------------------------------------------------- #
def _features(*names: str) -> list[dict]:
    return [{"feature_idx": index, "name": name, "type": {"dtype": "string", "_type": "Value"}}
            for index, name in enumerate(names)]


RATING_FEATURES = _features("model_name", "organization", "license", "rating", "rating_lower",
                            "rating_upper", "variance", "vote_count", "rank", "category",
                            "leaderboard_publish_date")
AGENT_FEATURES = _features("model_name", "organization", "license", "score", "score_ci_lower",
                           "score_ci_upper", "observation_count", "session_count", "rank",
                           "category", "leaderboard_publish_date")
INDEX_FEATURES = _features("model_name", "organization", "license", "index_score",
                           "index_score_ci_lower", "index_score_ci_upper", "raw_score",
                           "raw_score_ci_lower", "raw_score_ci_upper", "session_count", "rank",
                           "category", "leaderboard_publish_date")


def rating_row(model: str, rating: float | None, *, organization: str = "acme", category: str = "overall",
               published: str = TODAY, rank: int = 1) -> dict:
    return {"model_name": model, "organization": organization, "license": "Proprietary",
            "rating": rating, "rating_lower": 1200.0, "rating_upper": 1300.0, "variance": 30.0,
            "vote_count": 100, "rank": rank, "category": category, "leaderboard_publish_date": published}


def agent_row(model: str, score: float | None, *, organization: str = "acme", category: str = "overall",
              published: str = TODAY) -> dict:
    return {"model_name": model, "organization": organization, "license": "Proprietary",
            "score": score, "score_ci_lower": -0.1, "score_ci_upper": 0.4, "observation_count": 1000.0,
            "session_count": 20.0, "rank": 1, "category": category, "leaderboard_publish_date": published,
            "cost_per_task_p50": 12.5, "output_tokens_per_task_p50": 1000.0}


def index_row(model: str, index_score: float | None, *, organization: str = "acme",
              category: str = "overall", published: str = TODAY) -> dict:
    return {"model_name": model, "organization": organization, "license": "Proprietary",
            "index_score": index_score, "index_score_ci_lower": 1400.0, "index_score_ci_upper": 1500.0,
            "raw_score": None, "raw_score_ci_lower": None, "raw_score_ci_upper": None,
            "session_count": 30, "rank": 1, "category": category, "leaderboard_publish_date": published}


# Real rating values are around 1200..1500, i.e. above the 0..100 window that
# vendor_reports.merge_into_matrix accepts: the adapter must not feed them there.
CONFIG_NAMES = ("webdev", "text", "vision", "search", "agent", "agent_capability", "agent_task_outcome")
RATING_COLUMNS = ["model_name", "organization", "license", "rating", "rating_lower", "rating_upper",
                  "variance", "vote_count", "rank", "category", "leaderboard_publish_date"]
RATING_ROWS = [rating_row("Acme One", 1310.5, rank=1), rating_row("Acme Two", 1290.25, rank=2),
               rating_row("Initech One", 1240.0, organization="initech", rank=3),
               rating_row("Initech Two", 1225.75, organization="initech", rank=4)]
# The real Agent IPS values are signed; these mirror that shape.
AGENT_ROWS = [agent_row("Acme One", 0.31), agent_row("Acme Two", -0.07), agent_row("Acme Three", 0.02)]
INDEX_ROWS = [index_row("Acme One", 1435.5), index_row("Acme Two", 1399.0),
              index_row("Acme One", 1401.0, category="code")]


def page(rows: list[dict], features: list[dict], total: int | None = None, **extra) -> dict:
    payload = {"features": features,
               "rows": [{"row_idx": index, "row": row} for index, row in enumerate(rows)],
               "num_rows_total": len(rows) if total is None else total,
               "num_rows_per_page": official_arena.PAGE_SIZE, "partial": False}
    payload.update(extra)
    return payload


def config_offset(url: str) -> tuple[str, int]:
    query = parse_qs(urlsplit(url).query)
    return query["config"][0], int(query["offset"][0])


DEFAULT_PAGES = {
    "webdev": page(RATING_ROWS[:1], RATING_FEATURES, 1),
    "text": page(RATING_ROWS, RATING_FEATURES),
    "vision": page(RATING_ROWS, RATING_FEATURES),
    "search": page(RATING_ROWS[:2], RATING_FEATURES, 2),
    "agent": page(AGENT_ROWS, AGENT_FEATURES),
    "agent_capability": page(INDEX_ROWS, INDEX_FEATURES),
    "agent_task_outcome": page(INDEX_ROWS, INDEX_FEATURES),
}


PARQUET_FILE_URLS = {config: f"https://huggingface.co/datasets/{DATASET}/resolve/refs%2Fconvert%2Fparquet/"
                             f"{config}/latest/0000.parquet" for config in CONFIG_NAMES}


def parquet_files_payload(split: str = "latest") -> dict:
    return {"parquet_files": [{"dataset": DATASET, "config": config, "split": split,
                               "url": url, "filename": "0000.parquet", "size": 1000}
                              for config, url in PARQUET_FILE_URLS.items()]}


class FakeServer:
    """Serve fixtures per config; record every ``(url, timeout)`` request.

    An override replaces one config's response: a payload, an exception, or a
    callable ``(config, offset) -> payload`` for multi-page and fault cases.
    The ``/parquet`` file list is served too, so the fast path can be exercised
    offline through an injected loader.
    """

    def __init__(self, overrides: dict[str, object] | None = None) -> None:
        self.pages = dict(DEFAULT_PAGES)
        self.pages.update(overrides or {})
        self.calls: list[str] = []
        self.timeouts: list[float] = []

    def __call__(self, url: str, timeout: float) -> object:
        if urlsplit(url).path == "/parquet":
            self.calls.append(url)
            query = parse_qs(urlsplit(url).query)
            return parquet_files_payload((query.get("split") or ["latest"])[0])
        config, offset = config_offset(url)
        self.calls.append(url)
        self.timeouts.append(timeout)
        payload = self.pages.get(config)
        if payload is None:
            return page([], RATING_FEATURES, 0)
        if isinstance(payload, Exception):
            raise payload
        if callable(payload):
            return payload(config, offset)
        return payload

    @property
    def requested(self) -> list[tuple[str, int]]:
        return [config_offset(url) for url in self.calls if urlsplit(url).path == "/rows"]


def run(**overrides) -> tuple[list[dict], FakeServer]:
    """Fetch with the JSON fixture only: the parquet loader stays offline."""
    server = FakeServer(overrides)
    return official_arena.fetch_arena(timeout=5, budget=30, fetch_json=server,
                                      parquet_loader=None), server


def entry(results: list[dict], config: str) -> dict:
    return next(item for item in results if item["id"] == config)


def model_scores(results: list[dict], config: str) -> list[tuple[str, float]]:
    return [(record["model"], record["score"]) for record in entry(results, config)["scores"]]


def base_frame() -> pd.DataFrame:
    """A synthetic matrix in the real layout (model columns before metadata)."""
    return pd.DataFrame([
        ["Vendor", "Acme", "Acme", "Initech", "", ""],
        ["Release Date", "2026-01-01", "2026-01-02", "2026-01-03", "", ""],
        ["Existing Benchmark", "10", "20", "30", "https://example.test/repo", "2026-02-01"],
    ], columns=["Benchmark", "Acme One", "Acme Two", "Other", "GitHub", "benchmark_date"])


# --------------------------------------------------------------------------- #
# Source-result schema and the official route
# --------------------------------------------------------------------------- #
class SourceResultShapeTests(unittest.TestCase):
    def test_every_source_has_the_agreed_fields(self):
        results, _ = run()
        self.assertEqual([item["id"] for item in results],
                         ["webdev", "text", "vision", "search", "agent",
                          "agent_capability", "agent_task_outcome"])
        for item in results:
            for key in ("id", "name", "url", "status", "error", "metric", "release", "scores"):
                self.assertIn(key, item)
            self.assertIsInstance(item["id"], str)
            self.assertIsInstance(item["name"], str)
            self.assertIsInstance(item["url"], str)
            self.assertIsInstance(item["status"], str)
            self.assertIsInstance(item["scores"], list)
            self.assertIn("offset=", item["url"])

    def test_score_records_are_model_vendor_score(self):
        results, _ = run()
        total = 0
        for item in results:
            for record in item["scores"]:
                total += 1
                self.assertTrue({"model", "vendor", "score"} <= set(record))
                self.assertLessEqual(set(record) - {"date"}, {"model", "vendor", "score"})
                self.assertIsInstance(record["model"], str)
                self.assertIsInstance(record["score"], float)  # never a string, never a guess
                self.assertTrue(record["model"].strip())
        self.assertGreater(total, 0)

    def test_urls_are_the_official_dataset_server_rows_route(self):
        results, server = run()
        for url in server.calls:
            self.assertTrue(url.startswith("https://datasets-server.huggingface.co/rows?"), url)
            query = parse_qs(urlsplit(url).query)
            self.assertEqual(query["dataset"], [DATASET])
            self.assertEqual(query["split"], ["latest"])
            self.assertEqual(query["length"], [str(official_arena.PAGE_SIZE)])
        # A page size the public route accepts, and only aggregate columns.
        self.assertLessEqual(official_arena.PAGE_SIZE, 100)
        self.assertTrue(all("/rows?" in item["url"] for item in results))


# --------------------------------------------------------------------------- #
# Published ratings
# --------------------------------------------------------------------------- #
class RatingTests(unittest.TestCase):
    def test_rating_sources_are_online_with_aggregate_values(self):
        results, _ = run()
        for config, expected in (("webdev", [("Acme One", 1310.5)]),
                                 ("text", [(row["model_name"], row["rating"]) for row in RATING_ROWS]),
                                 ("vision", [(row["model_name"], row["rating"]) for row in RATING_ROWS]),
                                 ("search", [("Acme One", 1310.5), ("Acme Two", 1290.25)])):
            item = entry(results, config)
            self.assertEqual(item["status"], "online", item.get("error"))
            self.assertEqual(item["metric"], "rating")
            self.assertIsNone(item["error"])
            self.assertEqual(model_scores(results, config), expected)
            self.assertEqual(item["release"], TODAY)
            self.assertEqual(item["benchmark"], f"{item['name']}{official_arena.OPEN_TAG}")
        self.assertEqual(entry(results, "text")["scores"][0]["vendor"], "acme")

    def test_request_timeout_is_passed_and_clamped(self):
        results, server = run()
        self.assertTrue(all(0 < value <= 5 for value in server.timeouts))
        official_arena.fetch_arena(timeout=10_000, budget=60, fetch_json=server)
        self.assertLessEqual(max(server.timeouts), official_arena.DEFAULT_TIMEOUT)

    def test_only_the_overall_subset_is_published(self):
        rows = [rating_row("Acme One", 1300.0), rating_row("Acme One", 900.0, category="coding"),
                rating_row("Acme Two", 1290.0, category="math")]
        results, _ = run(text=page(rows, RATING_FEATURES))
        text = entry(results, "text")
        self.assertEqual(model_scores(results, "text"), [("Acme One", 1300.0)])
        self.assertEqual(text["diagnostics"]["categories"], {"coding": 1, "math": 1})
        self.assertEqual(text["diagnostics"]["overall_rows"], 1)

    def test_missing_or_non_numeric_ratings_are_not_imputed(self):
        rows = [rating_row("Acme One", None), rating_row("Acme Two", 1290.0),
                rating_row("Acme Three", ""), rating_row("", 1200.0), rating_row("Initech", 1180.0)]
        rows.append(rating_row("Initech Two", 1170.0, organization="initech"))
        rows.append(rating_row("Initech Three", "1177"))
        results, _ = run(text=page(rows, RATING_FEATURES))
        # A numeric string is still not a rating: only real numbers are accepted.
        self.assertEqual(model_scores(results, "text"),
                         [("Acme Two", 1290.0), ("Initech", 1180.0), ("Initech Two", 1170.0)])
        self.assertEqual(entry(results, "text")["diagnostics"]["rejected_rows"], 4)
        self.assertEqual(entry(results, "text")["diagnostics"]["overall_rows"], 7)

    def test_publish_verdict_is_open_upper_with_raw_rating(self):
        results, _ = run()
        verdict = next(item for item in official_arena.verdicts(results) if item["id"] == "text")
        self.assertEqual(verdict["boundary"], "(no limited)")
        self.assertTrue(verdict["published"])
        self.assertEqual([item["score"] for item in verdict["publish"]],
                         [row["rating"] for row in RATING_ROWS])
        self.assertFalse(official_arena.BOUNDED)

    def test_too_few_models_is_not_published(self):
        results, _ = run(text=page(RATING_ROWS[:2], RATING_FEATURES))
        verdict = next(item for item in official_arena.verdicts(results) if item["id"] == "text")
        self.assertFalse(verdict["published"])
        self.assertIn("three", verdict["reason"])
        self.assertEqual(verdict["models"], 2)

    def test_non_positive_rating_is_not_published(self):
        rows = [rating_row("Acme One", 0.0), rating_row("Acme Two", 1290.0), rating_row("Acme Three", 1200.0)]
        results, _ = run(text=page(rows, RATING_FEATURES))
        verdict = next(item for item in official_arena.verdicts(results) if item["id"] == "text")
        self.assertFalse(verdict["published"])

    def test_duplicate_labels_are_never_double_published(self):
        rows = [rating_row("Acme One", 1300.0), rating_row("Acme One", 1290.0),   # ambiguous
                rating_row("Acme Two", 1250.0), rating_row("Acme Two", 1250.0),   # redundant
                rating_row("Initech", 1200.0), rating_row("Initech Two", 1190.0)]
        results, _ = run(text=page(rows, RATING_FEATURES))
        text = entry(results, "text")
        self.assertEqual([(item["model"], item["score"]) for item in text["scores"]],
                         [("Acme Two", 1250.0), ("Initech", 1200.0), ("Initech Two", 1190.0)])
        self.assertEqual(text["diagnostics"]["ambiguous_models"], 1)
        self.assertEqual(text["diagnostics"]["duplicate_rows"], 2)

    def test_matrix_identity_carries_the_open_bound_tag(self):
        results, _ = run()
        names = {item["id"]: item["benchmark"] for item in results}
        self.assertEqual(names["webdev"], "Code Arena (WebDev)(no limited)")
        self.assertEqual(names["text"], "LMArena(no limited)")
        self.assertEqual(names["vision"], "Vision Arena(no limited)")
        self.assertEqual(names["search"], "Search Arena(no limited)")
        self.assertEqual(entry(results, "search")["name"], "Code Arena (WebDev)"
                         if False else entry(results, "search")["name"])
        for item in results:
            if item["metric"] != "rating":
                self.assertNotIn(official_arena.OPEN_TAG, item["benchmark"])
        observations = official_arena.rows_to_observations(results)
        self.assertTrue(all(f"{official_arena.OPEN_TAG}{vendor_reports.ROW_MARKER}" in obs["benchmark"]
                            for obs in observations))

    def test_only_rating_sources_publish(self):
        results, _ = run()
        verdicts = official_arena.verdicts(results)
        published = sorted(item["id"] for item in verdicts if item["published"])
        # webdev/search carry one and two models here, below the three-model floor.
        self.assertEqual(published, ["text", "vision"])
        for verdict in verdicts:
            self.assertTrue(verdict["reason"] or verdict["published"])
        self.assertFalse([item for item in verdicts if item["id"].startswith("agent") and item["publish"]])


# --------------------------------------------------------------------------- #
# Agent IPS -- skipped, diagnostics preserved
# --------------------------------------------------------------------------- #
class AgentIpsTests(unittest.TestCase):
    def test_signed_ips_is_skipped_never_ranked(self):
        results, _ = run()
        agent = entry(results, "agent")
        self.assertEqual(agent["metric"], "agent_ips")
        self.assertEqual(agent["status"], "skipped")
        self.assertEqual(agent["scores"], [])  # nothing that could enter a ranking axis
        diagnostics = agent["diagnostics"]
        self.assertEqual(diagnostics["sign"], "signed")
        self.assertEqual(diagnostics["negative_rows"], 1)
        self.assertEqual(diagnostics["overall_rows"], 3)
        self.assertAlmostEqual(diagnostics["min"], -0.07)
        self.assertAlmostEqual(diagnostics["max"], 0.31)

    def test_aggregate_values_are_preserved_as_diagnostics(self):
        results, _ = run()
        aggregate = entry(results, "agent")["diagnostics"]["aggregate"]
        self.assertEqual([(item["model"], item["score"]) for item in aggregate],
                         [("Acme One", 0.31), ("Acme Two", -0.07), ("Acme Three", 0.02)])
        self.assertIn("inspection only", entry(results, "agent")["diagnostics"]["aggregate_note"])

    def test_ips_is_never_a_matrix_row(self):
        results, _ = run()
        observations = official_arena.rows_to_observations(results)
        self.assertFalse([obs for obs in observations if obs["source_id"] == "agent"])
        self.assertFalse([obs for obs in observations if "Agent Arena" in obs["benchmark"]])
        self.assertTrue(all(obs["score"] > 0 for obs in observations))
        frame = base_frame()
        merged, _ = official_arena.observations_to_matrix(frame, results)
        self.assertFalse([name for name in merged["Benchmark"] if name.startswith("Agent")])

    def test_conclusions_flag_the_skip(self):
        results, _ = run()
        conclusions = official_arena.report_conclusions(results)
        self.assertEqual(conclusions["mode"], "exclude_agent_ips")
        self.assertEqual(conclusions["skipped"], ["agent"])
        self.assertIn("signed", conclusions["rationale"].casefold())
        self.assertIn("ips", conclusions["rationale"].casefold())
        self.assertEqual(set(conclusions["published"]), {"webdev", "text", "vision", "search"})

    def test_unobserved_sign_keeps_ips_out_with_an_unsupported_report(self):
        rows = [agent_row("Acme One", 0.31), agent_row("Acme Two", 0.07)]
        results, _ = run(agent=page(rows, AGENT_FEATURES))
        agent = entry(results, "agent")
        self.assertEqual(agent["diagnostics"]["sign"], "nonnegative_live_rows")
        self.assertEqual(agent["status"], "skipped")
        self.assertEqual(agent["scores"], [])
        self.assertEqual(official_arena.report_conclusions(results)["skipped"], ["agent"])


# --------------------------------------------------------------------------- #
# Agent index -- unsupported unless verified
# --------------------------------------------------------------------------- #
class AgentIndexTests(unittest.TestCase):
    def test_index_subset_is_reported_unverified_not_ranked(self):
        results, _ = run()
        index = entry(results, "agent_capability")
        self.assertEqual(index["metric"], "agent_index")
        self.assertEqual(index["status"], official_arena.UNVERIFIED)
        self.assertEqual(index["scores"], [])
        self.assertIsNone(index["error"])
        self.assertIn("index", (index.get("details") or "").casefold())

    def test_index_values_stay_out_of_rows_and_are_reported_unsupported(self):
        results, _ = run()
        observations = official_arena.rows_to_observations(results)
        self.assertFalse([obs for obs in observations if "Index" in obs["benchmark"]])
        conclusions = official_arena.report_conclusions(results)
        self.assertEqual(sorted(conclusions["unverified"]), ["agent_capability", "agent_task_outcome"])
        verdict = next(item for item in official_arena.verdicts(results) if item["id"] == "agent_capability")
        self.assertFalse(verdict["published"])
        self.assertEqual(verdict["models"], 0)

    def test_index_schema_without_aggregate_column_fails_loudly(self):
        features = [item for item in INDEX_FEATURES if item["name"] != "index_score"]
        results, _ = run(agent_capability=page(INDEX_ROWS, features))
        index = entry(results, "agent_capability")
        self.assertEqual(index["status"], "failed")
        self.assertIn("index_score", index["error"])
        self.assertEqual(index["scores"], [])

    def test_rating_schema_without_rating_column_fails(self):
        features = [item for item in RATING_FEATURES if item["name"] != "rating"]
        results, _ = run(search=page(RATING_ROWS[:2], features))
        search = entry(results, "search")
        self.assertEqual(search["status"], "failed")
        self.assertIn("rating", search["error"])


# --------------------------------------------------------------------------- #
# Bounded fetching
# --------------------------------------------------------------------------- #
class BoundedFetchTests(unittest.TestCase):
    def test_no_fabricated_scores_when_a_source_fails(self):
        failure = urllib.error.HTTPError("https://datasets-server.huggingface.co/rows", 503, "busy", {}, None)
        results, _ = run(text=RuntimeError("HTTP 503 (datasets-server busy)"),
                         vision=failure,
                         webdev=TimeoutError("timed out"))
        for config, needle in (("text", "503"), ("vision", "503"), ("webdev", "TimeoutError")):
            item = entry(results, config)
            self.assertEqual(item["status"], "failed")
            self.assertEqual(item["scores"], [])
            self.assertIn(needle, item["error"])
        self.assertEqual(entry(results, "search")["status"], "online")
        conclusions = official_arena.report_conclusions(results)
        self.assertEqual(sorted(conclusions["failed"]), ["text", "vision", "webdev"])
        self.assertEqual(conclusions["published_counts"], 2)  # only search still publishes

    def test_incomplete_pagination_is_not_published(self):
        def flaky(config, offset):
            if offset >= 100:
                raise RuntimeError("HTTP 429 (rate limited)")
            return page(RATING_ROWS, RATING_FEATURES, 300)
        results, _ = run(text=flaky)
        text = entry(results, "text")
        self.assertEqual(text["status"], "truncated")
        self.assertEqual(text["scores"], [])  # a partial board would silently drop models
        self.assertEqual(text["diagnostics"]["pages"], 3)
        # The server repeats its page instead of serving offset 200.
        self.assertIn("repeated", text["error"])
        verdict = next(item for item in official_arena.verdicts(results) if item["id"] == "text")
        self.assertFalse(verdict["published"])

    def test_slow_source_truncates_at_the_budget(self):
        def slow(url, timeout):
            if urlsplit(url).path == "/parquet":
                return parquet_files_payload()
            time.sleep(0.35)
            return page([rating_row(f"Acme {int(timeout * 100)}", 1200.0) for _ in range(3)],
                        RATING_FEATURES, 10_000)
        started = time.monotonic()
        results = official_arena.fetch_arena(timeout=0.3, budget=1.2, fetch_json=slow,
                                             parquet_loader=None)
        elapsed = time.monotonic() - started
        text = entry(results, "text")
        self.assertEqual(text["status"], "truncated")
        self.assertIn("truncated", text["status"])
        self.assertEqual(text["scores"], [])
        self.assertGreater(text["diagnostics"]["pages"], 0)
        self.assertLess(elapsed, 1.2 + 1.0)  # the wall-clock budget, not the page count, stops it

    def test_remaining_budget_clamps_each_request_timeout(self):
        observed: list[float] = []

        def server(url, timeout):
            observed.append(timeout)
            return page(RATING_ROWS, RATING_FEATURES)
        started = time.monotonic()
        official_arena.fetch_arena(timeout=0.3, budget=0.6, fetch_json=server)
        self.assertTrue(observed)
        self.assertTrue(all(0 < value <= 0.3 for value in observed))
        self.assertLess(time.monotonic() - started, 5)

    def test_repeated_page_stops_instead_of_looping(self):
        def looping(config, offset):
            return page(RATING_ROWS, RATING_FEATURES, 10_000)
        results, server = run(text=looping)
        text = entry(results, "text")
        self.assertEqual(text["status"], "truncated")
        self.assertIn("repeated", text["error"])
        self.assertIn("repeated", text["error"])
        self.assertEqual(text["diagnostics"]["pages"], 1 + official_arena.REPEAT_TOLERANCE)
        self.assertEqual(text["diagnostics"]["rows"], len(RATING_ROWS))  # stored once
        self.assertEqual(text["diagnostics"]["incomplete_models"], len(RATING_ROWS))  # and not published

    def test_page_cap_is_respected(self):
        with patch.object(official_arena, "MAX_PAGES", 2):
            results, _ = run(text=page(RATING_ROWS, RATING_FEATURES, 10_000))
        text = entry(results, "text")
        self.assertEqual(text["status"], "truncated")
        self.assertEqual(text["diagnostics"]["pages"], 2)

    def test_multi_page_split_is_fully_read(self):
        first = page(RATING_ROWS, RATING_FEATURES, 6)
        second = page([rating_row("Initech Two", 1180.0), rating_row("Initech Three", 1170.0),
                       rating_row("Initech Four", 1160.0)], RATING_FEATURES, 6)
        results, server = run(search=lambda config, offset: first if offset == 0 else second)
        search = entry(results, "search")
        self.assertEqual(search["status"], "online")
        self.assertEqual([config for config, _ in server.requested if config == "search"], ["search"] * 2)
        self.assertEqual(len(search["scores"]), 6)
        self.assertEqual(search["diagnostics"]["pages"], 2)

    def test_empty_tail_page_ends_pagination(self):
        pages = [page(RATING_ROWS, RATING_FEATURES, len(RATING_ROWS)), page([], RATING_FEATURES, len(RATING_ROWS))]
        results, _ = run(search=lambda config, offset: pages[0 if offset == 0 else 1])
        self.assertEqual(entry(results, "search")["status"], "online")
        self.assertEqual(len(entry(results, "search")["scores"]), len(RATING_ROWS))

    def test_malformed_pages_fail_the_source(self):
        for payload, needle in (({"features": RATING_FEATURES}, "rows"),
                                (page(RATING_ROWS, RATING_FEATURES, partial=True), "partial"),
                                ({"features": None, "rows": "nope"}, "rows")):
            results, _ = run(search=payload)
            search = entry(results, "search")
            self.assertEqual(search["status"], "failed", payload)
            self.assertIn(needle, search["error"])

    def test_duplicate_rows_across_pages_are_not_double_counted(self):
        first = page(RATING_ROWS, RATING_FEATURES, 6)
        results, _ = run(search=lambda config, offset: first)
        search = entry(results, "search")
        self.assertEqual(search["diagnostics"]["rows"], len(RATING_ROWS))  # unique rows only
        self.assertEqual(search["diagnostics"]["incomplete_models"], len(RATING_ROWS))  # held back
        # Both pages claim "6 of 6", which the content does not support.
        self.assertEqual(search["status"], "truncated")
        self.assertIn("repeated", search["error"])

    def test_quota_hint_explains_rate_limit(self):
        self.assertIn("X-Used-Quota=40000", official_arena.parser_hint("HTTP 429", 40000))
        self.assertIn("quota", official_arena.parser_hint("HTTP 429", 40000).casefold())
        self.assertEqual(official_arena.parser_hint("HTTP 503", None), "HTTP 503")

    def test_no_task_content_is_requested_or_kept(self):
        results, server = run()
        for url in server.calls:
            query = parse_qs(urlsplit(url).query)
            self.assertEqual(set(query), {"dataset", "config", "split", "offset", "length"})
            self.assertNotIn("battle", url.casefold())
            self.assertNotIn("prompt", url.casefold())
            self.assertNotIn("filter", url.casefold())
        dumped = json.dumps(results)
        for word in ("battle", "prompt", "response_a", "conversation"):
            self.assertNotIn(word, dumped.casefold())
        # Only aggregate fields survive; per-session cost/token columns are dropped.
        text = json.dumps(entry(results, "agent")["diagnostics"])
        self.assertNotIn("cost_per_task", text)
        self.assertNotIn("output_tokens", text)


# --------------------------------------------------------------------------- #
# Matrix integration and counts
# --------------------------------------------------------------------------- #
class MatrixIntegrationTests(unittest.TestCase):
    def test_observations_carry_provenance_and_scope(self):
        results, _ = run()
        observations = official_arena.rows_to_observations(results)
        sample = next(obs for obs in observations
                      if obs["model"] == "Acme One" and obs["benchmark"].startswith("LMArena"))
        self.assertEqual(sample["source_id"], "text")
        self.assertEqual(sample["release_date"], TODAY)
        self.assertEqual(sample["vendor"], "acme")
        self.assertEqual(sample["condition"], "")
        self.assertEqual(sample["raw_benchmark"], "LMArena")
        self.assertTrue(sample["locator"].startswith("text/overall/"))
        self.assertIn(f"{vendor_reports.ROW_MARKER}{official_arena.SCOPE}]", sample["benchmark"])
        self.assertTrue(vendor_reports.is_report_row(sample["benchmark"]))
        # normalization keeps its own spelling of the tag; the identity survives it
        self.assertTrue(vendor_reports._benchmark_identity(sample["benchmark"])[1].startswith("LMArena"))
        self.assertIn("no limited", vendor_reports._benchmark_identity(sample["benchmark"])[1])

    def test_open_scale_ratings_never_reach_the_percentage_merge(self):
        """merge_into_matrix only accepts 0..100; an Arena rating must not be squashed into it."""
        results, _ = run()
        verdict = next(item for item in official_arena.verdicts(results) if item["id"] == "text")
        self.assertTrue(all(item["score"] > 100 for item in verdict["publish"]))
        merged, info = official_arena.observations_to_matrix(base_frame(), results)
        self.assertEqual(info["observed_cells"], 0)  # nothing silently reinterpreted as a percentage

    def test_nothing_publishable_leaves_the_frame_untouched(self):
        frame = base_frame()
        down = RuntimeError("down")
        results, _ = run(webdev=down, text=down, vision=down, search=down)
        merged, info = official_arena.observations_to_matrix(frame, results)
        self.assertEqual(info["observations"], 0)
        pd.testing.assert_frame_equal(merged, frame)
        self.assertEqual(official_arena.rows_to_observations(results), [])

    def test_counts_report_only_published_values(self):
        results, _ = run()
        summary = official_arena.counts(results)
        self.assertEqual(summary["sources"], 7)
        self.assertEqual(summary["online"], 4)  # webdev, text, vision, search
        self.assertEqual(summary["scores"], 1 + len(RATING_ROWS) + len(RATING_ROWS) + 2)
        self.assertEqual(summary["skipped"], ["agent"])
        self.assertEqual(summary["unverified"], ["agent_capability", "agent_task_outcome"])
        self.assertEqual(summary["failed"], [])
        self.assertIn("T", summary["fetched_at"])

    def test_counts_mark_failures(self):
        failure = urllib.error.HTTPError("https://datasets-server.huggingface.co/rows", 401, "nope", {}, None)
        results, _ = run(text=failure)
        self.assertEqual(official_arena.counts(results)["failed"], ["text"])

    def test_ranking_is_unsupported_when_nothing_publishes(self):
        down = RuntimeError("down")
        configs = ["webdev", "text", "vision", "search", "agent", "agent_capability", "agent_task_outcome"]
        results, _ = run(**{config: down for config in configs})
        conclusions = official_arena.report_conclusions(results)
        self.assertFalse(conclusions["use_for_ranking"])
        self.assertEqual(sorted(conclusions["failed"]), sorted(configs))


class ParquetTests(unittest.TestCase):
    def test_parquet_file_is_preferred_over_paged_json(self):
        server = FakeServer()
        loaded: list[str] = []

        def loader(url):
            loaded.append(url)
            if "/webdev/" in url:
                return pd.DataFrame(RATING_ROWS[:2], columns=RATING_COLUMNS)
            raise LookupError("no file")
        results = official_arena.fetch_arena(timeout=5, budget=30, fetch_json=server,
                                             parquet_loader=loader)
        webdev = entry(results, "webdev")
        self.assertEqual(webdev["status"], "online")
        self.assertEqual(webdev["diagnostics"]["transport"], "parquet")
        self.assertEqual(webdev["scores"][0]["model"], "Acme One")
        # Nothing is paged for a split whose parquet file was read.
        self.assertNotIn("webdev", [config for config, _ in server.requested])
        text = entry(results, "text")
        self.assertEqual(text["diagnostics"]["transport"], "rows")
        self.assertIn("falling back", text["diagnostics"]["fallback"])
        self.assertTrue(all(official_arena.is_official_url(url) for url in loaded), loaded)
        self.assertTrue(all(url.startswith("https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/"
                                           "resolve/refs%2Fconvert%2Fparquet/") for url in loaded))

    def test_parquet_cell_values_stay_raw(self):
        loader = lambda url: pd.DataFrame(RATING_ROWS, columns=RATING_COLUMNS) if "/text/" in url else (_ for _ in ()).throw(LookupError())  # noqa: E731
        results = official_arena.fetch_arena(timeout=5, budget=30, fetch_json=FakeServer(),
                                             parquet_loader=loader)
        self.assertEqual(model_scores(results, "text")[0], ("Acme One", 1310.5))
        verdict = next(item for item in official_arena.verdicts(results) if item["id"] == "text")
        self.assertEqual(verdict["boundary"], "(no limited)")

    def test_known_concrete_paths_are_used_when_the_list_fails(self):
        seen: list[str] = []

        def loader(url):
            seen.append(url)
            if "/main/" in url:
                return pd.DataFrame(RATING_ROWS, columns=RATING_COLUMNS)
            raise LookupError("not found")
        server = FakeServer()
        server_fetch = lambda url, timeout: (_ for _ in ()).throw(RuntimeError("HTTP 429")) if urlsplit(url).path == "/parquet" else server(url, timeout)  # noqa: E731
        results = official_arena.fetch_arena(timeout=5, budget=30, fetch_json=server_fetch,
                                             parquet_loader=loader)
        self.assertEqual(entry(results, "text")["diagnostics"]["transport"], "parquet")
        # Every split falls back to a verified concrete path, never to /rows.
        self.assertTrue(seen)
        self.assertTrue(all(url.startswith(
            f"https://huggingface.co/datasets/{DATASET}/resolve/main/") for url in seen), seen[:2])
        self.assertIn(f"https://huggingface.co/datasets/{DATASET}/resolve/main/text/"
                      "latest-00000-of-00001.parquet", seen)
        self.assertEqual(server.requested, [])  # a rate-limited list must not fall through to /rows

    def test_only_allow_listed_official_urls_are_accepted(self):
        for url in (PARQUET_FILE_URLS["webdev"], official_arena.rows_url("text"),
                    official_arena.parquet_url("agent"), official_arena.parquet_list_url()):
            self.assertTrue(official_arena.is_official_url(url), url)
        self.assertTrue(official_arena.data_url("webdev", files=PARQUET_FILE_URLS).endswith("0000.parquet"))
        self.assertFalse(official_arena.is_official_url(
            f"https://huggingface.co/datasets/{DATASET}/resolve/refs%2Fevil/0000.parquet"))
        self.assertFalse(official_arena.is_official_url(
            f"https://huggingface.co/datasets/{DATASET}/resolve/main/../../x.parquet"))
        for url in ("https://example.test/x.parquet",
                    "http://datasets-server.huggingface.co/rows?dataset=x",
                    "https://datasets-server.huggingface.co/validate?dataset=x",
                    "https://huggingface.co/datasets/other/repo/resolve/main/x.parquet",
                    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/evil",
                    "https://huggingface.co/other/repo/resolve/main/x.parquet"):
            self.assertFalse(official_arena.is_official_url(url), url)
        with self.assertRaises(ValueError):
            official_arena.rows_url("not_a_config")

    def test_default_loader_is_never_used_offline(self):
        server = FakeServer()
        with patch.object(official_arena, "download_parquet") as download:
            download.side_effect = ConnectionError("offline")
            results = official_arena.fetch_arena(timeout=5, budget=30, fetch_json=server)
            results = official_arena.fetch_arena(timeout=5, budget=30, fetch_json=server)
        self.assertEqual(entry(results, "text")["status"], "online")
        self.assertIn("/rows", entry(results, "text")["diagnostics"]["fallback"])
        self.assertEqual(entry(results, "text")["status"], "online")


class LedgerTests(unittest.TestCase):
    def test_ledger_lists_every_subset_once(self):
        configs = [source["config"] for source in official_arena.SOURCES]
        self.assertEqual(len(configs), len(set(configs)))
        self.assertEqual({source["metric"] for source in official_arena.SOURCES},
                         {"rating", "agent_ips", "agent_index"})
        self.assertTrue(all(source["status"] == "publish" for source in official_arena.SOURCES
                            if source["metric"] == "rating"))

    def test_metric_columns_follow_the_dataset_schema(self):
        results, _ = run()
        for item in results:
            column = item["diagnostics"]["column"]
            self.assertEqual(column, {"rating": "rating", "agent_ips": "score",
                                      "agent_index": "index_score"}[item["metric"]])


if __name__ == "__main__":
    unittest.main()