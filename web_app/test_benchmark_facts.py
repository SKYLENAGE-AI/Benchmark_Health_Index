"""Regression tests for the verified benchmark metadata registry and resolver."""
import json
import re
import unittest

from . import benchmark_facts as facts


def task_count(name, **kwargs):
    return facts.get_benchmark_facts(name, **kwargs)["task_count"]


def count(name, **kwargs):
    found = task_count(name, **kwargs)
    return found["value"] if found else None


class RegistryInvariantTests(unittest.TestCase):
    """Every fact record must be complete, sourced and version-scoped."""

    def _records(self):
        for key, spec in facts.FACTS.items():
            for kind in ("task_count", "released"):
                if isinstance(spec.get(kind), dict):
                    yield key, None, kind, spec[kind]
            for subset, sub in (spec.get("subsets") or {}).items():
                for kind in ("task_count", "released"):
                    if isinstance(sub.get(kind), dict):
                        yield key, subset, kind, sub[kind]

    def test_every_fact_carries_value_unit_scope_and_source(self):
        for key, subset, kind, record in self._records():
            with self.subTest(benchmark=key, subset=subset, kind=kind):
                self.assertIn("value", record)
                self.assertIsNotNone(record["value"])
                self.assertIn("unit", record)
                self.assertTrue(record["scope"], "facts must state their scope")
                self.assertTrue(record["source_url"].startswith("https://"))
                self.assertRegex(record.get("verified_at", ""), r"^\d{4}-\d{2}-\d{2}$")

    def test_task_counts_are_positive_integers(self):
        for key, subset, kind, record in self._records():
            if kind == "task_count":
                self.assertIsInstance(record["value"], int)
                self.assertGreater(record["value"], 0)

    def test_no_average_tokens_fact_is_attributed_to_a_benchmark_row(self):
        for key, spec in facts.FACTS.items():
            self.assertNotIn("average_tokens", spec, f"{key} must not carry a row usage fact")

    def test_every_benchmark_entry_has_required_metadata(self):
        for key, entry in facts._BENCHMARKS.items():
            with self.subTest(benchmark=key):
                self.assertTrue(entry["matrix_name"])
                self.assertIn(entry["family"], {"coding", "agentic_terminal", "computer_use",
                                                "reasoning", "tool_use", "multimodal",
                                                "machine_learning_engineering",
                                                "abstract_reasoning", "workplace"})
                self.assertIsNotNone(entry.get("description"))
                self.assertIn(key, facts.SOURCE_IDS)
                self.assertIn(key, facts._PUBLISHERS)
                url = entry.get("source_url")
                self.assertTrue(url is None or url.startswith("https://"))

    def test_usage_records_are_scoped_model_and_release_figures(self):
        for key, records in facts.USAGE_RECORDS.items():
            self.assertIn(key, facts._BENCHMARKS)
            for record in records:
                with self.subTest(benchmark=key, model=record.get("model")):
                    self.assertIn(record["unit"], facts.AVERAGE_TOKEN_UNITS)
                    self.assertTrue(record["scope"])
                    self.assertTrue(record["source_url"].startswith("https://"))
                    self.assertTrue(record["model"])
                    self.assertIn("aggregation", record)
                    self.assertIsInstance(record["derived"], bool)
                    self.assertNotRegex(record.get("note", ""),
                                        r"approximately|\bapprox\.?\b|\babout\b")


class VersionSafetyTests(unittest.TestCase):
    """A fact must never move to a neighbouring version or split."""

    def test_swe_bench_verified_is_500_and_never_lite_or_multilingual(self):
        self.assertEqual(count("SWE-bench Verified"), 500)
        self.assertEqual(count("SWE-bench Verified [Vendor report: shared]"), 500)
        self.assertEqual(count("SWE-bench Verified (Single attempt) [Vendor report: shared]"), 500)
        self.assertEqual(count("SWE-bench Verified official harness submission "
                               "(percent resolved, report-best run per model)"), 500)
        self.assertEqual(count("SWE-bench Lite"), 300)
        self.assertEqual(count("SWE-bench Multilingual"), 300)
        self.assertEqual(count("SWE-bench"), 2294)
        self.assertIsNone(count("SWE-Bench Verified-V2"))

    def test_terminal_bench_versions_keep_their_own_task_counts(self):
        expected = {
            "Terminal-Bench 2.0": 89,
            "Terminal-Bench-V2": 89,
            "Terminal-Bench 2.0 (Terminus-2) [Vendor report: shared]": 89,
            "Terminal Bench 2.1": 89,
            "Terminal-Bench 3.0 [Vendor report: shared]": 74,
            "Terminal-Bench 4.0 [Vendor report: shared]": 66,
            "Terminal-Bench 4.0 (AA) [Vendor report: shared]": 66,
            "Terminal-Bench 4.1": 66,
            "Terminal-Bench-AA 4.1": 66,
            "Terminal-Bench 4.1 (Cheating-adjusted) [Vendor report: shared]": 66,
            "Terminal-Bench-Science 0.1 (AA) [Vendor report: shared]": 70,
        }
        for name, value in expected.items():
            with self.subTest(name=name):
                self.assertEqual(count(name), value)

    def test_unregistered_terminal_versions_get_no_count(self):
        for name in ("Terminal-Bench-V2.5", "Terminal-Bench 5.0", "Terminal-Bench Challenges"):
            with self.subTest(name=name):
                self.assertIsNone(task_count(name))
                reasons = {item["reason"] for item in facts.get_benchmark_facts(name)["unresolved"]}
                self.assertIn("no canonical benchmark match", reasons)

    def test_terminal_bench_41_release_metadata_matches_the_release_note(self):
        found = facts.get_benchmark_facts("Terminal-Bench 4.1")["benchmark"]["source"]["release"]
        self.assertEqual(found, {"version": "4.1", "released": "2026-11-09"})

    def test_named_splits_never_inherit_the_parent_count(self):
        cases = {
            "FrontierCode (Diamond)": "unregistered_subset",
            "HLE-Diamond [Vendor report: shared]": "unregistered_subset",
            "GPQA-Super": "unregistered_subset",
        }
        for name, reason in cases.items():
            with self.subTest(name=name):
                result = facts.get_benchmark_facts(name)
                self.assertIsNotNone(result["benchmark"], name)
                self.assertIsNone(result["task_count"])
                self.assertEqual(result["task_count_reason"], reason)

    def test_osworld_2x_sets_do_not_reuse_the_original_369(self):
        self.assertEqual(count("OSWorld"), 369)
        self.assertEqual(count('OSWorld 2.0 [Vendor report: shared]'), 108)
        self.assertEqual(count('OSWorld 2.1 [Vendor report: shared]'), 108)
        # Versioned manifests are not facts about Verified, Lite or Offline runs.
        for name in ("OSWorld-Verified [Vendor report: shared]",
                     "OSWorld-V2 Lite", "OSWorld 2.1 (Offline subset) [Vendor report: shared]",
                     "OSWorld-2.0 (Offline subset Partial score) [Vendor report: shared]"):
            with self.subTest(name=name):
                self.assertIsNone(count(name))
                self.assertIn(facts.get_benchmark_facts(name)["benchmark"]["id"], {"osworld"})

    def test_frontiercode_100_belongs_to_the_11_main_split_only(self):
        self.assertEqual(count("FrontierCode 1.1"), 100)
        self.assertEqual(count("FrontierCode 1.1 (Main)"), 100)
        self.assertIsNone(count("FrontierCode"))
        self.assertIsNone(count("FrontierCode (Diamond)"))

    def test_programbench_metric_rows_share_one_task_set(self):
        for name in ("ProgramBench", "ProgramBench (Resolved; mini-SWE-agent)",
                     "ProgramBench (Almost; mini-SWE-agent)",
                     "ProgramBench (Almost Solved) [Vendor report: shared]",
                     "ProgramBench (Almost@1) [Vendor report: shared]"):
            with self.subTest(name=name):
                self.assertEqual(count(name), 200)

    def test_split_and_variant_rows_never_report_a_base_count(self):
        cases = {
            "OSWorld-Verified [Vendor report: shared]": "osworld",
            "OSWorld-V2 Lite": "osworld",
            "OSWorld 2.1 (Offline subset) [Vendor report: shared]": "osworld",
            "FrontierCode (Diamond)": "frontiercode",
            "GPQA-Super": "gpqa",
            "Toolathlon Verified": "toolathlon_verified",
        }
        for name, benchmark_id in cases.items():
            with self.subTest(name=name):
                result = facts.get_benchmark_facts(name)
                self.assertEqual(result["benchmark"]["id"], benchmark_id)
                self.assertIsNone(result["task_count"])

    def test_bare_scoring_conditions_still_inherit_their_set_size(self):
        cases = {
            "SWE-bench Verified (Single attempt) [Vendor report: shared]": 500,
            "Terminal-Bench 4.1 (Cheating-adjusted) [Vendor report: shared]": 66,
            "ProgramBench (Almost; mini-SWE-agent)": 200,
            "DeepSWE 1.1 (Resolved) [Vendor report: shared]": 113,
        }
        for name, value in cases.items():
            with self.subTest(name=name):
                self.assertEqual(count(name), value)

    def test_work360_publisher_suffix_resolves_by_allowlist(self):
        allowlisted = "Work360 (Work360 overall aggregate (publisher report))"
        self.assertEqual(facts.resolve_benchmark_name(allowlisted)["benchmark_id"], "work360")
        # The same row without the allowlisted suffix is still the same benchmark.
        self.assertEqual(facts.resolve_benchmark_name("Work360")["benchmark_id"], "work360")
        # ...but an unknown parenthetical is never silently accepted.
        self.assertFalse(facts.resolve_benchmark_name("Work360 (custom split)")["matched"])

    def test_unverified_names_and_incomplete_protocols_get_no_facts(self):
        for name in ("Unknown Codename 952", "NanoGPT (unregistered split)",
                     "HELM Capabilities (helm-v1.15.0; percent (%) | GPQA - COT correct)"):
            with self.subTest(name=name):
                result = facts.get_benchmark_facts(name)
                self.assertIsNone(result["benchmark"])
                self.assertIsNone(result["task_count"])
                self.assertIsNone(result["average_tokens"])
                self.assertEqual(result["task_count_reason"], "unresolved_benchmark")


class SchemaTests(unittest.TestCase):
    def test_schema_shape_is_stable_and_json_safe(self):
        result = facts.get_benchmark_facts("SWE-bench Verified [Vendor report: shared]")
        self.assertEqual(result["schema_version"], facts.SCHEMA_VERSION)
        for key in ("name", "family", "benchmark", "task_count", "task_count_reason",
                    "average_tokens", "average_tokens_reason", "reference_average_tokens",
                    "verified", "unresolved"):
            self.assertIn(key, result)
        self.assertEqual(set(result["task_count"]),
                         {"value", "unit", "scope", "source_url", "verified_at", "evidence"})
        self.assertEqual(result["benchmark"]["id"], "swe_bench_verified")
        self.assertEqual(result["benchmark"]["source"]["url"], "https://www.swebench.com/verified.html")
        self.assertEqual(result["benchmark"]["family"], "coding")
        json.dumps(result)  # must be serialisable for the REST layer

    def test_unresolved_payload_has_no_null_benchmark_and_json_safe(self):
        result = facts.get_benchmark_facts("Unknown Bench [Vendor report: shared]")
        self.assertIsNone(result["benchmark"])
        self.assertEqual(result["name"], "Unknown Bench")
        self.assertIn({"field": "benchmark", "reason": "no canonical benchmark match"},
                      result["unresolved"])
        json.dumps(result)

    def test_caller_family_is_echoed_but_never_used_for_lookup(self):
        echoed = facts.get_benchmark_facts("SWE-bench Verified", family="Agentic SE")
        wrong_family = facts.get_benchmark_facts("SWE-bench Verified", family="Tool Use")
        self.assertEqual(echoed["family"], "Agentic SE")
        self.assertEqual(echoed["task_count"]["value"], 500)
        self.assertEqual(wrong_family["task_count"]["value"], 500)
        # ...and a family label that is not itself a benchmark name never resolves.
        self.assertIsNone(facts.get_benchmark_facts("Agentic SE", family="Agentic SE")["benchmark"])

    def test_verified_list_matches_returned_fields(self):
        result = facts.get_benchmark_facts("Terminal-Bench 4.1")
        verified = {(item["field"], item["source_url"]) for item in result["verified"]}
        self.assertIn(("task_count", "https://huggingface.co/datasets/harborframework/terminal-bench"),
                      verified)


class NoGuessTests(unittest.TestCase):
    def test_work360_gets_metadata_but_no_count_and_no_token_figure(self):
        name = "Work360 (Work360 overall aggregate (publisher report))"
        result = facts.get_benchmark_facts(name)
        self.assertEqual(result["benchmark"]["id"], "work360")
        self.assertIn("workplace", result["benchmark"]["family"])
        self.assertIsNone(result["task_count"])
        self.assertEqual(result["task_count_reason"], "no_verified_task_count")
        self.assertIsNone(result["average_tokens"])
        self.assertEqual(result["reference_average_tokens"], [])

    def test_work360_relative_token_drop_is_never_converted_to_an_absolute(self):
        article = ("Token efficiency and cost. Qwen4-Max outperforms Qwen3.8-Max with fewer tokens: "
                   "on Work360, token usage drops by approximately 24% and 35% at Xhigh and High "
                   "effort, respectively; on Terminal-Bench 4.0, the reductions are approximately "
                   "48% and 49%, respectively. In our Work360 evaluation, the average cost per task "
                   "drops from $4.43 to $1.67.")
        self.assertEqual(facts.extract_average_token_claims(article), [])

    def test_relative_and_ambiguous_statements_are_not_claims(self):
        rejected = [
            # cost, not tokens
            "In our Work360 evaluation, the average cost per task drops from $4.43 to $1.67.",
            # a range, not one model's absolute
            "The model uses large amounts of tokens (21.6B on its leaderboard run vs 6.5B for Opus 5).",
            # version not pinned
            "Claude Sonnet 5.5 always tracks the latest published version, and used an average of "
            "12 tokens per task.",
            # pronoun subject, two models in one sentence
            "On GPQA Diamond, Opus 5 used an average of 900 tokens per task and Sonnet 5 used an "
            "average of 800 tokens per task.",
            # several task sets in one sentence
            "On Work360 and Terminal-Bench 4.0, Opus 5 consumed an average of 12 million tokens per task.",
            # task set not a canonical benchmark
            "On Some Internal Suite, Opus 5 consumed an average of 12 million tokens per task.",
        ]
        for text in rejected:
            with self.subTest(text=text[:48]):
                self.assertEqual(facts.extract_average_token_claims(text), [])

    def test_absolute_first_party_statement_extracts_exactly(self):
        prose = ("When running SWE-Bench Verified, MiniMax-M2.5 consumed an average of 3.52 million "
                 "tokens per task. In comparison, M2.1 consumed 3.72M tokens.")
        self.assertEqual(facts.extract_average_token_claims(prose),
                         [{"benchmark": "SWE-Bench Verified", "model": "MiniMax-M2.5",
                           "value": 3520000.0, "unit": "output tokens per task",
                           "locator": "prose:'SWE-Bench Verified'"}])

    def test_usage_records_are_scoped_references_never_row_attributes(self):
        row = facts.get_benchmark_facts("Toolathlon")  # no model: row covers many models
        self.assertIsNone(row["average_tokens"])
        self.assertEqual(row["average_tokens_reason"], "no_model_scope")
        self.assertEqual([r["model"] for r in row["reference_average_tokens"]],
                         ["Gemini 3 Pro Preview"])
        self.assertTrue(row["reference_average_tokens"][0]["as_reference"])
        # An explicit model that the record does not describe gets nothing.
        self.assertEqual(facts.get_benchmark_facts("Toolathlon", model="GPT-5")
                         ["reference_average_tokens"], [])


class ReferenceUsageTests(unittest.TestCase):
    """Report-published reference figures: exact, scoped, never row attributes."""

    def test_zerobench_main_and_subquestions_are_separate_splits(self):
        main = facts.get_benchmark_facts("ZeroBench", model="o1")
        sub = facts.get_benchmark_facts("ZeroBench(sub)", model="o1")
        self.assertEqual([(r["value"], r["unit"]) for r in main["reference_average_tokens"]],
                         [(7496, "output (completion) tokens per question")])
        self.assertEqual([(r["value"], r["unit"]) for r in sub["reference_average_tokens"]],
                         [(3891, "output (completion) tokens per subquestion")])
        # No cross-split inheritance in either direction, and no row attribute.
        other_sub = facts.get_benchmark_facts("ZeroBench (subquestions)")
        self.assertEqual([r["value"] for r in other_sub["reference_average_tokens"]], [3891])
        self.assertNotEqual(main["reference_average_tokens"][0]["unit"],
                            other_sub["reference_average_tokens"][0]["unit"])
        self.assertEqual(facts.get_benchmark_facts("ZeroBench(sub)")["task_count"]["value"], 334)
        self.assertEqual(sub["task_count"]["value"], 334)
        self.assertEqual(sub["task_count"]["unit"], "subquestions")
        self.assertIsNone(main["average_tokens"])
        record = main["reference_average_tokens"][0]
        self.assertTrue(record["as_reference"])
        self.assertIn("not a BHI measurement", record["disclaimer"])
        self.assertIn("estimates", record["note"])
        self.assertEqual(record["source_url"], "https://arxiv.org/html/2502.09696v2")

    def test_tool_configuration_mismatch_suppresses_the_reference(self):
        # A row that names a different tool configuration never shows the
        # no-tool reference run the paper published.
        for name in ("ZeroBench (with tools)",
                     "ZeroBench-main (with tools) (Pass@5) [Vendor report: shared]",
                     "ZeroBench_main (with python) (pass@5) [Vendor report: shared]"):
            with self.subTest(name=name):
                self.assertEqual(facts.get_benchmark_facts(name, model="o1")
                                 ["reference_average_tokens"], [])
        self.assertEqual([r["value"] for r in facts.get_benchmark_facts(
            "ZeroBench (no tools)", model="o1")["reference_average_tokens"]], [7496])

    def test_toolathlon_verified_never_inherits_baseline_count_or_usage(self):
        verified = facts.get_benchmark_facts("Toolathlon Verified")
        baseline = facts.get_benchmark_facts("Toolathlon")
        self.assertEqual(verified["benchmark"]["id"], "toolathlon_verified")
        self.assertIsNone(verified["task_count"])
        self.assertEqual(verified["reference_average_tokens"], [])
        self.assertEqual(baseline["task_count"]["value"], 108)
        self.assertEqual([r["value"] for r in baseline["reference_average_tokens"]],
                         [69376002 / 108])

    def test_toolathlon_is_derived_from_published_totals_and_stays_baseline(self):
        record = facts.get_benchmark_facts("Toolathlon",
                                          model="Gemini 3 Pro Preview")["reference_average_tokens"][0]
        self.assertAlmostEqual(record["value"], 69376002 / 108)
        self.assertEqual(record["derived_from"],
                         {"total_tokens": 69376002, "input_tokens": 68397190,
                          "output_tokens": 978812, "task_count": 108})
        self.assertTrue(record["derived"])
        self.assertEqual(record["value_repr"], "69376002/108")
        self.assertEqual(record["unit"], "total (input + output) tokens per task")
        self.assertIn("NOT Toolathlon Verified", record["scope"])


class DescriptionPolicyTests(unittest.TestCase):
    SENSITIVE = re.compile(
        r"\b(?:cyber\w*|exploit\w*|vulnerab\w*|malware|biolog\w*|bio-\w+|chemistr\w*|"
        r"chemical|proteins?|pathogen\w*|genetic\w*|genomic\w*|DNA|RNA|viruses?|disease\w*)\b", re.I)

    def test_registry_descriptions_are_aggregate_only(self):
        for key, entry in facts._BENCHMARKS.items():
            for field in ("description", "row_qualifier"):
                text = entry.get(field)
                if text:
                    with self.subTest(benchmark=key, field=field):
                        self.assertIsNone(self.SENSITIVE.search(text))

    def test_restrict_fact_masks_leaky_descriptor(self):
        record = {"description": "Aggregate pass rate over software tasks. "
                                 "Covers biology questions and cyber exploitation."}
        facts.restrict_fact(record)
        self.assertEqual(record["description"], "Aggregate pass rate over software tasks.")


class LiveSnapshotTests(unittest.TestCase):
    """Replay the resolver against the published snapshot, if one is present."""

    @classmethod
    def setUpClass(cls):
        cls.snapshot = facts.load_snapshot_names()

    def test_prominent_snapshot_rows_resolve_to_the_right_release(self):
        if not self.snapshot:
            self.skipTest("no published snapshot on this machine")
        names = self.snapshot["names"]
        expected = {
            "SWE-bench Verified [Vendor report: shared]": 500,
            "Terminal-Bench 4.1": 66,
            "Terminal-Bench-AA 4.1": 66,
            "Terminal-Bench 2.0 (Terminus-2) [Vendor report: shared]": 89,
            "ProgramBench (Resolved; mini-SWE-agent)": 200,
            "ProgramBench (Almost; mini-SWE-agent)": 200,
            "DeepSWE 1.1 (Resolved) [Vendor report: shared]": 113,
        }
        for name, value in expected.items():
            with self.subTest(name=name):
                self.assertTrue(facts.in_snapshot(name, names), f"{name} not in snapshot")
                self.assertEqual(count(name), value)

    def test_swe_atlas_rows_resolve_only_by_their_canonical_spellings(self):
        # The live matrix spells this row SWE-Atlas-QnA-AA; the snapshot fixture
        # itself is not relied on for the alias check.
        self.assertEqual(count("SWE-Atlas-QnA-AA"), 124)
        self.assertEqual(count("SWE-Atlas-QnA (AA)"), 124)
        self.assertEqual(count("SWE-Atlas QnA"), 124)

    def test_every_resolved_task_count_in_the_snapshot_is_a_verified_fact(self):
        if not self.snapshot:
            self.skipTest("no published snapshot on this machine")
        allowed = set()
        for spec in facts.FACTS.values():
            if isinstance(spec.get("task_count"), dict):
                allowed.add(spec["task_count"]["value"])
            for sub in (spec.get("subsets") or {}).values():
                if isinstance(sub.get("task_count"), dict):
                    allowed.add(sub["task_count"]["value"])
        from .benchmark_facts_catalog import _key, load_catalog, load_count_review

        for label in self.snapshot['names']:
            result = facts.get_benchmark_facts(label)
            if result['task_count']:
                with self.subTest(label=label):
                    verified = result['task_count']
                    if verified['evidence'] == 'reviewed_exact_scope':
                        spec = load_catalog()[_key(label)]['task_count']
                        self.assertEqual({k: verified[k] for k in spec}, spec)
                    elif verified['evidence'] == 'reviewed_exact_row':
                        spec = load_count_review()[label]
                        self.assertEqual({k: verified[k] for k in spec if k != 'name'},
                                         {k: v for k, v in spec.items() if k != 'name'})
                    else:
                        self.assertIn(verified['value'], allowed)

    def test_live_count_review_requires_scoring_provenance(self):
        from .bhi_service import _facts_with_board

        self.assertIsNone(_facts_with_board('FrontierCode (Diamond)', None)['task_count'])
        result = _facts_with_board('FrontierCode (Diamond)', None, sources={'frontiercode_2_0'})
        self.assertEqual(result['task_count']['value'], 132)
        self.assertEqual(result['task_count']['evidence'], 'reviewed_exact_row')
        self.assertIsNone(_facts_with_board('FrontierCode (Diamond)', None, sources={'frontiercode_1_1'})['task_count'])

    def test_catalog_separates_scoped_counts_from_lookalike_rows(self):
        self.assertEqual(count('SimpleQA (TotalAcc)'), 4326)
        self.assertEqual(count('Simple-QA verified (EM) [Vendor report: sample]'), 1000)
        self.assertEqual(count('FrontierMath Tier 4 (v2)'), 43)
        self.assertEqual(count('FrontierMath Tier 1-3 (v2)'), 295)
        self.assertIsNone(count('FrontierMath Tier 4 (v3)'))
        self.assertIsNone(count('MATH-Vision (mini)'))
        self.assertIsNone(count('NanoGPT'))
        self.assertIsNone(count('BBEH (mini)'))
        self.assertEqual(count('BBEH (EM) (1-shot)'), 4520)
        detail = facts.get_benchmark_facts('RULER 128K')
        self.assertEqual(detail['task_count']['unit'], 'task types')
        self.assertTrue(detail['benchmark']['description_source_url'].startswith('https://'))

    def test_snapshot_audit_never_raises_on_any_label(self):
        if not self.snapshot:
            self.skipTest("no published snapshot on this machine")
        audit = facts.audit_snapshot(self.snapshot["names"])
        self.assertEqual(audit["matched_count"] + audit["unresolved_count"],
                         len(self.snapshot["names"]))
        json.dumps(facts.audit_snapshot(self.snapshot["names"]))


if __name__ == "__main__":
    unittest.main()