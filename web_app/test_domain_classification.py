"""Domain classification contract for the BHI benchmark taxonomy.

The audit of the published leaderboard found two systematic defects in the old
``infer_category`` implementation (a lower-cased substring scan):

* the provenance suffix ``[Vendor report: shared]`` contains ``repo``, so all
  333 vendor-reported names were classified "Coding & Software Eng" (333 of the
  504 published ranked names, i.e. every vendor row);
* the same substring scan matched ``claw``-style fragments (``law`` inside
  ``ClawEval``), ``sec`` inside ``events`` and ``od`` almost anywhere, and the
  category listed first always won, so ``mini-SWE-agent`` re-labelled a
  benchmark as Agent.

The replacement resolves, most reliable evidence first:

1. the LiveBench task family encoded after the first ``;`` in the label;
2. token-boundary keyword rules, with the Coding block evaluated last;
3. known benchmark identities (codenamed or multi-word suites);
4. ``Uncategorized`` ("未分类 / Unknown") when nothing is decisive.

These tests pin that contract, the identity of measurement qualifiers, the
representative taxonomy decisions, and the audit-driven distribution of the
real published snapshot.  They never re-run scoring or touch the API.

Run with::

    python -m unittest web_app.test_domain_classification -v
"""

from __future__ import annotations

import collections
import unittest
from pathlib import Path

from . import catalog, scraper

SNAPSHOT_ROOT = scraper.SNAPSHOT_ROOT
UNCATEGORIZED = catalog.UNCATEGORIZED_CATEGORY
CODING = "Coding & Software Eng"


def _read_csv_column(path: Path, column: str) -> list[str]:
    """Read one CSV column without pulling pandas into the unit under test."""
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return [row[column] for row in csv.DictReader(handle) if row.get(column)]


def _published_names() -> tuple[list[str], list[str]]:
    daily = SNAPSHOT_ROOT / "latest_daily"
    ranked = _read_csv_column(daily / "final_bhi_rankings.csv", "Benchmark")
    universe = list(dict.fromkeys(
        ranked + _read_csv_column(daily / "benchmark_inclusion_report.csv", "Benchmark")))
    return ranked, universe


class VendorSuffixTests(unittest.TestCase):
    """Provenance suffixes must never influence the domain label."""

    def test_vendor_suffix_does_not_imply_coding(self):
        for name in (
            "Humanity's Last Exam [Vendor report: shared]",
            "GPQA Diamond [Vendor report: shared]",
            "GSM8K (EM) [Vendor report: shared]",
            "Tau2-bench-Retail [Vendor report: shared]",
            "MMMU [Vendor report: shared]",
            "MRCR-v2 1M [Vendor report: shared]",
            "HealthBench [Vendor report: shared]",
        ):
            with self.subTest(name=name):
                self.assertNotEqual(catalog.infer_category(name), CODING)

    def test_suffix_is_stripped_from_the_normalised_label(self):
        for name in (
            "GPQA Diamond [Vendor report: shared]",
            "Tau2-bench (Retail) [Vendor report: shared]",
            "Terminal-Bench 4.0 [Vendor report: shared]",
        ):
            with self.subTest(name=name):
                normalized = catalog.normalize_benchmark_label(name)
                self.assertNotIn("vendor", normalized)
                self.assertNotIn("shared", normalized)

    def test_metric_and_scorer_qualifiers_are_stripped(self):
        cases = {
            "GSM8K (8-shot, CoT)": "gsm8k",
            "SWE-bench Verified (Single attempt)": "swe bench verified",
            "MATH (EM) (4-shot)": "math",
            "MMMU-Pro (with python)": "mmmu pro",
            "BabyVision (with tools) (Pass@1)": "babyvision",
            "Humanity's Last Exam (no tools)": "humanitys last exam",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(catalog.normalize_benchmark_label(name), expected)

    def test_qualifiers_that_name_the_benchmark_are_kept(self):
        # ``(Telecom)``/``(Retail)`` identify the tau2 domain; dropping it would
        # lose the only evidence that the label is agentic.
        self.assertEqual(catalog.infer_category("Tau2-bench-Telecom"), "Agent & Tool Use")
        self.assertEqual(catalog.infer_category("MMMU-Pro (Diamond)"), "Multimodal & Vision")


class NoSubstringFalsePositiveTests(unittest.TestCase):
    """Keywords must match whole tokens, not fragments inside longer words."""

    def test_law_fragment_does_not_capture_claw_suites(self):
        self.assertEqual(catalog.infer_category("Claw-Eval"), "Agent & Tool Use")
        self.assertEqual(catalog.infer_category("Claw Eval (pass^3)"), "Agent & Tool Use")
        self.assertNotEqual(catalog.infer_category("QwenClawBench"), "Domain & Vertical")

    def test_sec_fragment_does_not_capture_events(self):
        self.assertNotEqual(
            catalog.infer_category(
                "LiveBench (livebench-1.0-2026-06-25; Data Analysis; "
                "task score 0-100 (consecutive_events))"),
            "Domain & Vertical")

    def test_generic_english_words_do_not_imply_multimodal(self):
        for name in (
            "SWE-bench Verified",
            "Terminal-Bench-Science 0.1",
            "Aider Polyglot",
            "AIME 2025",
            "Prospective Benchmark",
        ):
            with self.subTest(name=name):
                self.assertNotEqual(catalog.infer_category(name), "Multimodal & Vision")

    def test_agent_token_inside_scorer_does_not_hijack_the_row(self):
        # ``mini-SWE-agent`` names the harness, not the capability measured.
        self.assertEqual(catalog.infer_category("ProgramBench (Almost; mini-SWE-agent)"), CODING)

    def test_bare_agent_word_is_not_enough(self):
        # A generic English "agent" without a suite/benchmark marker carries no
        # usable domain evidence and must stay unclassified.
        self.assertEqual(catalog.infer_category("Random Complex Tasks"), UNCATEGORIZED)

    def test_repo_token_inside_provenance_is_not_coding(self):
        self.assertEqual(
            catalog.infer_category("Tau1-bench-Airline"), "Agent & Tool Use")


class PriorityOrderTests(unittest.TestCase):
    """Evidence strength decides compound labels, not catalogue order."""

    def test_livebench_task_family_wins(self):
        cases = {
            "LiveBench (livebench-1.0-2026-06-25; Mathematics; task score 0-100 (olympiad))":
                "Math & Formal Reasoning",
            "LiveBench (livebench-1.0-2026-06-25; Coding; task score 0-100 (code_completion))":
                CODING,
            "LiveBench (livebench-1.0-2026-06-25; IF; task score 0-100 (simplify))":
                "General & Instruction",
            "LiveBench (livebench-2.0-20261106; Browser; mean task score 0-100 (browser))":
                "Agent & Tool Use",
            "LiveBench (livebench-2.0-20261106; Design; mean task score 0-100 (design))":
                "Multimodal & Vision",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(catalog.infer_category(name), expected)

    def test_explicit_domain_token_beats_compound_family_name(self):
        self.assertEqual(
            catalog.infer_category("Terminal-Bench-Science 0.1 [Vendor report: shared]"),
            "Science & Knowledge")
        self.assertEqual(catalog.infer_category("Terminal-Bench 4.1"), CODING)
        self.assertEqual(catalog.infer_category("TerminalQA"), CODING)
        self.assertEqual(
            catalog.infer_category("Harvey's Legal Agent Benchmark"), "Domain & Vertical")
        self.assertEqual(
            catalog.infer_category("Legal Agent Benchmark"), "Domain & Vertical")

    def test_suite_prefix_beats_math_word_in_the_paper_title(self):
        # ``PaperBench: AIME 2026 replication`` measures research reproduction.
        self.assertEqual(
            catalog.infer_category("PaperBench: AIME 2026 replication"), "Domain & Vertical")
        self.assertEqual(catalog.infer_category("MathArena Apex"), "Math & Formal Reasoning")

    def test_coding_is_not_the_global_default(self):
        # Before the fix this returned "Coding & Software Eng" via ``repo``.
        self.assertEqual(catalog.infer_category("NanoGPT"), "Science & Knowledge")
        self.assertEqual(catalog.infer_category("RoboDojo Sim"), "Agent & Tool Use")


class UncategorizedFallbackTests(unittest.TestCase):
    """No evidence yields the explicit Unknown bucket, never a content category."""

    def test_empty_and_garbage_inputs(self):
        for name in ("", "   ", None, "[Vendor report: shared]", "(Pass@1)"):
            with self.subTest(name=repr(name)):
                self.assertEqual(catalog.infer_category(name), UNCATEGORIZED)

    def test_unresolvable_codenames(self):
        for name in ("Unspecified Suite X", "Unknown Codename", "Custom Rare Bench"):
            with self.subTest(name=name):
                self.assertEqual(catalog.infer_category(name), UNCATEGORIZED)

    def test_deepfinance_uses_reviewed_finance_category(self):
        for name in ('Julius DeepFinance', 'Julius DeepFinance [Vendor report: openai_astra]'):
            self.assertEqual(catalog.infer_category(name), 'Domain & Vertical')
        self.assertEqual(catalog.infer_category('Unrelated DeepFinance'), UNCATEGORIZED)

    def test_unknown_bucket_is_a_real_taxonomy_member(self):
        self.assertIn(UNCATEGORIZED, catalog.CATEGORY_ORDER)
        self.assertIn(UNCATEGORIZED, catalog.CATEGORY_DESCRIPTIONS)
        self.assertIn(UNCATEGORIZED, catalog.CATEGORY_LABELS)
        self.assertEqual(catalog.CATEGORY_LABELS[UNCATEGORIZED], "未分类 / Unknown")
        self.assertEqual(len(catalog.CATEGORY_ORDER), len(set(catalog.CATEGORY_ORDER)))

    def test_category_label_helper(self):
        self.assertEqual(catalog.category_label(CODING), CODING)
        self.assertEqual(catalog.category_label("not-a-category"), "not-a-category")


class RepresentativeTaxonomyTests(unittest.TestCase):
    """A frozen table of real published names and their audited category."""

    CASES = {
        "SWE-bench Verified [Vendor report: shared]": CODING,
        "SWE-bench Verified official harness submission (percent resolved, report-best run per model)": CODING,
        "DeepSWE 1.1 [Vendor report: shared]": CODING,
        "Aider Polyglot": CODING,
        "LiveCodeBench v6 [Vendor report: shared]": CODING,
        "HumanEval+": CODING,
        "MBPP+": CODING,
        "SpreadSheetBench": CODING,
        "Codeforces-Rating(no limited)": CODING,
        "Multi-SWE-Bench": CODING,
        "NL2Repo-Bench [Vendor report: shared]": CODING,
        "SciCode [Vendor report: shared]": CODING,
        "CyberGym [Vendor report: shared]": CODING,
        "CWE-Bench v2 [Vendor report: shared]": CODING,
        "Capture-the-Flag Challenges [Vendor report: shared]": CODING,
        "CursorBench 4.0 [Vendor report: shared]": CODING,
        "MultiPL-E": CODING,
        "OJBench": CODING,
        "AIME 2025": "Math & Formal Reasoning",
        "AIME25 [Vendor report: shared]": "Math & Formal Reasoning",
        "HMMT Feb. 2026 [Vendor report: shared]": "Math & Formal Reasoning",
        "FrontierMath Tier 4 (v2) [Vendor report: shared]": "Math & Formal Reasoning",
        "Beyond AIME": "Math & Formal Reasoning",
        "MiniF2F pass@1 [Vendor report: shared]": "Math & Formal Reasoning",
        "ARC-AGI-3 (Standard)": "Math & Formal Reasoning",
        "GSM8K (EM) [Vendor report: shared]": "Math & Formal Reasoning",
        "MGSM (EM) (8-shot) [Vendor report: shared]": "Math & Formal Reasoning",
        "ZebraLogic": "Math & Formal Reasoning",
        "GPQA Diamond [Vendor report: shared]": "Science & Knowledge",
        "Humanity's Last Exam [Vendor report: shared]": "Science & Knowledge",
        "HLE-Diamond [Vendor report: shared]": "Science & Knowledge",
        "MMLU-Pro (EM) (5-shot) [Vendor report: shared]": "Science & Knowledge",
        "SimpleQA-Verified": "Science & Knowledge",
        "BigBench Hard (0-shot, CoT) [Vendor report: shared]": "Science & Knowledge",
        "ARC Challenge (10-shot) [Vendor report: shared]": "Science & Knowledge",
        "HellaSwag (EM) [Vendor report: shared]": "Science & Knowledge",
        "Tau2-bench-Retail": "Agent & Tool Use",
        "τ2-bench (Retail) [Vendor report: shared]": "Agent & Tool Use",
        "τ³-Banking [Vendor report: shared]": "Agent & Tool Use",
        "Toolathlon Verified [Vendor report: shared]": "Agent & Tool Use",
        "OSWorld 2.1 [Vendor report: shared]": "Agent & Tool Use",
        "BFCL v4 (Overall; FC)": "Agent & Tool Use",
        "MCP Atlas [Vendor report: shared]": "Agent & Tool Use",
        "BrowseComp [Vendor report: shared]": "Agent & Tool Use",
        "Vending-Bench 2(no limited)": "Agent & Tool Use",
        "GAIA(text only)": "Agent & Tool Use",
        "Seal-0": "Agent & Tool Use",
        "Remote Labor Index (RLI) [Vendor report: shared]": "Agent & Tool Use",
        "MMMU-Pro (with python) [Vendor report: shared]": "Multimodal & Vision",
        "MathVista [Vendor report: shared]": "Multimodal & Vision",
        "CharXiv (RQ) [Vendor report: shared]": "Multimodal & Vision",
        "DocVQA [Vendor report: shared]": "Multimodal & Vision",
        "Video-MME (w. sub) [Vendor report: shared]": "Multimodal & Vision",
        "ZeroBench_main (with python) (pass@5) [Vendor report: shared]": "Multimodal & Vision",
        "OCRBench_v2_EN": "Multimodal & Vision",
        "Chartography (with tools) [Vendor report: shared]": "Multimodal & Vision",
        "ODInW13 [Vendor report: shared]": "Multimodal & Vision",
        "SimpleVQA": "Multimodal & Vision",
        "MRCR-v2 1M": "Long-Context & Graph",
        "Graphwalks parents>128k": "Long-Context & Graph",
        "RULER 128K [Vendor report: shared]": "Long-Context & Graph",
        "AA-LCR [Vendor report: shared]": "Long-Context & Graph",
        "LongBench-V2 (EM) [Vendor report: shared]": "Long-Context & Graph",
        "HealthBench Hard": "Domain & Vertical",
        "GDPval-AA Elo(no limited)": "Domain & Vertical",
        "Big Law Bench": "Domain & Vertical",
        "C-Eval (EM) [Vendor report: shared]": "Domain & Vertical",
        "CMMLU": "Domain & Vertical",
        "WMT24++ (en-\\>xx) [Vendor report: shared]": "Domain & Vertical",
        "Creative Writing v3(no limited)": "Domain & Vertical",
        "Vals Finance Agent v2 [Vendor report: shared]": "Domain & Vertical",
        # Qwen professional/industrial work suite (qwen.ai/blog?id=qwen4-max).
        "Work360": "Domain & Vertical",
        "Work360 [Vendor report: shared]": "Domain & Vertical",
        "Work360 (Work360 overall aggregate (publisher report))": "Domain & Vertical",
        "IFEval": "General & Instruction",
        "IFBench [Vendor report: shared]": "General & Instruction",
        "Arena-Hard-V2 (Average) [Vendor report: shared]": "General & Instruction",
        "MultiChallenge": "General & Instruction",
        "LMArena(no limited)": "General & Instruction",
        "INCLUDE": "General & Instruction",
        "NanoGPT [Vendor report: shared]": "Science & Knowledge",
        "MLS-Bench-Lite [Vendor report: moonshot_kimi_k3_card]": "Science & Knowledge",
        "RSI Index [Vendor report: openai_gpt_5_6]": "Science & Knowledge",
        "Blueprint-Bench 2 (Similarity score)": "Multimodal & Vision",
        "Internal Design Tasks": "Domain & Vertical",
        "Internal Database Migration Tasks": "Coding & Software Eng",
        "SaaS-Bench": "Agent & Tool Use",
        "AGI-Eval": "General & Instruction",
        "NOVA-63": "Science & Knowledge",
        "SysBench": "General & Instruction",
    }

    def test_frozen_table(self):
        mismatches = {
            name: (expected, catalog.infer_category(name))
            for name, expected in self.CASES.items()
            if catalog.infer_category(name) != expected
        }
        self.assertEqual(mismatches, {})

    def test_every_result_is_a_known_category(self):
        for name in self.CASES:
            with self.subTest(name=name):
                self.assertIn(catalog.infer_category(name), catalog.CATEGORY_ORDER)


class PublishedSnapshotDistributionTests(unittest.TestCase):
    """Audit guard: the vendor suffix must not dominate the published ranking."""

    @classmethod
    def setUpClass(cls):
        cls.ranked, cls.universe = _published_names()

    def test_ranked_distribution_is_plausible(self):
        counts = collections.Counter(catalog.infer_category(n) for n in self.ranked)
        total = sum(counts.values())
        self.assertEqual(total, len(self.ranked))
        # The pre-fix distribution put 331/504 (65.7%) of ranked names in Coding.
        coding_share = counts[CODING] / total
        self.assertLess(coding_share, 0.30, counts)
        # Known disciplines stay represented; Unknown is a fallback, not a quota.
        for category in (c for c in catalog.CATEGORY_ORDER if c != UNCATEGORIZED):
            with self.subTest(category=category):
                self.assertGreater(counts[category], 0)
        self.assertLessEqual(counts[UNCATEGORIZED] / total, 0.10, counts)
        # No single category may swallow the catalogue.
        self.assertLess(max(counts.values()) / total, 0.30, counts)

    # Benchmarks whose own name is a software-engineering suite; they are Coding
    # by definition, and a coding-labelled suite measuring a security capability
    # (``CyberGym``, ``CWE-bench``, capture-the-flag) stays Coding too.
    CODING_SUITE_MARKERS = (
        "swe", "code", "coding", "humaneval", "mbpp", "bigcodebench", "ojbench",
        "scicode", "codeforces", "nl2repo", "spreadsheetbench", "terminal",
        "programbench", "cursorbench", "posttrainbench", "frontiercode",
        "kernelgen", "sec-bench", "cwe-bench", "cybergym", "exploitgym",
        "capture-the-flag", "aider", "qoderbench", "database migration", "qwenwebbench",
    )

    def test_vendor_reported_rows_are_not_forced_into_coding(self):
        vendor = [n for n in self.universe if "vendor report" in n.lower()]
        self.assertGreater(len(vendor), 300)
        coding = [n for n in vendor if catalog.infer_category(n) == CODING]
        # Pre-fix: 333/333 vendor rows (100%) were Coding because of ``repo``.
        self.assertLess(len(coding) / len(vendor), 0.25)
        unexplained = [
            name for name in coding
            if not any(marker in name.lower() for marker in self.CODING_SUITE_MARKERS)
        ]
        self.assertEqual(unexplained, [])

    def test_label_variants_agree(self):
        # ``Foo``, ``Foo (EM)`` and ``Foo [Vendor report: shared]`` are the same
        # benchmark and must not land in different categories.
        variant_checks = {
            "BBH": ("BBH", "BBH (EM) [Vendor report: shared]", "BBH (EM) (3-shot) [Vendor report: shared]"),
            "C-Eval": ("C-Eval", "C-Eval (EM) [Vendor report: shared]",
                       "C-Eval (EM) (5-shot) [Vendor report: shared]"),
            "UniversalGPQA": ("GPQA", "GPQA Diamond (Pass@1) [Vendor report: shared]"),
            "SuperGPQA": ("SuperGPQA", "SuperGPQA (EM) [Vendor report: shared]"),
            "Drop": ("DROP", "DROP (F1) [Vendor report: shared]"),
            "HellaSwag": ("HellaSwag", "HellaSwag (EM) [Vendor report: shared]"),
            "WinoGrande": ("WinoGrande", "WinoGrande (EM) [Vendor report: shared]"),
            "MMLU": ("MMLU", "MMLU (EM) [Vendor report: shared]"),
        }
        for label, variants in variant_checks.items():
            with self.subTest(benchmark=label):
                categories = {catalog.infer_category(name) for name in variants}
                self.assertEqual(len(categories), 1, (variants, categories))

    def test_classification_is_pure_and_repeatable(self):
        sample = self.universe[:200]
        first = [catalog.infer_category(name) for name in sample]
        second = [catalog.infer_category(name) for name in sample]
        self.assertEqual(first, second)


class TaxonomyIntegrityTests(unittest.TestCase):
    """The rule tables stay internally consistent."""

    def test_keyword_table_covers_every_category(self):
        covered = {category for category, _rules in catalog.CATEGORY_KEYWORDS}
        self.assertEqual(covered, set(catalog.CATEGORY_ORDER) - {UNCATEGORIZED})

    def test_identity_targets_are_valid_categories(self):
        for name, category in catalog.CATEGORY_IDENTITY.items():
            with self.subTest(name=name):
                self.assertIn(category, catalog.CATEGORY_ORDER)
                self.assertNotEqual(category, UNCATEGORIZED)

    def test_every_ruleentry_is_wellformed(self):
        for category, rules in catalog.CATEGORY_KEYWORDS:
            for rule in rules:
                with self.subTest(category=category, rule=str(rule)[:40]):
                    self.assertTrue(rule.get("tokens") or rule.get("regex"))
                    for token in rule.get("tokens", ()):
                        self.assertEqual(token, token.lower())
                    for token in rule.get("label", ()):
                        self.assertEqual(token, token.lower())

    def test_livebench_task_map_targets_are_valid(self):
        for task, category in catalog._LIVEBENCH_TASK_CATEGORY.items():
            with self.subTest(task=task):
                self.assertEqual(task, task.lower())
                self.assertIn(category, catalog.CATEGORY_ORDER)

    def test_descriptions_cover_every_category(self):
        self.assertEqual(set(catalog.CATEGORY_DESCRIPTIONS), set(catalog.CATEGORY_ORDER))

    def test_taxonomy_version_is_declared(self):
        self.assertIsInstance(catalog.CATEGORY_TAXONOMY_VERSION, str)
        self.assertTrue(catalog.CATEGORY_TAXONOMY_VERSION)


if __name__ == "__main__":
    unittest.main()