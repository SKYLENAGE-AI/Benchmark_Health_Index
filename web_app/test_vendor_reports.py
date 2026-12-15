"""Deterministic regression tests for :mod:`web_app.vendor_reports`.

Run with::

    python -m unittest web_app.test_vendor_reports -v

Every document is an inline HTML/Markdown fixture, ``_fetch_text`` is stubbed and
caches live in ``tempfile.TemporaryDirectory``: no network, no real board cache,
no writes to ``data/input/benchmark_matrix.csv``.

Fixtures use neutral benchmark labels and aggregate scores only -- no task
content, prompts, exploits or benchmark instances appear anywhere here.
"""
from __future__ import annotations

import gzip
import io
import json
import tempfile
import unittest
import urllib.error
from datetime import date
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from web_app import vendor_reports

REPORT = " [Vendor report: "          # mirrors vendor_reports.ROW_MARKER (leading space)
TODAY = date(2026, 3, 1)
MODELS = ["Acme One", "Acme Two"]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def registry(*labels: str, vendor: str = "Acme", release: str = "2026-01-02") -> dict:
    """``source["models"]``: casefolded displayed label -> canonical metadata."""
    return {label.casefold(): {"name": label, "vendor": vendor, "date": release} for label in labels}


def source(source_id: str = "acme", *, url: str = "https://reports.example/acme",
           fmt: str = "markdown", models: dict | None = None, **extra) -> dict:
    record = {"id": source_id, "vendor": extra.pop("vendor", "Acme Labs"), "url": url,
              "format": fmt, "models": dict(models or {})}
    record.update(extra)
    return record


def md(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def html_table(header: list[str], *rows: list[str]) -> str:
    head = "<tr>" + "".join(f"<th>{cell}</th>" for cell in header) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table>{head}{body}</table>"


def frame(rows: dict, models: list[str] = MODELS, *, benchmark_date: str = "") -> pd.DataFrame:
    """Matrix skeleton; ``rows`` maps row name -> {model: raw cell}."""
    data = [{"Benchmark": name, **{col: "" for col in models},
             "GitHub": "", "benchmark_date": benchmark_date, "Category": ""} for name in rows]
    for record in data:
        record.update(rows[record["Benchmark"]])
    return pd.DataFrame(data, columns=["Benchmark", *models, "GitHub", "benchmark_date", "Category"])


def base_frame() -> pd.DataFrame:
    """A small matrix in the real layout (model columns before metadata columns)."""
    return frame({"ToolBench": {"Acme One": "0.50"}, "Vendor": {"Acme One": "Acme"},
                  "Release Date": {"Acme One": "2026-01-02"}}, ["Acme One"])


def observation(label: str = "ToolBench", model_name: str = "Acme One", score: float = 72.0,
                source_id: str = "acme", report_row: bool = False, **extra) -> dict:
    """One record shaped exactly like ``parse_report`` output."""
    record = {
        "benchmark": label if report_row else f"{label}{REPORT}{source_id}]",
        "raw_benchmark": label.split(REPORT)[0] if report_row else label,
        "model": model_name, "raw_model": model_name,
        "vendor": extra.pop("vendor", "Acme"),
        "release_date": extra.pop("release_date", "2026-01-02"),
        "score": score, "raw_score": extra.pop("raw_score", f"{score:g}%"),
        "source_id": source_id, "publisher": extra.pop("publisher", "Acme Labs"),
        "source_url": f"https://reports.example/{source_id}",
        "locator": extra.pop("locator", "table=1;row=2;column=2"),
    }
    record.update(extra)
    return record


def shared_row(label: str = "ToolBench") -> str:
    """The row key a reviewed ``benchmark_aliases`` entry produces."""
    return f"{label}{REPORT}shared]"


def cell(df: pd.DataFrame, benchmark: str, column: str) -> str:
    match = df.index[df["Benchmark"] == benchmark]
    assert len(match) == 1, f"expected one {benchmark!r} row, got {len(match)}"
    return df.at[match[0], column]


def report_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["Benchmark"].map(vendor_reports.is_report_row)]

class temp_cache:
    """Throw-away cache path (never the packaged board cache)."""

    def __enter__(self) -> Path:
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "vendor_report_cache.json"
        return self.path

    def __exit__(self, *exc_info) -> None:
        self._dir.cleanup()


class RowMarkerTests(unittest.TestCase):
    def test_row_marker_and_record_contract(self):
        report = md("| Eval | Acme One |", "|---|---|", "| ToolBench | 72% |")
        [record] = vendor_reports.parse_report(
            report, source(models=registry("Acme One"), benchmark_headers=("Eval",)))

        self.assertEqual(record["benchmark"], f"ToolBench{REPORT}acme]")
        self.assertTrue(vendor_reports.is_report_row(record["benchmark"]))
        self.assertEqual(record["raw_benchmark"], "ToolBench")   # marker never leaks
        self.assertEqual((record["model"], record["vendor"], record["release_date"]),
                         ("Acme One", "Acme", "2026-01-02"))
        self.assertEqual((record["score"], record["raw_score"]), (72.0, "72%"))
        self.assertEqual((record["source_id"], record["source_url"]),
                         ("acme", "https://reports.example/acme"))
        self.assertRegex(record["locator"], r"^table=\d+;row=\d+;column=\d+$")

    def test_marker_detection_requires_the_exact_trailer(self):
        self.assertTrue(vendor_reports.is_report_row(f"ToolBench{REPORT}acme]"))
        for name in ("ToolBench [Vendor report: acme", "ToolBench [Vendor report: acme] x",
                     "ToolBench [Vendor report]", "ToolBench"):
            self.assertFalse(vendor_reports.is_report_row(name), name)

    def test_alias_marks_the_row_shared_but_keeps_source_provenance(self):
        report = md("| Eval | Acme One |", "|---|---|", "| ToolBench v2 | 72% |")
        [record] = vendor_reports.parse_report(report, source(
            models=registry("Acme One"), benchmark_headers=("Eval",),
            benchmark_aliases={"ToolBench v2": "ToolBench"}))

        self.assertEqual(record["benchmark"], shared_row())
        self.assertEqual(record["raw_benchmark"], "ToolBench v2")
        self.assertEqual((record["source_id"], record["source_url"]),
                         ("acme", "https://reports.example/acme"))

    def test_default_keys_isolate_each_source(self):
        """Without an alias the same label from two publishers cannot pool."""
        report = md("| Eval | Acme One |", "|---|---|", "| ToolBench | 72% |")
        keys = [vendor_reports.parse_report(report, source(sid, models=registry("Acme One"),
                                                           benchmark_headers=("Eval",)))[0]["benchmark"]
                for sid in ("acme", "zeta")]
        self.assertEqual(keys, [f"ToolBench{REPORT}acme]", f"ToolBench{REPORT}zeta]"])

class AstraScoreAndCostTests(unittest.TestCase):
    source = source('latest_openai_introducing-gpt-6-3-astra', fmt='html', dynamic=True,
                    vendor='OpenAI', url='https://openai.com/index/introducing-gpt-6-3-astra/')

    def test_score_and_cost_do_not_change_units_or_provenance(self):
        table = html_table(
            ['Benchmark', 'GPT-6.3 Astra', 'Claude Fable 5.2'],
            ['Terminal-Bench 4.1<br><small>Agentic coding</small>', '<strong>67.3%</strong><br><em>$4.40</em>', '65.8% $49.98'],
            ['AA Intelligence Index v5.0.2<br><small>General capabilities</small>', '64.0 $6.13', '64.8 $26.54'],
            ['Terminal-Bench-Science 0.1<br><small>Scientific research</small>', '78.9% $10.28', '74.6% —'],
            ['Julius DeepFinance<br><small>Deal analysis</small>', '$5.99', '—'],
            ['Vals Index v2.3<br><small>Professional work</small>', '71.7 $15.94', '70.4% $17.93 90%'],
        ).replace('<table>', '<table id="benchmark-scores">', 1)
        records = vendor_reports.parse_report(table, self.source)
        self.assertEqual(len(records), 6)
        terminal, _, index, _, _, missing_cost = records
        self.assertTrue(terminal['benchmark'].startswith('Terminal-Bench 4.1 [Vendor report:'))
        self.assertEqual((terminal['score'], terminal['score_unit'], terminal['raw_score'], terminal['locator']),
                         (67.3, 'percent', '67.3% $4.40', 'table=1;row=2;column=2'))
        self.assertEqual((index['score'], index['score_unit']), (64.0, 'unbounded_index'))
        self.assertEqual(missing_cost['score'], 74.6)
        matrix, _ = vendor_reports.merge_into_matrix(
            frame({'Vendor': {}, 'Release Date': {}}, models=['gpt-6.3-astra']), records, strict_protocols=True)
        values = {name.split(' (no limited)')[0].split(REPORT)[0]: score
                  for name, score in zip(matrix['Benchmark'], matrix['gpt-6.3-astra']) if score}
        self.assertEqual(values, {'Terminal-Bench 4.1': '0.673', 'AA Intelligence Index v5.0.2': '64',
                                  'Terminal-Bench-Science 0.1': '0.789'})
        self.assertEqual(vendor_reports.parse_report(table, dict(self.source, url='https://openai.com/index/other/')), [])
        self.assertEqual(vendor_reports.parse_report(table.replace('benchmark-scores', 'other'), self.source), [])

    def test_recent_main_impact_credits_astra_not_comparison_models(self):
        from scripts.primary_report_impact_preview import primary_scores
        from scripts.recent_report_impact_preview import recent

        spec = self.source
        models = ('GPT-6.3 Astra', 'gpt-6.3-astra', 'Claude Fable 5.2')
        row = 'Terminal-Bench 4.1'
        evidence = {'sources': [spec], 'rows': {row: [
            {'source_id': spec['id'], 'source_url': spec['url'], 'locator': 'table=1;row=2;column=2',
             'status': 'accepted', 'matrix_model': m, 'publisher': 'OpenAI',
             'vendor': 'Claude' if m.startswith('Claude') else 'OpenAI'} for m in models
        ]}}
        origins = primary_scores(evidence, {(row, m) for m in models})
        self.assertEqual([r['matrix_model'] for r in origins], list(models[:2]))
        rss = ('<rss><channel><item><link>' + spec['url'] + '</link>'
               '<pubDate>Fri, 11 Dec 2026 18:00:00 +0000</pubDate></item></channel></rss>')
        with patch('scripts.recent_report_impact_preview._fetch_text', return_value=rss):
            selected, audit = recent(origins, '2026-12-12')
        self.assertEqual(len(selected), 2)
        self.assertEqual(audit['window_reports'], 1)
        self.assertTrue(all(r['report_date'] == '2026-12-11' for r in selected))


class DeepSeek1214Tests(unittest.TestCase):
    spec = source('latest_hf_deepseek-ai_deepseek-v4.1-flash-1214', vendor='DeepSeek', dynamic=True,
                  url='https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/README.md')
    card = md(
        '| Benchmark | DS-V4.1-Flash-1214 | DS-V4.1-Flash-1017 | Minimax M4 | Kimi K3.1 Pro | GPT 6.2 Sol | Claude Opus 5.5 |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
        '| Terminal-Bench 4.1 | 61.1 | 39.2 | 56.6 | 68.2 | 61.5 | 66.4 |',
        '| Terminal-Bench Science 0.1 | 46.5 | 11.3 | 42.9 | 38.1 | 67.1 | 63.3 |',
        '| SWE-sweep | 13.1 | 4.9 | 3.9 | 2.9 | 11.6 | 10.1 |',
        '| OSWorld V2.1 | 83.3<sup>*</sup> | 74.9<sup>*</sup> | 80.0 | 79.6 | 75.5<sup>*</sup> | 87.2<sup>*</sup> |',
        '| THU-ResearchMath | 65.7 | 42.7 | 44.3 | 53.9 | 86.2 | 81.3 |', '',
        'On OSWorld V2.1, scores marked with <sup>*</sup> are evaluated on the official offline subset '
        '(82 tasks without internet access) to prevent models from retrieving answers online; '
        'unmarked scores are cited from their respective official reports.')

    def test_report_matrix_and_primary_model(self):
        from scripts.primary_report_impact_preview import primary_scores
        from . import benchmark_family_coverage, benchmark_facts, benchmark_links, score_provenance

        records = vendor_reports.parse_report(self.card, self.spec)
        self.assertEqual(len(records), 30)
        self.assertEqual(len({r['locator'] for r in records}), 30)
        model = 'deepseek-v4.1-flash-1214'  # already present from LiveBench
        suffix = f"{REPORT}{self.spec['id']}]"
        old = 'OSWorld 2.1' + suffix
        matrix, summary = vendor_reports.merge_into_matrix(
            frame({'Vendor': {}, 'Release Date': {}, old: {model: '0.833'}}, models=[model]),
            records, strict_protocols=True)
        self.assertNotIn(old, matrix.Benchmark.values)
        self.assertNotIn('DS-V4.1-Flash-1214', matrix.columns)
        self.assertEqual(cell(matrix, 'SWE-sweep' + suffix, model), '0.131')
        math = 'THU-ResearchMath' + suffix
        self.assertEqual(cell(matrix, math, model), '0.657')
        self.assertEqual(cell(matrix, math, 'Category'), 'Math & Formal Reasoning')
        self.assertEqual(benchmark_links.benchmark_visibility(math), 'private')
        self.assertEqual(benchmark_facts.get_benchmark_facts(math)['task_count']['value'], 65)
        evidence = {'sources': [self.spec], 'rows': summary['evidence']}
        _, ledger = score_provenance.build_score_provenance(matrix, evidence)
        observed = benchmark_family_coverage.report_cells(ledger)
        self.assertEqual(len(observed), 30)
        own = primary_scores(evidence, observed)
        self.assertEqual(len(own), 5)
        self.assertEqual({r['matrix_model'] for r in own}, {model})
        self.assertEqual({r['raw_model'] for r in own}, {'DS-V4.1-Flash-1214'})
        self.assertEqual({r['model'] for r in records if r['release_date'] == '2026-12-14'}, {'DeepSeek-V4.1-Flash-1214'})

    def test_osworld_footnotes_follow_cells_not_column_positions(self):
        from . import benchmark_facts, benchmark_groups

        # Permute both the model labels and their values, not the footnote.
        card = self.card.replace('DS-V4.1-Flash-1017 | Minimax M4', 'Minimax M4 | DS-V4.1-Flash-1017')
        card = card.replace('74.9<sup>*</sup> | 80.0', '80.0 | 74.9<sup>*</sup>')
        records = vendor_reports.parse_report(card, self.spec)
        _, summary = vendor_reports.merge_into_matrix(base_frame(), records, strict_protocols=True)
        rows = {k: v for k, v in summary['evidence'].items() if benchmark_groups.family_key(k) == 'osworld 2.1'}
        self.assertEqual(sorted(map(len, rows.values())), [1, 1, 4])
        offline = next(k for k in rows if 'Offline subset' in k)
        self.assertEqual(benchmark_facts.get_benchmark_facts(offline)['task_count']['value'], 82)
        self.assertEqual({r['raw_model'] for r in rows[offline]},
                         {'DS-V4.1-Flash-1214', 'DS-V4.1-Flash-1017', 'GPT 6.2 Sol', 'Claude Opus 5.5'})
        ds = next(r for r in rows[offline] if '1214' in r['raw_model'])
        self.assertEqual((ds['raw_score'], ds['value_written'], ds['locator']),
                         ('83.3<sup>*</sup>', '0.833', 'table=1;row=5;column=2'))
        self.assertEqual({r['raw_model'] for k in rows if 'Cited from' in k for r in rows[k]},
                         {'Minimax M4', 'Kimi K3.1 Pro'})
        for name in rows.keys() - {offline}:
            self.assertIsNone(benchmark_facts.get_benchmark_facts(name)['task_count'])

    def test_no_cross_report_inference(self):
        other = dict(self.spec, url=self.spec['url'].replace('1214', '1017'))
        records = vendor_reports.parse_report(self.card, other)
        self.assertEqual(len(records), 18)
        self.assertFalse(any(r['condition'] or r['release_date'] for r in records))
        self.assertNotIn('THU-ResearchMath', {r['raw_benchmark'] for r in records})

    def test_changed_card_uses_only_footnote_aware_cache(self):
        with temp_cache() as path:
            legacy = {'url': self.spec['url'], 'observed_at': '2026-12-15',
                      'observations': [observation('OSWorld 2.1')]}
            vendor_reports.write_json(path, {'version': vendor_reports.CACHE_VERSION,
                                             'reports': {self.spec['id']: legacy}})
            records, _ = vendor_reports.collect_reports((self.spec,), path, online=False)
            self.assertEqual(records, [])
            with patch.object(vendor_reports, '_fetch_text', return_value=self.card):
                fresh, [status] = vendor_reports.collect_reports((self.spec,), path)
                self.assertEqual((status['status'], len(fresh)), ('online', 30))
            for broken in (self.card.replace('82 tasks', '99 tasks'), self.card.replace('<sup>*</sup>', ''),
                           self.card.replace('13.1', '131'), self.card.replace('83.3<sup>*</sup>', '83.3†')):
                with patch.object(vendor_reports, '_fetch_text', return_value=broken):
                    fallback, [status] = vendor_reports.collect_reports((self.spec,), path)
                self.assertEqual((status['status'], len(fallback)), ('cached', 30))
                self.assertEqual(sum('Offline subset' in r['condition'] for r in fallback), 4)


class UnknownLabelTests(unittest.TestCase):
    def _scores(self, *rows: list[str], models: dict | None = None) -> dict:
        report = html_table(["Eval", "Acme One", "Acme Two"], *rows)
        records = vendor_reports.parse_report(
            report, source(fmt="html", models=models or registry(*MODELS)))
        return {(r["raw_benchmark"], r["model"]): r["score"] for r in records}

    def test_only_exact_casefolded_labels_resolve(self):
        scores = self._scores(["ToolBench", "72%", "68%"],
                              models=registry("Acme One"))        # Acme Two unregistered
        self.assertEqual(scores, {("ToolBench", "Acme One"): 72.0})
        # near-misses never resolve to a registered name
        self.assertEqual(self._scores(["ToolBench", "72%", "68%"],
                                      models={"acme 1": {"name": "Acme 1", "vendor": "Acme"}}), {})

    def test_dash_cells_are_missing_not_zero(self):
        scores = self._scores(["ToolBench", "72%", "—"], ["Other Bench", "–", "-"])
        self.assertEqual(scores, {("ToolBench", "Acme One"): 72.0})

    def test_non_benchmark_rows_are_skipped(self):
        scores = self._scores(["Benchmark", "Score", "x"], ["Average", "70%", "x"],
                              ["Vendor", "Acme", "x"], ["Release Date", "2026-01-02", "x"],
                              ["ToolBench", "72%", "68%"])
        self.assertEqual({label for label, _ in scores}, {"ToolBench"})

    def test_table_without_a_configured_model_yields_nothing(self):
        report = html_table(["Eval", "Other Model"], ["ToolBench", "72%"])
        self.assertEqual(vendor_reports.parse_report(report, source(fmt="html", models=registry("Acme One"))), [])

class PercentVersusFractionTests(unittest.TestCase):
    def _scores(self, *rows: list[str], **extra) -> dict:
        report = html_table(["Eval", "Acme One"], *rows)
        records = vendor_reports.parse_report(
            report, source(fmt="html", models=registry("Acme One"), **extra))
        return {r["raw_benchmark"]: r["score"] for r in records}

    def test_percent_and_fraction_interpretations(self):
        scores = self._scores(["Bare", "72"], ["Ratio", "0.72"], ["BareBig", "72"],
                              ["Signed", "72%"], ["TooBig", "150%"], ["RatioBig", "72"],
                              bare_percent=("Bare", "BareBig", "TooBig"), fractions=("Ratio", "Signed", "RatioBig"))
        self.assertEqual(scores, {"Bare": 72.0, "Ratio": 72.0, "BareBig": 72.0, "Signed": 72.0})

    def test_bare_number_requires_opt_in(self):
        self.assertEqual(self._scores(["ToolBench", "72"]), {})

    def test_scaled_metrics_are_not_coerced_to_percent(self):
        """Elo / raw index values carry no 0-100 bound and are dropped."""
        scores = self._scores(["ArenaBench", "1,747.8 Elo"], ["SQA", "58.9 Index score"],
                              ["ToolBench", "72%"], bare_percent=("ArenaBench", "SQA"))
        self.assertEqual(scores, {"ToolBench": 72.0})

    def test_boundaries_are_inclusive(self):
        scores = self._scores(["Low", "0%"], ["High", "100%"])
        self.assertEqual(scores, {"Low": 0.0, "High": 100.0})

    def test_footnote_markers_do_not_block_a_rate(self):
        self.assertEqual(self._scores(["ToolBench", "72%*"], ["Other", "65%†"], ["Third", "17%†‡"]),
                         {"ToolBench": 72.0, "Other": 65.0, "Third": 17.0})

    def test_unicode_superscript_suffix_is_not_guessed_in_markdown(self):
        """Current behaviour: an unrecognised suffix skips the cell (see <sup> below)."""
        self.assertEqual(self._scores(["ToolBench", "72%¹"]), {})

    def test_qualifiers_after_the_rate_are_rejected(self):
        """``with tools`` / ``partial`` are a different condition, not the same number."""
        scores = self._scores(["A", "67.7%with tools"], ["B", "81.8%partial"], ["C", "72%"])
        self.assertEqual(scores, {"C": 72.0})

    def test_explicit_conditions_and_row_notes_are_not_merged(self):
        report = ('<table><tr><th>Benchmark</th><th>Notes</th><th>Acme One</th></tr>'
                  '<tr><td rowspan="2">Long Bench</td><td>128k</td><td>72%no tools</td></tr>'
                  '<tr><td>1M</td><td>65%with tools</td></tr></table>')
        records = vendor_reports.parse_report(report, source(
            fmt="html", models=registry("Acme One"), context_columns=("Notes",),
            score_qualifiers=("no tools", "with tools"), benchmark_labels={"Long Bench": "LB"},
        ))
        self.assertEqual([(r["benchmark"].split(" [Vendor report:")[0], r["raw_score"]) for r in records],
                         [("LB (128k; no tools)", "72%no tools"), ("LB (1M; with tools)", "65%with tools")])

    def test_kimi_style_superscript_model_header_is_opt_in(self):
        report = ('<table><tr><th>Benchmark</th><th><sup>Acme One<br><sup>(max)</sup></sup></th></tr>'
                  '<tr><td>ToolBench</td><td>72%<sup>1</sup></td></tr></table>')
        specs = source(fmt="html", models=registry("Acme One (max)"), keep_header_sup=True)
        self.assertEqual([(r["raw_model"], r["score"]) for r in vendor_reports.parse_report(report, specs)],
                         [("Acme One (max)", 72)])
        self.assertEqual(vendor_reports.parse_report(report, dict(specs, keep_header_sup=False)), [])

    def test_html_superscript_element_is_stripped(self):
        report = html_table(["Eval", "Acme One"], ["ToolBench<sup>1</sup>", "72%<sup>1</sup>"])
        scores = {r["raw_benchmark"]: r["score"] for r in vendor_reports.parse_report(
            report, source(fmt="html", models=registry("Acme One")))}
        self.assertEqual(scores, {"ToolBench": 72.0})

class AmbiguityTests(unittest.TestCase):
    ROWS_LAYOUT = md("| Eval | Acme One | Acme Two |", "|---|---|---|",
                     "| ToolBench | 72% | 68% |", "| Other Bench | 55% | — |")
    COLS_LAYOUT = md("| Model | ToolBench | Other Bench |", "|---|---|---|",
                     "| Acme One | 72% | 55% |", "| Acme Two | 68% | — |")

    def test_benchmarks_as_rows(self):
        records = vendor_reports.parse_report(
            self.ROWS_LAYOUT, source(models=registry(*MODELS), benchmark_headers=("Eval",)))
        self.assertEqual([(r["raw_benchmark"], r["model"], r["score"]) for r in records],
                         [("ToolBench", "Acme One", 72.0), ("ToolBench", "Acme Two", 68.0),
                          ("Other Bench", "Acme One", 55.0)])

    def test_models_as_rows(self):
        records = vendor_reports.parse_report(self.COLS_LAYOUT, source(models=registry(*MODELS)))
        self.assertEqual([(r["raw_benchmark"], r["model"], r["score"]) for r in records],
                         [("ToolBench", "Acme One", 72.0), ("Other Bench", "Acme One", 55.0),
                          ("ToolBench", "Acme Two", 68.0)])

    def test_both_layouts_agree_on_the_same_figures(self):
        key = lambda r: (r["raw_benchmark"], r["model"], r["score"])  # noqa: E731
        from_rows = vendor_reports.parse_report(
            self.ROWS_LAYOUT, source(models=registry(*MODELS), benchmark_headers=("Eval",)))
        from_cols = vendor_reports.parse_report(self.COLS_LAYOUT, source(models=registry(*MODELS)))
        self.assertEqual(sorted(map(key, from_rows)), sorted(map(key, from_cols)))

    def test_each_cell_is_reported_exactly_once(self):
        records = vendor_reports.parse_report(
            self.ROWS_LAYOUT, source(models=registry(*MODELS), benchmark_headers=("Eval",)))
        keys = [(r["benchmark"], r["model"]) for r in records]
        self.assertEqual(len(keys), len(set(keys)))

    def test_model_columns_never_become_benchmarks(self):
        records = vendor_reports.parse_report(
            self.ROWS_LAYOUT, source(models=registry(*MODELS), benchmark_headers=("Eval",)))
        self.assertFalse({"Acme One", "Acme Two"} & {r["raw_benchmark"] for r in records})

    def test_header_row_is_found_below_a_title_row(self):
        report = md("| Benchmark comparison | |", "|---|---|", "| Eval | Acme One |", "| ToolBench | 72% |")
        records = vendor_reports.parse_report(
            report, source(models=registry("Acme One"), benchmark_headers=("Eval",)))
        self.assertEqual([(r["raw_benchmark"], r["score"]) for r in records], [("ToolBench", 72.0)])

    def test_duplicate_rows_stay_distinct_cells(self):
        report = md("| Eval | Acme One |", "|---|---|", "| ToolBench | 72% |", "| ToolBench | 74% |")
        records = vendor_reports.parse_report(
            report, source(models=registry("Acme One"), benchmark_headers=("Eval",)))
        self.assertEqual([r["score"] for r in records], [72.0, 74.0])
        self.assertEqual(len({r["locator"] for r in records}), 2)

    def test_fenced_code_tables_are_not_reports(self):
        report = md("```", "| Eval | Acme One |", "|---|---|", "| ToolBench | 99% |", "```",
                    "| Eval | Acme One |", "|---|---|", "| ToolBench | 72% |")
        records = vendor_reports.parse_report(
            report, source(models=registry("Acme One"), benchmark_headers=("Eval",)))
        self.assertEqual([r["score"] for r in records], [72.0])

    def test_tables_allow_list_selects_numbered_tables(self):
        document = (html_table(["Eval", "Acme One"], ["ToolBench", "72%"])
                    + html_table(["Eval", "Acme One"], ["Other Bench", "99%"]))
        records = vendor_reports.parse_report(
            document, source(fmt="html", models=registry("Acme One"), tables=[1]))
        self.assertEqual([r["raw_benchmark"] for r in records], ["ToolBench"])

    def test_benchmarks_allowlist_keeps_only_named_labels(self):
        report = html_table(["Eval", "Acme One"], ["ToolBench", "72%"], ["Other Bench", "55%"])
        specs = source(fmt="html", models=registry("Acme One"), benchmarks=("ToolBench",))

        records = vendor_reports.parse_report(report, specs)
        self.assertEqual([r["raw_benchmark"] for r in records], ["ToolBench"])
        # absent allowlist keeps every recognised label
        self.assertEqual({r["raw_benchmark"] for r in vendor_reports.parse_report(
            report, source(fmt="html", models=registry("Acme One")))}, {"ToolBench", "Other Bench"})

    def test_default_model_handles_a_label_plus_score_table(self):
        report = md("| Benchmark | Score |", "|---|---|", "| ToolBench | 72% |", "| Other Bench | 55% |")
        records = vendor_reports.parse_report(
            report, source(models=registry(*MODELS), default_model="Acme One"))
        self.assertEqual([(r["raw_benchmark"], r["model"], r["score"]) for r in records],
                         [("ToolBench", "Acme One", 72.0), ("Other Bench", "Acme One", 55.0)])

    def test_score_labeled_column_yields_nothing(self):
        """Quirk: a ``Score`` column is neither a dimension nor a model column."""
        report = md("| Model | Score |", "|---|---|", "| Acme One | 72% |")
        self.assertEqual(vendor_reports.parse_report(report, source(models=registry("Acme One"))), [])

ONLINE_REPORT = html_table(["Eval", "Acme One"], ["ToolBench", "72%"])


class CollectReportsTests(unittest.TestCase):
    def test_gzip_report_body_without_content_encoding(self):
        response = io.BytesIO(gzip.compress(ONLINE_REPORT.encode()))
        response.headers = Message()
        with patch.object(vendor_reports.urllib.request, 'urlopen', return_value=response):
            self.assertEqual(vendor_reports._fetch_text('https://reports.example/acme', 1), ONLINE_REPORT)

    def _collect(self, fetcher, *, cache: Path | None = None, sources=None):
        original = vendor_reports._fetch_text
        vendor_reports._fetch_text = fetcher
        try:
            return vendor_reports.collect_reports(
                sources or (source(models=registry("Acme One")),), cache_path=cache, timeout=1.0)
        finally:
            vendor_reports._fetch_text = original

    @staticmethod
    def _ok(url, timeout):
        return ONLINE_REPORT

    @staticmethod
    def _boom(url, timeout):
        raise OSError("network unreachable")

    def test_online_status_and_observations(self):
        observations, results = self._collect(self._ok)

        self.assertEqual([r["status"] for r in results], ["online"])
        self.assertTrue({"id", "status", "url", "error", "latency_ms", "records", "stats"} <= set(results[0]))
        self.assertEqual((results[0]["id"], results[0]["records"], results[0]["error"]), ("acme", 1, None))
        self.assertEqual([(o["score"], o["source_status"]) for o in observations], [(72.0, "online")])

    def test_offline_without_cache(self):
        observations, results = self._collect(self._boom)
        self.assertEqual([r["status"] for r in results], ["offline"])
        self.assertIn("OSError", results[0]["error"])
        self.assertEqual(observations, [])

    def test_offline_falls_back_to_last_good_cache(self):
        with temp_cache() as cache:
            self._collect(self._ok, cache=cache)
            observations, results = self._collect(self._boom, cache=cache)

        self.assertEqual([r["status"] for r in results], ["cached"])
        self.assertEqual([(o["score"], o["source_status"]) for o in observations], [(72.0, "cached")])

    def test_empty_or_unrecognised_result_keeps_the_last_good_cache(self):
        for payload in ("<html><body>no table</body></html>",
                        "<table><tr><th>Raw data</th></tr><tr><td>nothing</td></tr></table>"):
            with self.subTest(payload=payload), temp_cache() as cache:
                self._collect(self._ok, cache=cache)
                before = cache.read_text(encoding="utf-8")
                observations, results = self._collect(lambda url, timeout: payload, cache=cache)

                self.assertEqual([r["status"] for r in results], ["cached"])
                self.assertEqual([o["score"] for o in observations], [72.0])
                self.assertEqual(cache.read_text(encoding="utf-8"), before)

    def test_sources_fail_independently(self):
        def fetcher(url, timeout):
            if url.endswith("/broken"):
                raise urllib.error.URLError("timed out")
            return ONLINE_REPORT

        sources = (source("good", models=registry("Acme One")),
                   source("broken", url="https://reports.example/broken", models=registry("Acme One")))
        with temp_cache() as cache:
            observations, results = self._collect(fetcher, cache=cache, sources=sources)

        self.assertEqual({r["id"]: r["status"] for r in results}, {"good": "online", "broken": "offline"})
        self.assertEqual({(o["source_id"], o["score"]) for o in observations}, {("good", 72.0)})

    def test_cache_is_keyed_by_url(self):
        with temp_cache() as cache:
            self._collect(self._ok, cache=cache)
            moved = (source(url="https://reports.example/moved", models=registry("Acme One")),)
            observations, results = self._collect(self._boom, cache=cache, sources=moved)

        self.assertEqual([r["status"] for r in results], ["offline"])
        self.assertEqual(observations, [])

    def test_cache_is_written_only_for_online_results(self):
        with temp_cache() as cache:
            self._collect(self._boom, cache=cache)
            self.assertFalse(cache.exists())
            self._collect(self._ok, cache=cache)
            payload = json.loads(cache.read_text(encoding="utf-8"))

        self.assertEqual(payload["reports"]["acme"]["observations"][0]["score"], 72.0)

    def test_corrupt_cache_is_ignored(self):
        with temp_cache() as cache:
            cache.write_text("{not json", encoding="utf-8")
            observations, results = self._collect(self._boom, cache=cache)
        self.assertEqual(([r["status"] for r in results], observations), (["offline"], []))

class MergeIntoMatrixTests(unittest.TestCase):
    KEY = shared_row()

    def _merged(self, observations, frame=None):
        return vendor_reports.merge_into_matrix(frame if frame is not None else base_frame(),
                                                observations, today=TODAY)

    def test_report_row_is_isolated_and_fractional(self):
        merged, summary = self._merged([observation()])

        self.assertEqual(cell(merged, "ToolBench", "Acme One"), "0.50")   # historical row intact
        self.assertEqual(cell(merged, self.KEY, "Acme One"), "0.72")      # isolated fractional string
        self.assertEqual((summary["created_rows"], summary["cells_written"]), ([self.KEY], 1))

    def test_new_model_column_carries_metadata(self):
        merged, summary = self._merged([observation(model_name="Acme Two", score=80.0)])

        self.assertEqual(summary["new_model_columns"], ["Acme Two"])
        self.assertEqual((cell(merged, "Vendor", "Acme Two"), cell(merged, "Release Date", "Acme Two")),
                         ("Acme", "2026-01-02"))
        self.assertEqual(cell(merged, self.KEY, "Acme Two"), "0.8")
        self.assertLess(list(merged.columns).index("Acme Two"), list(merged.columns).index("GitHub"))

    def test_no_synthetic_cells(self):
        merged, _ = self._merged([observation()])
        self.assertEqual(sorted(merged["Benchmark"]), sorted(["ToolBench", "Vendor", "Release Date", self.KEY]))
        self.assertEqual(cell(merged, "ToolBench", "Acme One"), "0.50")   # never back-filled
        self.assertNotIn("Acme Two", merged.columns)                      # no invented model column

    def test_conflicting_scores_are_evidence_not_a_pick(self):
        merged, summary = self._merged(
            [observation(score=72.0), observation(score=81.0, locator="table=2;row=1;column=3")])

        self.assertEqual((summary["conflicts"], summary["cells_written"]), (1, 0))
        self.assertNotIn(self.KEY, set(merged["Benchmark"]))
        entries = summary["evidence"][self.KEY]
        self.assertEqual({e["status"] for e in entries}, {"conflict"})
        self.assertEqual(sorted(e["score"] for e in entries), [72.0, 81.0])

    def test_duplicate_scores_are_idempotent(self):
        once, _ = self._merged([observation()])
        twice, summary = self._merged(
            [observation(), observation(locator="table=2;row=1;column=3")], frame=once)

        self.assertEqual((summary["conflicts"], summary["cells_written"]), (0, 0))
        self.assertEqual((summary["created_rows"], summary["new_model_columns"]), ([], []))
        self.assertEqual(len(report_rows(twice)), 1)
        self.assertEqual(twice.to_dict("records"), once.to_dict("records"))

    def test_merge_is_order_independent(self):
        observations = [observation(), observation(model_name="Acme Two", score=68.0)]
        forward, _ = self._merged(observations)
        backward, _ = self._merged(list(reversed(observations)))
        self.assertEqual(forward.to_dict("records"), backward.to_dict("records"))

    def test_same_benchmark_combines_models_across_publishers(self):
        merged, summary = self._merged([
            observation(source_id="acme"),
            observation(source_id="zeta", model_name="Acme Two", score=74.0, publisher="Zeta"),
            observation(source_id="zeta", publisher="Zeta"),
        ])
        self.assertEqual(list(report_rows(merged)["Benchmark"]), [self.KEY])
        self.assertEqual(summary["observed_cells"], 2)
        self.assertEqual({r["source_id"] for r in summary["evidence"][self.KEY]}, {"acme", "zeta"})
        self.assertEqual([cell(merged, self.KEY, model) for model in MODELS], ["0.72", "0.74"])

    def test_merge_normalizes_spelling_but_not_versions_or_protocol(self):
        labels = ["Terminal Bench 2.1", "Terminal-Bench v2.1", "Terminal-Bench 2.0",
                  "Terminal-Bench 2.1 (custom harness)", "GPQA-Diamond", "GPQA Diamond",
                  "Humanity’s Last Exam (with tools)", "Humanity's Last Exam (no tools)"]
        obs = [observation(label, source_id=f"s{i}") for i, label in enumerate(labels)]
        merged, summary = self._merged(obs)
        names = list(report_rows(merged)["Benchmark"])
        self.assertEqual(len(names), 6)
        terminal = f"Terminal-Bench 2.1{REPORT}shared]"
        self.assertEqual(len(summary["evidence"][terminal]), 2)
        self.assertIn(f"Terminal-Bench 2.0{REPORT}shared]", names)
        self.assertIn(f"Terminal-Bench 2.1 (custom harness){REPORT}shared]", names)

    def test_common_report_condition_spellings_normalize_without_losing_context(self):
        equivalent = (
            ("HLE w/o tools", "Humanity's Last Exam (no tools)"),
            ("Visual chart recognitionChartography (w/tools)", "Chartography (with tools)"),
            ("Agentic codingFrontierSWE v2", "FrontierSWE 2"),
            ("DeepSWE (v1.1)", "DeepSWE 1.1"),
            ("Terminal-Bench 2.0 (Terminus-2 harness)", "Terminal-Bench 2.0 (Terminus-2)"),
            ("Terminal-Bench 3.0 (Pass@1)", "Terminal-Bench 3.0"),
            ("FrontierCode 1.1 Main (score)", "FrontierCode v1.1 (Main)"),
            ("AutomationBench Public", "AutomationBench (Public)"),
            ("SWE Pro (Resolved)", "SWE-bench Pro"),
            ("DeepSearchQA (f1-score)", "DeepSearchQA (F1)"),
        )
        for first, second in equivalent:
            with self.subTest(first=first, second=second):
                self.assertEqual(vendor_reports._benchmark_identity(first)[0], vendor_reports._benchmark_identity(second)[0])
        distinct = (("HLE-Full", "HLE"), ("HLE no tools", "HLE w/tools"),
                    ("SWE-bench Verified", "SWE-bench Pro"), ("DeepSWE 1.1", "DeepSWE"),
                    ("Terminal-Bench 4.1 (Cheating adjusted accuracy)", "Terminal-Bench 4.1"),
                    ("FrontierCode 1.1 (Extended)", "FrontierCode 1.1 (Main)"),
                    ("DeepSearchQA (F1)", "DeepSearchQA (accuracy)"))
        for first, second in distinct:
            with self.subTest(first=first, second=second):
                self.assertNotEqual(vendor_reports._benchmark_identity(first)[0], vendor_reports._benchmark_identity(second)[0])

    def test_daily_ranking_prefers_real_scores_without_mutating_raw_matrix(self):
        observations = [observation(), observation("OfficialBench")]
        raw, _ = self._merged(observations, frame=frame({"ToolBench": {"Acme One": "0.50"},
                                                        "OfficialBench": {"Acme One": "42"}}, ["Acme One"]))
        ranked, aliases = vendor_reports.ranking_view(raw, {"OfficialBench"})
        self.assertEqual(aliases, {"ToolBench": self.KEY, shared_row("OfficialBench"): "OfficialBench"})
        self.assertEqual(set(ranked['Benchmark']), {self.KEY, "OfficialBench"})
        self.assertEqual(cell(ranked, self.KEY, "Acme One"), "0.72")
        self.assertEqual(cell(ranked, "OfficialBench", "Acme One"), "42")
        self.assertEqual(len(raw), len(ranked) + 2)

    def test_efforts_share_benchmark_and_base_model_without_picking_best_score(self):
        merged, summary = self._merged([
            observation("ToolBench (effort: Low)", score=95),
            observation("ToolBench (effort: High)", score=80),
            observation("ToolBench", model_name="Acme One (max)", score=71),
            observation("ToolBench", model_name="Acme Two (xhigh)", score=62),
        ])
        self.assertEqual(report_rows(merged)["Benchmark"].tolist(), [self.KEY])
        self.assertEqual([cell(merged, self.KEY, m) for m in MODELS], ["0.71", "0.62"])
        self.assertEqual({(r["effort"], r["status"]) for r in summary["evidence"][self.KEY]},
                         {("low", "alternate_effort"), ("high", "alternate_effort"), ("max", "accepted"), ("xhigh", "accepted")})

    def test_conflicting_top_effort_does_not_fall_back_to_lower_effort(self):
        merged, summary = self._merged([
            observation("ToolBench (effort: Max)", score=76),
            observation("ToolBench", model_name="Acme One (max)", score=80),
            observation("ToolBench (effort: High)", score=72),
        ])
        self.assertTrue(report_rows(merged).empty)
        self.assertEqual(summary["conflicts"], 1)
        self.assertEqual([r["status"] for r in summary["evidence"][self.KEY]].count("conflict"), 2)

    def test_model_product_tiers_and_protocol_are_not_stripped(self):
        self.assertEqual(vendor_reports._model_effort("DeepSeek-V4-Pro-Non-Think")[:2], ("DeepSeek-V4-Pro", "nonthink"))
        self.assertEqual(vendor_reports._model_effort("Qwen3.8-Max")[:2], ("Qwen3.8-Max", ""))
        key = vendor_reports._benchmark_identity
        self.assertEqual(key("ToolBench 2.0 (with tools) (effort: Max)")[0], key("ToolBench 2.0 (with tools)")[0])
        self.assertNotEqual(key("ToolBench 2.0 (with tools) (effort: Max)")[0], key("ToolBench 2.0 (no tools)")[0])

    def test_aliased_row_pools_and_conflicts_across_sources(self):
        merged, summary = self._merged(
            [observation(shared_row(), score=72.0, source_id="acme", report_row=True),
             observation(shared_row(), score=88.0, source_id="zeta", report_row=True)])

        self.assertEqual((summary["conflicts"], summary["cells_written"]), (1, 0))
        self.assertEqual({e["source_id"] for e in summary["evidence"][shared_row()]}, {"acme", "zeta"})
        self.assertNotIn(shared_row(), set(merged["Benchmark"]))

    def test_evidence_points_at_the_source_cell(self):
        _, summary = self._merged([observation()])
        [entry] = summary["evidence"][self.KEY]

        self.assertEqual(entry["status"], "accepted")
        self.assertEqual((entry["source_id"], entry["source_url"], entry["locator"]),
                         ("acme", "https://reports.example/acme", "table=1;row=2;column=2"))
        self.assertEqual(entry["matrix_model"], "Acme One")

    def test_summary_exposes_the_documented_keys(self):
        _, summary = self._merged([observation()])
        self.assertTrue({"created_rows", "new_model_columns", "cells_written", "conflicts", "evidence"}
                        <= set(summary))
        self.assertIsInstance(summary["created_rows"], list)
        self.assertIsInstance(summary["new_model_columns"], list)
        self.assertIsInstance(summary["cells_written"], int)
        self.assertIsInstance(summary["conflicts"], int)
        self.assertIsInstance(summary["evidence"], dict)

    def test_created_row_is_stamped_with_today(self):
        merged, _ = self._merged([observation()])
        self.assertEqual(cell(merged, self.KEY, "benchmark_date"), TODAY.isoformat())

    def test_zero_observations_are_authoritative(self):
        """Rows are rebuilt per merge; the scraper must skip the merge when all sources are offline."""
        first, _ = self._merged([observation()])
        self.assertEqual(len(report_rows(first)), 1)
        second, summary = self._merged([], frame=first)

        self.assertTrue(report_rows(second).empty)
        self.assertEqual((summary["cells_written"], summary["conflicts"]), (0, 0))
        self.assertEqual(cell(second, "ToolBench", "Acme One"), "0.50")   # non-report rows preserved

    def test_metadata_rows_are_never_written_by_a_report(self):
        """A model label equal to a metadata column/row cannot hijack it."""
        merged, summary = self._merged([observation(model_name="Vendor", score=99.0)])

        self.assertEqual((summary["new_model_columns"], summary["cells_written"]), ([], 0))
        self.assertEqual(list(merged.columns), list(base_frame().columns))
        self.assertEqual(cell(merged, "Vendor", "Acme One"), "Acme")
        self.assertEqual(cell(merged, "Release Date", "Acme One"), "2026-01-02")

    def test_out_of_range_or_unmarked_observations_are_ignored(self):
        merged, summary = self._merged(
            [observation(score=120.0), observation(score=-1.0, locator="t=0"),
             dict(observation(score=50.0), benchmark="NoMarker")])

        self.assertEqual(summary["created_rows"], [])
        self.assertTrue(report_rows(merged).empty)

class PipelineTests(unittest.TestCase):
    def test_parse_collect_merge_round_trip(self):
        document = html_table(["Eval", "Acme One", "Acme Two"],
                             ["ToolBench", "72%", "68%"], ["Other Bench", "55%", "—"])
        specs = (source(fmt="html", models=registry(*MODELS)),)
        original = vendor_reports._fetch_text
        try:
            with temp_cache() as cache:
                vendor_reports._fetch_text = lambda url, timeout: document
                online, results = vendor_reports.collect_reports(specs, cache_path=cache, timeout=1.0)
                vendor_reports._fetch_text = lambda url, timeout: (_ for _ in ()).throw(OSError("down"))
                cached, cached_results = vendor_reports.collect_reports(specs, cache_path=cache, timeout=1.0)
        finally:
            vendor_reports._fetch_text = original

        self.assertEqual([r["status"] for r in results], ["online"])
        self.assertEqual([r["status"] for r in cached_results], ["cached"])
        self.assertEqual([o["score"] for o in online], [o["score"] for o in cached])

        merged, summary = vendor_reports.merge_into_matrix(
            frame({"ToolBench": {}, "Other Bench": {}}, ["Acme One"]), cached, today=TODAY)

        self.assertEqual(sorted(summary["created_rows"]),
                         sorted([shared_row(), shared_row("Other Bench")]))
        self.assertEqual((summary["new_model_columns"], summary["conflicts"]), (["Acme Two"], 0))
        self.assertEqual(cell(merged, shared_row(), "Acme One"), "0.72")
        self.assertEqual(cell(merged, shared_row("Other Bench"), "Acme Two"), "")  # dash = missing

        again, second = vendor_reports.merge_into_matrix(merged, cached, today=TODAY)
        self.assertEqual(again.to_dict("records"), merged.to_dict("records"))
        self.assertEqual((second["cells_written"], second["conflicts"]), (0, 0))


class RegistrySmokeTests(unittest.TestCase):
    def test_default_registry_entries_are_well_formed(self):
        try:
            from web_app.vendor_report_sources import REPORT_SOURCES
        except ImportError:                                       # pragma: no cover - optional
            self.skipTest("web_app.vendor_report_sources is not available")

        for entry in REPORT_SOURCES:
            with self.subTest(source=entry.get("id")):
                self.assertTrue({"id", "vendor", "url", "models"} <= set(entry))
                self.assertTrue(entry["url"].startswith("https://"))
                for key, value in entry["models"].items():
                    self.assertEqual(key, key.casefold())
                    self.assertTrue({"name", "vendor"} <= set(value))


if __name__ == "__main__":
    unittest.main(verbosity=2)