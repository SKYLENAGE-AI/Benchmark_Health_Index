"""Collect observed aggregate benchmark scores from first-party reports/model cards.

A publication is a source, not a benchmark identity. Compatible report rows
are pooled across publications, separately from the historical/demo matrix.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import io
import json
import re
import time
import urllib.request
from collections import defaultdict
from functools import lru_cache
from datetime import date, datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from . import catalog

SOURCE_ID = "vendor_reports"
ROW_MARKER = " [Vendor report: "
EVIDENCE_FILE = "vendor_report_evidence.json"
DEFAULT_TIMEOUT = 7.0
MAX_BYTES = 12 * 1024 * 1024
CACHE_VERSION = 1
_HEADERS = {"", "benchmark", "benchmarks", "benchmark / metric", "dataset", "evaluation", "eval", "metric", "task"}
_MODEL_HEADERS = {"", "model", "models", "model name"}
_SCORE_HEADERS = {"score", "score (%)", "accuracy", "accuracy (%)", "result", "%"}
_SKIP_LABELS = {"", "–", "—", "-", "vendor", "release date", "model", "models", "metric", "benchmark", "average", "overall", "avg", "parameters", "context length", "tokens", "date"}
_RATE = re.compile(r"(\d+(?:\.\d+)?|\.\d+)\s*(%)?(?:\s*[*†‡]+)?\Z")
_DS_1214_CARD = 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/README.md'
_DS_1214_PARSER = 'ds-1214-osworld-v1'
_DS_1214_OFFLINE = 'Offline subset; 82 tasks'
_DS_1214_NOTE = re.compile(
    r'On OSWorld V2\.1, scores marked with (?:<sup>\s*\*\s*</sup>|\*) are evaluated on the official '
    r'offline subset \(82 tasks without internet access\)[^.;]*; unmarked scores are cited from their '
    r'respective official reports\.', re.I)
_DS_1214_OS_SCORE = re.compile(r'(\d+(?:\.\d+)?\s*%?)\s*(<sup>\s*\*\s*</sup>|\*)?', re.I)
_ASTRA_63_PATH = '/index/introducing-gpt-6-3-astra'
_SCORE_WITH_COST = re.compile(r'(\d+(?:\.\d+)?\s*%?)\s+(?:\$\d+(?:\.\d{2})?|[–—-])')
# The subtitles describe task domains, not changes in evaluation protocol.
_ASTRA_63_INDEX = 'AA Intelligence Index v5.0.2 General capabilities'
_ASTRA_63_ROWS = {
    'Vals Index v2.3 Professional work': 'Vals Index v2.3',
    _ASTRA_63_INDEX: 'AA Intelligence Index v5.0.2',
    'Terminal-Bench 4.1 Agentic coding': 'Terminal-Bench 4.1',
    'FrontierCode-AA 2.0 Agentic coding': 'FrontierCode-AA 2.0',
    'Vals Code Migration v1.1 Agentic coding': 'Vals Code Migration v1.1',
    'Terminal-Bench-Science 0.1 Scientific research': 'Terminal-Bench-Science 0.1',
    'Harvey Legal Agent Benchmark-AA v1.1 Multi-step legal tasks': 'Harvey Legal Agent Benchmark-AA v1.1',
    'Julius DeepFinance Deal analysis': 'Julius DeepFinance',
    'Data Science (internal) Business data analysis': 'Data Science (internal)',
}
_MODEL_FAMILIES = (
    (r"GPT|o[134]", "OpenAI"), (r"Claude|Opus|Sonnet|Haiku|Fable|Mythos", "Anthropic"),
    (r"Gemini|Gemma", "Google"), (r"Qwen", "Alibaba"), (r"Kimi|K[123]\b", "Moonshot"),
    (r"GLM", "Zhipu"), (r"DeepSeek|DS.V", "DeepSeek"), (r"MiniMax", "MiniMax"),
    (r"Mistral|Devstral", "Mistral"), (r"Llama", "Meta"), (r"Phi", "Microsoft"),
    (r"(?:NVIDIA.)?Nemotron", "NVIDIA"),
)
_MODEL_LABEL = re.compile(r"[\w .()+,/'\-–‑]{2,100}\Z")
_NOT_METRIC = re.compile(r"(?:\b(?:token count|parameters?|cost|pricing|training time|emissions?|latency|throughput|speed)\b|#\s*params|\b(?:time|model)\s*size\b)", re.I)
_ELO = re.compile(r"\s+\(elo\)\s*$", re.I)
_AMBIGUOUS_SCALE = re.compile(r"\b(?:elo|rating|index)\b", re.I)
# Use naked numbers only for known percentage-like metrics or familiar bounded suites.
_BARE_BENCHMARK = re.compile(
    r"\b(?:pass@\d+|resolved|accuracy|exact match|ACC|EM|F1(?:-score)?)\b|"
    r"^(?:AIME|HMMT|GPQA|MMLU|MMMLU|MMMU|HLE|Humanity.s Last Exam|SWE[- ]Bench|DeepSWE|"
    r"SWE[- ]Marathon|Terminal[- ]Bench|FrontierSWE|LiveCodeBench|HumanEval|MBPP|GSM8K|"
    r"BrowseComp|Toolathlon|MCP[- ]?Atlas|OSWorld|ARC[- ]AGI|AutomationBench|Simple[- ]?QA|"
    r"MathVista|MathVision|ChartQA|DocVQA|SciCode|ProgramBench|Agents. Last Exam|"
    r"MCPMark|DeepSearchQA|APEX[- ]Agents|Chartography|WideSearch)(?:\b|(?=\d))", re.I)


def _dynamic_model(label: str) -> dict | None:
    if not _MODEL_LABEL.fullmatch(label) or not re.search(r"\d", label) or _NOT_METRIC.search(label):
        return None
    label = label.replace("‑", "-").replace("–", "-")
    for pattern, vendor in _MODEL_FAMILIES:
        if not re.match(rf"(?:{pattern})(?=[\s\d-]|$)", label, re.I):
            continue
        if vendor == "Anthropic" and not label.casefold().startswith("claude"):
            label = f"Claude {label}"
        return {"name": label, "vendor": vendor, "date": ""}
    return None


def _label(text: str) -> str:
    return " ".join(text.split())


def _key(text: str) -> str:
    return _label(text).casefold()


def is_report_row(name: str) -> bool:
    return ROW_MARKER in name and name.endswith("]")


_SHARED_SCOPE = f"{ROW_MARKER}shared]"
_DASHES = str.maketrans("‐‑‒–—−’", "------'")
_EFFORT = r"non[- ]think(?:ing)?|none|minimal|low|medium|high|x[- ]?high|extra[- ]high|max(?:imum)?|adaptive|thinking"
_EFFORT_ORDER = {"nonthink": 0, "nonthinking": 0, "none": 0, "minimal": 1, "low": 2,
                 "medium": 3, "high": 4, "xhigh": 5, "extrahigh": 5, "max": 6, "maximum": 6}
_ROW_EFFORT = re.compile(rf"\(\s*(?:(?:reasoning\s+)?effort\s*:\s*({_EFFORT})|({_EFFORT})\s+effort)\s*\)", re.I)
_MODEL_EFFORT = re.compile(rf"(?:\s+Thinking)?\s*\(\s*(?:thinking\s+)?({_EFFORT})(?:\s+effort)?(,\s*w/\s*fallback)?\s*\)\s*$", re.I)
_DEEPSEEK_EFFORT = re.compile(r"^(DeepSeek-V\d+(?:\.\d+)?-(?:Pro|Flash))-(Non-Think|High|Max)$", re.I)


def _effort_key(value: str) -> str:
    return re.sub(r"[-\s]+", "", value.casefold())


def _model_effort(name: str) -> tuple[str, str, bool]:
    name = name.translate(_DASHES)
    if match := _MODEL_EFFORT.search(name):
        return name[:match.start()].strip(), _effort_key(match[1]), bool(match[2])
    if match := _DEEPSEEK_EFFORT.fullmatch(name):
        return match[1], _effort_key(match[2]), False
    return name, "", False


def _model_identity(name: str) -> str:
    return re.sub(r"(?<=\w)[\s_-]+(?=\w)", " ", _key(name))


def _observation_effort(obs: dict, model_effort: str, fallback: bool) -> tuple[int, bool, str]:
    match = _ROW_EFFORT.search(obs["benchmark"])
    effort = _effort_key(match[1] or match[2]) if match else model_effort
    # Adaptive and unspecified have no fixed budget; use them only when a
    # fixed level is unavailable, and do not silently equate the two.
    return _EFFORT_ORDER.get(effort, -1), not fallback, effort
_BENCHMARK_SPELLINGS = (
    (r"\bgpqa[\s_-]*diamond\b", "GPQA Diamond"),
    (r"\bswe[\s_-]+bench\b", "SWE-bench"),
    (r"^terminal[\s_-]+bench[\s_-]+science\b", "Terminal-Bench-Science"),
    (r"\bterminal[\s_-]+bench\b", "Terminal-Bench"),
    (r"^gpqa-d\b", "GPQA Diamond"),
    (r"^(?:hle|humanity's last exam)\b(?![- ](?:full|diamond)\b)", "Humanity's Last Exam"),
    (r"\bmmmu[\s_-]+pro\b", "MMMU-Pro"),
    (r"\bmcp[\s_-]*atlas\b", "MCP Atlas"),
    (r"\bdeepsearchqa\b", "DeepSearchQA"),
    (r"\bimo[\s_-]*answerbench\b", "IMO-AnswerBench"),
    (r"^(?:swe (verified|pro|multilingual))(?: \(resolved\))?$", r"SWE-bench \1"),
    (r"^(terminal-bench(?:-science)?|deepswe|frontiercode|frontierswe|swe[ -]marathon|osworld)\s+\(?v?(\d+(?:\.\d+)*)(?:\)|(?=\s|$))", r"\1 \2"),
)


@lru_cache(maxsize=65536)
def _benchmark_identity(name: str) -> tuple[str, str]:
    """Drop publication scope, not explicit version, split or condition text (cached)."""
    label = _ROW_EFFORT.sub("", name.rsplit(ROW_MARKER, 1)[0].translate(_DASHES))
    label = re.sub(
        r"^(?:Agentic coding(?=Frontier(?:Code|SWE)|CursorBench|Terminal-Bench)|"
        r"Business workflows(?=AutomationBench)|Computer use(?=OSWorld)|"
        r"Visual (?:reasoning|chart recognition)(?=Chartography)|"
        r"Multidisciplinary reasoning(?=Humanity's Last Exam)|"
        r"Agentic scientific research(?=Terminal-Bench)|Agentic search(?=WANDR)|"
        r"Robotics(?=RoboDojo)|Knowledge work(?=Remote Labor Index))", "", label, flags=re.I,
    )
    for pattern, replacement in _BENCHMARK_SPELLINGS:
        label = re.sub(pattern, replacement, label, flags=re.I)
    label = re.sub(r"\(?(?:w/\s*|with\s+)(tools|python)\)?(?=\s*(?:\(|$))", r"(with \1)", label, flags=re.I)
    label = re.sub(r"\(?(?:w/o\s*|without\s+|no\s+)tools\)?(?=\s*(?:\(|$))", "(no tools)", label, flags=re.I)
    label = re.sub(r"\(f1(?:[- ]score)?\)", "(F1)", label, flags=re.I)
    label = re.sub(r"\(terminus-2(?: harness)?\)", "(Terminus-2)", label, flags=re.I)
    # A bare versioned Terminal-Bench result is the task success rate;
    # Pass@1/Acc are alternative labels for that default metric, not a split.
    label = re.sub(r"^(Terminal-Bench \d+(?:\.\d+)+)\s*\((?:Pass@1|Acc|Accuracy)\)$", r"\1", label, flags=re.I)
    label = re.sub(r"^(FrontierCode \d+(?:\.\d+)*) (Main|Extended) \(score\)$", r"\1 (\2)", label, flags=re.I)
    label = re.sub(r"^(FrontierCode \d+(?:\.\d+)*) \((Main|Extended) score\)$", r"\1 (\2)", label, flags=re.I)
    label = re.sub(r"^(AutomationBench) Public$", r"\1 (Public)", label, flags=re.I)
    label = re.sub(r"(?<=\w)\(", " (", _label(label))
    key = re.sub(r"(?<=\w)[\s_-]+(?=\w)", " ", _key(label))
    # A decimal version is not a punctuation variant. Parenthetical context
    # remains explicit (e.g. Verified vs. Pro, with tools vs. no tools).
    key = re.sub(r"\s*([(),;])\s*", r"\1", key)
    return key, label


class _HTMLTables(HTMLParser):
    """Extract cell text and expand spans without shifting later columns."""

    def __init__(self, *, keep_header_sup: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.keep_header_sup = keep_header_sup
        self.tables: list[list[list[str]]] = []
        self.table_ids: list[str | None] = []
        self.depth = 0
        self.row: list[tuple[str, int, int]] | None = None
        self.cell: list[str] | None = None
        self.sup = 0

    @staticmethod
    def _span(attrs: dict, name: str) -> int:
        try:
            return min(max(int(attrs.get(name, 1)), 1), 100)
        except (TypeError, ValueError):
            return 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.depth += 1
            if self.depth == 1:
                self.rows: list[list[tuple[str, int, int]]] = []
                self.table_id = dict(attrs).get('id')
        if self.depth != 1:
            return
        if tag == "tr":
            self.handle_endtag("tr")
            self.row = []
        elif tag in {"th", "td"} and self.row is not None:
            self.handle_endtag("td")
            self.cell = []
            self.cell_is_header = tag == "th"
            attr = dict(attrs)
            self.spans = self._span(attr, "colspan"), self._span(attr, "rowspan")
        elif tag in {"br", "p", "div"} and self.cell is not None:
            self.cell.append(" ")
        elif tag == "sup" and self.cell is not None:
            self.sup += 1

    def handle_data(self, data: str) -> None:
        if self.depth == 1 and self.cell is not None and (not self.sup or (self.keep_header_sup and self.cell_is_header)):
            self.cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.depth == 1:
            if tag == "sup" and self.sup:
                self.sup -= 1
            elif tag in {"td", "th"} and self.cell is not None:
                assert self.row is not None
                self.row.append((_label("".join(self.cell)), *self.spans))
                self.cell = None
                self.sup = 0
            elif tag == "tr" and self.row is not None:
                self.handle_endtag("td")
                self.rows.append(self.row)
                self.row = None
            elif tag == "table":
                self.handle_endtag("tr")
                self.tables.append(self._expand(self.rows))
                self.table_ids.append(self.table_id)
        if tag == "table" and self.depth:
            self.depth -= 1

    @staticmethod
    def _expand(rows: list[list[tuple[str, int, int]]]) -> list[list[str]]:
        pending: dict[int, tuple[str, int]] = {}
        result = []
        for row in rows:
            indexed = {i: value for i, (value, _) in pending.items()}
            pending = {i: (value, n - 1) for i, (value, n) in pending.items() if n > 1}
            col = 0
            for text, width, height in row:
                while any(i in indexed for i in range(col, col + width)):
                    col += 1
                for i in range(col, col + width):
                    indexed[i] = text
                    if height > 1:
                        pending[i] = (text, height - 1)
                col += width
            result.append([indexed.get(i, "") for i in range(max(indexed, default=-1) + 1)])
        return result


def _markdown_cells(line: str, *, keep_sup: bool = False) -> list[str]:
    line = line.strip().removeprefix("|").removesuffix("|")
    cells = re.split(r"(?<!\\)\|", line)
    result = []
    for cell in cells:
        cell = re.sub(r"!?\[([^]]*)\]\([^)]*\)", r"\1", cell)
        if not keep_sup:
            cell = re.sub(r"<sup\b[^>]*>.*?</sup>", "", cell, flags=re.I)
        cell = re.sub(r"<br\s*/?>", " ", cell, flags=re.I)
        cell = re.sub(r"</?(?:strong|b|em|i|code|u)\s*>", "", cell, flags=re.I)
        result.append(_label(unescape(cell.replace(r"\|", "|")).replace("**", "").replace("__", "").strip(" `")))
    return result


def _markdown_tables(content: str, *, keep_sup: bool = False) -> list[list[list[str]]]:
    tables = []
    active: list[list[str]] | None = None
    previous: list[str] = []
    fence = ""
    for line in content.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            if not fence:
                fence = marker[1][0]
            elif marker[1][0] == fence:
                fence = ""
            active, previous = None, []
            continue
        if fence:
            continue
        cells = _markdown_cells(line, keep_sup=keep_sup) if "|" in line else []
        if len(cells) > 1 and len(cells) == len(previous) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            active = [previous]
            tables.append(active)
        elif active is not None and len(cells) == len(active[0]):
            active.append(cells)
        else:
            active = None
        previous = cells
    return tables


def _score(raw: str, benchmark: str, bare: set[str], fractions: set[str]) -> float | None:
    match = _RATE.fullmatch(raw)
    if not match:
        return None
    number = float(match[1])
    if match[2] or _key(benchmark) in bare:
        return number if number <= 100 else None
    if _key(benchmark) in fractions and number <= 1:
        return round(number * 100, 12)
    return None


def _is_ds_1214(source: dict) -> bool:
    return (source['vendor'] == 'DeepSeek'
            and source['url'].replace('/resolve/main/', '/raw/main/') == _DS_1214_CARD)


def parse_report(content: str, source: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract benchmark scores whose model, metric and numeric unit are known."""
    if source.get('format') == 'qwen_article':
        payload = json.loads(content)
        article = payload.get('data') if isinstance(payload, dict) and payload.get('success') is True else None
        if (not isinstance(article, dict) or article.get('path') != source['article_path']
                or article.get('type') != 'qwen_ai' or article.get('language') != 'en-US'
                or not isinstance(article.get('content'), str)):
            raise ValueError('unexpected Qwen article response or identity')
        content = article['content']
    ds_1214 = _is_ds_1214(source)
    parser = _HTMLTables(keep_header_sup=source.get("keep_header_sup", False))
    if source.get("format", "html") == "markdown":
        # On the 1214 card the score superscripts identify a different task set.
        tables = _markdown_tables(content, keep_sup=ds_1214)
    else:
        tables = []
    parser.feed(content)
    parser.close()
    report_url = urlsplit(source['url'])
    astra_cost_tables = set()
    if (source['vendor'] == 'OpenAI' and report_url.hostname == 'openai.com'
            and report_url.path.rstrip('/') == _ASTRA_63_PATH):
        astra_cost_tables = {len(tables) + i for i, table_id in enumerate(parser.table_ids, 1)
                            if table_id == 'benchmark-scores'}
    tables.extend(parser.tables)
    models = {_key(k): v for k, v in source.get("models", {}).items()}
    dynamic = source.get("dynamic", False)
    detect_model = _dynamic_model if dynamic else lambda _: None
    aliases = {_key(k): v for k, v in source.get("benchmark_aliases", {}).items()}
    permitted = source.get("benchmarks")
    display_labels = {_key(k): v for k, v in source.get("benchmark_labels", {}).items()}
    allowed = {_key(x) for x in permitted} if permitted is not None else (display_labels or None)
    qualifiers = {_key(x): x for x in source.get("score_qualifiers", ())}
    if dynamic:
        qualifiers.update({q.casefold(): q for q in ("no tools", "with tools", "Offline subset", "partial", "(Codex)")})
    bare = {_key(x) for x in source.get("bare_percent", ())}
    if ds_1214:
        # Reviewed units on this card only. The short header and the full
        # LiveBench name refer to the same dated build, not the 1017 model.
        bare.update({'swe-sweep', 'thu-researchmath'})
        # https://api-docs.deepseek.com/zh-cn/news/news261214/
        models['ds-v4.1-flash-1214'] = {'name': 'DeepSeek-V4.1-Flash-1214', 'vendor': 'DeepSeek', 'date': '2026-12-14'}
    fractions = {_key(x) for x in source.get("fractions", ())}
    score_units = {_key(k): v for k, v in source.get('score_units', {}).items()}
    labels = _HEADERS | {_key(x) for x in source.get("benchmark_headers", ())}
    selected_tables = source.get("tables")
    default_model = models.get(_key(source.get("default_model", "")))
    records: list[dict[str, Any]] = []

    def record(raw_bench: str, model: dict, raw_model: str, raw: str, table: int | str, row: int, col: int,
               row_context: str = "", raw_override: str | None = None) -> None:
        bench_key = _key(raw_bench)
        if _key(_ELO.sub('', raw_bench)) in _SKIP_LABELS or len(raw_bench) > 180 or (allowed is not None and bench_key not in allowed):
            return
        if dynamic and (_NOT_METRIC.search(raw_bench) or re.search(r"lower is better|error rate|edit distance", raw_bench, re.I)):
            return
        elo_label = _ELO.sub('', raw_bench)
        unit = score_units.get(bench_key) or ('elo' if elo_label != raw_bench and _key(elo_label) not in _SKIP_LABELS else None)
        astra_label = _ASTRA_63_ROWS.get(raw_bench) if table in astra_cost_tables else None
        if astra_label:
            if not (score_with_cost := _SCORE_WITH_COST.fullmatch(raw)):
                return
            raw_override = raw
            raw = score_with_cost[1].strip()
            if raw_bench == _ASTRA_63_INDEX:
                unit = 'unbounded_index'
            elif not raw.endswith('%'):
                return
        unbounded = unit in {'elo', 'unbounded_index'}
        implicit_bare = {bench_key} if dynamic and not _AMBIGUOUS_SCALE.search(raw_bench) and _BARE_BENCHMARK.search(raw_bench) else set()
        condition = None
        ds_osworld = ds_1214 and _benchmark_identity(raw_bench)[0] == 'osworld 2.1'
        if ds_osworld:
            if not (cell := _DS_1214_OS_SCORE.fullmatch(raw)):
                raise ValueError('Unrecognized DeepSeek 1214 OSWorld score or footnote marker')
            raw_override, raw = raw, cell[1].strip()
            # The two reprints come from different reports. Neither their
            # settings nor comparability with one another are established.
            condition = (_DS_1214_OFFLINE if cell[2] else
                         f'Cited from {raw_model} report; protocol unspecified')
        if unbounded:
            match = _RATE.fullmatch(raw)
            value = float(match[1]) if match and not match[2] and len(match[1]) <= 24 else None
        else:
            value = _score(raw, raw_bench, bare | implicit_bare | ({bench_key} if unit == 'percent' else set()), fractions)
        if value is None and qualifiers and not unbounded:
            match = re.fullmatch(r"(\d+(?:\.\d+)?\s*%)\s*([^\d].*)", raw)
            if match and (condition := qualifiers.get(_key(match[2]))):
                value = _score(match[1], raw_bench, bare, fractions)
        if value is None:
            return
        alias = aliases.get(bench_key) if not (condition or row_context) else None
        prefix = alias or astra_label or display_labels.get(bench_key, raw_bench)
        # Region columns in this report are suite aggregates, not datasets.
        if source['vendor'] == 'Mistral' and bench_key in {'european', 'east asian', 'middle eastern'}:
            prefix = f'Mistral Multilingual Evals ({raw_bench})'
        context = "; ".join(dict.fromkeys(filter(None, (row_context, condition))))
        if context:
            prefix = f"{prefix} ({context})"
        if unbounded and '(no limited)' not in prefix.casefold():
            prefix += '(no limited)'
        scope = "shared" if alias else source["id"]
        records.append({
            "benchmark": f"{prefix}{ROW_MARKER}{scope}]", "raw_benchmark": raw_bench,
            "model": model["name"], "raw_model": raw_model, "vendor": model["vendor"],
            "release_date": model.get("date", ""), "score": value,
            "raw_score": raw_override if raw_override is not None else raw, "condition": context,
            "score_unit": unit or 'percent',
            **({'protocol': context, 'protocol_source': source['url']} if ds_osworld else {}),
            **({'protocol': 'Work360 overall aggregate (publisher report)'} if table == 'article-work360-overall' else {}),
            "source_id": source["id"], "publisher": source["vendor"], "source_url": source["url"],
            **({'payload_url': source['fetch_url']} if source.get('fetch_url') else {}),
            "locator": f"table={table};row={row};column={col}",
        })

    for table, rows in enumerate(tables, 1):
        if (selected_tables is not None and table not in selected_tables) or len(rows) < 2:
            continue
        for i, header in enumerate(rows):
            if len(header) < 2:
                continue
            keys = [_key(cell) for cell in header]
            model_cols = {j: model for j, key in enumerate(keys)
                          if (model := models.get(key) or detect_model(header[j]))}
            dimension = next((j for j, key in enumerate(keys) if key and key in labels), None)
            if dimension is None and (keys[0] in labels or (dynamic and keys[0] in {
                "benchmark (metric)", "coding", "academic", "computer use", "professional", "reasoning",
                "general capabilities", "math", "long context", "science", "knowledge", "multimodal",
            })):
                dimension = 0
            body = enumerate(rows[i + 1:], i + 2)
            if dimension is not None and model_cols:
                context_cols = [keys.index(_key(name)) if isinstance(name, str) and _key(name) in keys else name
                                for name in source.get("context_columns", ("Notes", "# Shots") if dynamic else ())]
                for r, cells in body:
                    if len(cells) != len(header):
                        continue
                    context = "; ".join(cells[j] for j in context_cols if isinstance(j, int) and 0 <= j < len(cells) and cells[j])
                    for j, model in model_cols.items():
                        if j != dimension:
                            record(cells[dimension], model, header[j], cells[j], table, r, j + 1, context)
                break
            score_col = next((j for j, key in enumerate(keys) if key in _SCORE_HEADERS), None)
            if dimension is not None and score_col is not None and default_model:
                for r, cells in body:
                    if len(cells) == len(header):
                        record(cells[dimension], default_model, source["default_model"], cells[score_col], table, r, score_col + 1)
                break
            model_col = next((j for j, key in enumerate(keys) if key and key in _MODEL_HEADERS), None)
            if model_col is None and keys[0] in _MODEL_HEADERS:
                model_col = 0
            if model_col is not None and any(len(cells) == len(header) and _key(cells[model_col]) in models for cells in rows[i + 1:]):
                for r, cells in body:
                    if len(cells) != len(header):
                        continue
                    model = models.get(_key(cells[model_col]))
                    if model:
                        for j, benchmark in enumerate(header):
                            if j != model_col and keys[j] not in _SCORE_HEADERS:
                                record(benchmark, model, cells[model_col], cells[j], table, r, j + 1)
                break
    if ds_1214:
        # Fail closed on a changed footnote, lost markup or incomplete table;
        # collect_reports can still use a previously verified parse of this card.
        osworld = [r for r in records if _benchmark_identity(r['raw_benchmark'])[0] == 'osworld 2.1']
        columns = {r['raw_model'] for r in osworld}
        if (not _DS_1214_NOTE.search(_label(content)) or len(osworld) != 6 or len(columns) != 6
                or sum(r['condition'] == _DS_1214_OFFLINE for r in osworld) != 4):
            raise ValueError('DeepSeek 1214 OSWorld split no longer matches the reviewed card')
        for label in ('swe-sweep', 'thu-researchmath', 'terminal-bench 4.1', 'terminal-bench science 0.1'):
            if {r['raw_model'] for r in records if _key(r['raw_benchmark']) == label} != columns:
                raise ValueError(f'Incomplete DeepSeek 1214 comparison: {label}')
    if dynamic and urlsplit(source["url"]).hostname == "openai.com":
        _openai_chart_records(content, record)
    if source.get('article_path') == 'qwen4-max':
        # The main comparison is published as a PNG. Only ingest the exact
        # Work360 aggregate sentence from the article, not pixels or task embeds.
        text = re.sub(r'\s+', ' ', unescape(re.sub(r'<[^>]+>', ' ', content)))
        match = re.search(r'In the latest evaluation,\s*Qwen4-Max scored\s+(\d+\.\d+),\s*up from\s+(\d+\.\d+)\s+for Qwen3\.8-Max\b', text)
        if match and 'Developed the Work360 benchmark'.casefold() in text[max(0, match.start() - 220):match.start()].casefold():
            for i, model_name in enumerate(('Qwen4-Max', 'Qwen3.8-Max'), 1):
                if model := models.get(_key(model_name)):
                    record('Work360', model, model_name, match[i], 'article-work360-overall', 1, i)
    return records


_OPENAI_PUBLIC_CHART = re.compile(
    r"^(?:Agents' Last Exam|Terminal-Bench-Science|FrontierCode|BenchCAD|AutomationBench|LifeVal|Harvey-LAB-AA)(?:\b|$)", re.I)


def _openai_chart_records(content: str, record) -> None:
    """Read literal Vega source values for public rates, never image pixels or JS execution."""
    decoder = json.JSONDecoder()
    ordinal = 0
    for payload in re.finditer(r"self\.__next_f\.push\(", content):
        try:
            chunk, _ = decoder.raw_decode(content, payload.end())
        except ValueError:
            continue
        if not isinstance(chunk, list) or len(chunk) < 2 or not isinstance(chunk[1], str):
            continue
        for match in re.finditer(r'\{\s*"\$schema"\s*:\s*"https://vega\.github\.io/schema/vega-lite/', chunk[1]):
            ordinal += 1
            try:
                chart, _ = decoder.raw_decode(chunk[1], match.start())
            except ValueError:
                continue
            title = chart.get("title", {})
            title = title.get("text", "") if isinstance(title, dict) else title
            if not isinstance(title, str) or not _OPENAI_PUBLIC_CHART.match(title) or "internal" in title.casefold():
                continue
            percent = any(field.get("field") == "score" and isinstance(field.get("format"), str)
                          and "%" in field["format"] for field in _json_objects(chart))
            values = chart.get("data", {}).get("values", [])
            if not percent or not isinstance(values, list):
                continue
            for row, point in enumerate(values, 1):
                if not isinstance(point, dict):
                    continue
                label, effort, value = point.get("model"), point.get("effortLabel"), point.get("score")
                if (not isinstance(label, str) or not isinstance(effort, str) or len(effort) > 48
                        or type(value) not in (int, float) or not 0 <= value <= 1):
                    continue
                if model := _dynamic_model(label):
                    # Use a distinct row per published effort; comparing two
                    # settings does not count as two different models.
                    record(title, model, label, f"{value * 100:.12f}".rstrip("0").rstrip(".") + "%",
                           f"vega-{ordinal}", row, 1, f"effort: {effort}",
                           raw_override=str(value))


def _json_objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _json_objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _json_objects(child)


def _fetch_text(url: str, timeout: float) -> str:
    if urlsplit(url).scheme != "https":
        raise ValueError("vendor report URL must use HTTPS")
    request = urllib.request.Request(url, headers={
        "User-Agent": "BHI-Vendor-Reports/1.0",
        "Accept": "text/html,text/markdown,text/plain;q=0.9,*/*;q=0.1",
        "Accept-Encoding": "gzip, identity",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(MAX_BYTES + 1)
        if len(payload) > MAX_BYTES:
            raise ValueError("vendor report exceeds download size limit")
        if payload.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(payload)) as decoded:
                payload = decoded.read(MAX_BYTES + 1)
            if len(payload) > MAX_BYTES:
                raise ValueError("decompressed vendor report exceeds size limit")
        if payload.startswith(b"%PDF"):
            raise ValueError("PDF-only publication: configure its official HTML or text model card")
        return payload.decode(response.headers.get_content_charset() or "utf-8", errors="replace")


def collect_reports(sources: tuple[dict, ...] | None = None, cache_path: Path | None = None,
                    timeout: float = DEFAULT_TIMEOUT, *, online: bool = True) -> tuple[list[dict], list[dict]]:
    """Fetch in parallel; failure and zero matches fall back per report, not per vendor."""
    use_discovery = sources is None
    if use_discovery:
        from .vendor_report_sources import REPORT_SOURCES
        sources = REPORT_SOURCES
    try:
        cached = json.loads(Path(cache_path).read_text(encoding="utf-8")) if cache_path else {}
        old = cached.get("reports", {}) if cached.get("version") == CACHE_VERSION else {}
    except (OSError, ValueError, AttributeError):
        old = {}
    if not isinstance(old, dict):
        old = {}

    if use_discovery:
        from .vendor_report_discovery import discover_reports, new_sources
        candidates, indexes = discover_reports(_fetch_text, timeout=timeout) if online else ([], [])
        sources = (*sources, *new_sources(candidates, sources))
        current = {s["id"] for s in sources}
        # A discovery outage or a newly promoted version must not delete older
        # successfully fetched observations. Archived candidates are cache-only.
        archived = [entry["source"] for key, entry in old.items()
                    if key not in current and isinstance(entry, dict) and isinstance(entry.get("source"), dict)
                    and entry["source"].get("dynamic") and entry.get("observations")]
        sources = (*sources, *(dict(spec, archived=True) for spec in archived))
        discovery_source = {
            "id": "vendor_report_discovery", "status": "online" if any(i["status"] == "online" for i in indexes) else "offline",
            "url": None, "error": None, "latency_ms": None, "records": 0,
            "stats": {"indexes": indexes, "candidate_count": len(candidates)},
        }
    else:
        discovery_source = None

    def fetch(source: dict) -> tuple[dict, dict | None]:
        started = time.monotonic()
        status, error = "offline", None
        entry = None
        if online and not source.get("archived"):
            try:
                observations = parse_report(_fetch_text(source.get('fetch_url', source['url']), timeout), source)
                if not observations:
                    status = "no_scores" if source.get("dynamic") else "offline"
                    error = "no supported numeric benchmark cells matched the report"
                else:
                    entry = {"url": source["url"], "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "observations": observations}
                    if source.get("dynamic"):
                        entry["source"] = source
                    if _is_ds_1214(source):
                        entry['parser_version'] = _DS_1214_PARSER
                    status = "online"
            except (OSError, EOFError, ValueError, LookupError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        if entry is None:
            previous = old.get(source["id"])
            if isinstance(previous, dict) and previous.get("url") == source["url"] and previous.get("observations"):
                # Older entries discarded the asterisks; the split cannot be reconstructed from them.
                if _is_ds_1214(source) and previous.get('parser_version') != _DS_1214_PARSER:
                    error = error or 'DeepSeek 1214 requires a fresh parse with OSWorld footnotes'
                else:
                    status, entry = "cached", previous
        return ({
            "id": source["id"], "status": status, "url": source["url"], "error": error,
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "records": len(entry["observations"]) if entry else 0,
            "stats": {"vendor": source["vendor"], "observed_at": entry.get("observed_at") if entry else None,
                      "dynamic": bool(source.get("dynamic")), "candidate": source.get("primary_model"),
                      "archived": bool(source.get("archived")),
                      **({'figure_status': 'raster_only', 'raster_figures': list(source['raster_figures'])}
                         if source.get('raster_figures') else {})},
        }, entry)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(16, len(sources)))) as pool:
        results = list(pool.map(fetch, sources))
    updated = {result["id"]: entry for result, entry in results if entry is not None}
    if cache_path and any(result["status"] == "online" for result, _ in results):
        write_json(Path(cache_path), {"version": CACHE_VERSION, "reports": {**old, **updated}})
    observations, seen_tables = [], {}
    for result, entry in results:
        if not entry:
            continue
        # Several checkpoint repos mirror the exact same comparison table.
        # Compare the entire publisher score set, not isolated equal scores.
        signature = (result["stats"]["vendor"], frozenset(
            (_key(obs["raw_benchmark"]), _key(obs["raw_model"]), _key(obs.get("condition", "")), obs["score"])
            for obs in entry["observations"]
        ))
        if signature in seen_tables and result["stats"]["dynamic"]:
            result.update(status="duplicate", records=0)
            result["stats"]["duplicate_of"] = seen_tables[signature]
            continue
        seen_tables.setdefault(signature, result["id"])
        observations.extend(dict(obs, observed_at=entry["observed_at"], source_status=result["status"])
                            for obs in entry["observations"])
    return observations, [result for result, _ in results] + ([discovery_source] if discovery_source else [])


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def merge_into_matrix(frame: pd.DataFrame, observations: list[dict], today: date | None = None, *,
                      strict_protocols: bool = False, protocol_index: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Rebuild vendor rows; combine separately published scores only with protocol evidence."""
    from .verified_report_protocols import configured_index, verified_protocol

    index = (configured_index() if protocol_index is None else protocol_index) if strict_protocols else {}
    report_rows = frame["Benchmark"].map(is_report_row)
    old_rows = frame.loc[report_rows].set_index("Benchmark")
    base = frame.loc[~report_rows].copy().reset_index(drop=True)
    metadata_start = base.columns.get_loc("GitHub")
    benchmark_cells = ~base["Benchmark"].isin(["Vendor", "Release Date"])
    empty_variants = [c for c in base.columns[1:metadata_start]
                      if _model_effort(c)[1] and not base.loc[benchmark_cells, c].fillna("").astype(str).str.strip().any()]
    if empty_variants:
        base = base.drop(columns=empty_variants)
        metadata_start = base.columns.get_loc("GitHub")
    column_names = {_model_identity(c): c for c in base.columns[1:metadata_start]}
    reserved = {_key(c) for c in [base.columns[0], "Vendor", "Release Date", *base.columns[metadata_start:]]}
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    labels: dict[str, set[str]] = defaultdict(set)
    for obs in observations:
        model_name, model_effort, fallback = _model_effort(obs["model"])
        model_key = _model_identity(model_name)
        unbounded = obs.get('score_unit') in {'elo', 'unbounded_index'} and '(no limited)' in obs['benchmark'].casefold()
        if (is_report_row(obs['benchmark']) and model_key and _key(model_name) not in reserved
                and 0 <= obs['score'] <= (1e24 if unbounded else 100)):
            row_key, label = _benchmark_identity(obs["benchmark"])
            if row_key:
                priority = _observation_effort(obs, model_effort, fallback)
                scope = _SHARED_SCOPE
                if strict_protocols and not obs['benchmark'].endswith(_SHARED_SCOPE):
                    source_id = re.sub(r'[^\w.-]', '_', str(obs.get('source_id') or 'unknown'))
                    scope = f'{ROW_MARKER}{source_id}]'
                if strict_protocols and unbounded:
                    unit_text = '(Elo)' if obs['score_unit'] == 'elo' else '(Unbounded Index)'
                    if unit_text.casefold() not in label.casefold():
                        label = f'{label} {unit_text}'
                        row_key = _benchmark_identity(label)[0]
                if strict_protocols and (protocol := obs.get('protocol')) and obs.get('condition') != protocol:
                    label = f'{label} ({protocol})'
                    row_key = _benchmark_identity(label)[0]
                details = {}
                # Zapier's Anthropic launch comparison explicitly counts
                # safeguards as failures and does not allow model fallback.
                if (strict_protocols and obs.get('source_id') == 'anthropic_claude_opus_5_5'
                        and (obs.get('source_url') or '').rstrip('/') == 'https://www.anthropic.com/claude-opus-5-5'
                        and obs.get('raw_benchmark') == 'Business workflowsAutomationBench²'
                        and not obs.get('condition')):
                    label = 'AutomationBench (Zapier; no fallback)'
                    row_key = _benchmark_identity(label)[0]
                    details = {'protocol': 'Zapier 运行；不允许模型回退，安全拦截计为失败。',
                               'verification_url': 'https://www.anthropic.com/claude-opus-5-5',
                               'verification_note': '原发布报告 AutomationBench 脚注明确说明无回退，不与允许回退的结果同口径取高分。'}
                if match := verified_protocol(obs, index):
                    spec, member = match
                    label = spec['label']
                    row_key = _benchmark_identity(label)[0]
                    scope = f"{ROW_MARKER}verified-{spec['id']}]"
                    details = {'verified_protocol_id': spec['id'], 'protocol': spec['settings'],
                               'protocol_dataset': spec['dataset'], 'protocol_metric': spec['metric'],
                               'verification_url': member['evidence_url'], 'verification_note': member['evidence']}
                identity = (row_key, scope)
                grouped[(identity, model_key)].append(dict(obs, **details, base_model=model_name, effort=priority[2],
                                                          effort_priority=priority[:2]))
                labels[identity].add(label)
    evidence: dict[str, list[dict]] = defaultdict(list)
    row_names = {}
    for name in old_rows.index:
        key, label = _benchmark_identity(name)
        if name == label + _SHARED_SCOPE:
            row_names.setdefault((key, _SHARED_SCOPE), name)
    for identity, names in labels.items():
        row_names.setdefault(identity, min(names, key=lambda name: (len(name), name.casefold(), name)) + identity[1])
    rows: dict[str, dict] = {}
    new_models: dict[str, dict] = {}
    conflicts = 0
    for (row_key, model_key), candidates in sorted(grouped.items()):
        name = row_names[row_key]
        best_priority = max(c["effort_priority"] for c in candidates)
        preferred = [c for c in candidates if c["effort_priority"] == best_priority]
        verified = any(c.get('verified_protocol_id') for c in candidates)
        # Keep explicitly different inference configurations separate from the
        # higher-score decision; do not infer the effort of an unlabeled reprint.
        efforts = {c['effort'] for c in candidates}
        same_effort = len(efforts) == 1
        # Preserve evidence of reported fallback even after collapsing model IDs.
        fallbacks = {c['effort_priority'][1] for c in candidates}
        resolve_by_max = verified and same_effort and len(fallbacks) == 1 and len({c['score'] for c in candidates}) > 1
        if resolve_by_max:
            highest = max(c['score'] for c in candidates)
            choices = [c for c in candidates if c['score'] == highest]
        else:
            choices = preferred
        item = min(choices, key=lambda c: (not bool(c['release_date']), c['base_model'], c['source_id'], c['locator']))
        model = column_names.setdefault(model_key, item['base_model'])
        conflict = not resolve_by_max and len({c['score'] for c in (candidates if verified else preferred)}) > 1
        if conflict:
            conflicts += 1
        else:
            if model not in base.columns:
                new_models.setdefault(model, item)
            # Fractions prevent low percentages from looking like unit fractions.
            value = item['score'] if item.get('score_unit') in {'elo', 'unbounded_index'} else item['score'] / 100
            rows.setdefault(name, {})[model] = f'{value:.15f}'.rstrip('0').rstrip('.')
        for candidate in candidates:
            if resolve_by_max:
                status = 'accepted' if candidate['score'] == item['score'] else 'lower_same_protocol_score'
            else:
                status = ('conflict' if verified and conflict else
                          'alternate_effort' if candidate['effort_priority'] != best_priority else
                          'conflict' if conflict else 'accepted')
            entry = {k: v for k, v in candidate.items() if k not in {'effort_priority', 'base_model'}}
            if resolve_by_max:
                entry.update(selection_rule='highest_reported_same_protocol', selected_score=item['score'])
            evidence[name].append(dict(entry, benchmark=name, row=name, report_benchmark=candidate["benchmark"],
                                       status=status, matrix_model=model,
                                       value_written=rows.get(name, {}).get(model) if status == 'accepted' else None))

    if new_models:
        block = pd.DataFrame("", index=base.index, columns=list(new_models))
        for model, item in new_models.items():
            block.loc[base["Benchmark"] == "Vendor", model] = item["vendor"]
            block.loc[base["Benchmark"] == "Release Date", model] = item["release_date"]
        base = pd.concat([base.iloc[:, :metadata_start], block, base.iloc[:, metadata_start:]], axis=1)

    changed = 0
    report_data = []
    for name, scores in rows.items():
        previous = old_rows.loc[name] if name in old_rows.index else {}
        changed += sum(previous.get(model) != value for model, value in scores.items())
        row = dict.fromkeys(base.columns, "")
        row.update(scores)
        row.update(Benchmark=name, Category=catalog.infer_category(name),
                   benchmark_date=previous.get("benchmark_date") or (today or date.today()).isoformat())
        report_data.append(row)
    combined = pd.concat([base, pd.DataFrame(report_data, columns=base.columns)], ignore_index=True) if report_data else base
    merged_protocols = []
    for name, cells in evidence.items():
        accepted = [c for c in cells if c['status'] == 'accepted' and c.get('verified_protocol_id')]
        publishers = sorted({c['publisher'] for c in accepted if c.get('publisher')})
        sources = {c['source_id'] for c in accepted}
        if len(sources) > 1:
            merged_protocols.append({'benchmark': name, 'protocol_id': accepted[0]['verified_protocol_id'],
                                     'publishers': publishers, 'sources': len(sources),
                                     'models': len({c['matrix_model'] for c in accepted})})
    return combined, {"created_rows": [r for r in rows if r not in old_rows.index],
                      "new_model_columns": list(new_models), "cells_written": changed,
                      "observed_cells": sum(map(len, rows.values())), "benchmark_rows": len(rows),
                      "conflicts": conflicts, "verified_merges": merged_protocols, "evidence": dict(evidence)}


def ranking_view(frame: pd.DataFrame, official_rows: set[str], *, keep_report_protocols: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """Choose one daily row per identity where report and legacy rows overlap.

    Prefer a directly published benchmark leaderboard where available. Otherwise
    use the report observations rather than a legacy/demo row. The source matrix
    is unchanged; do not blend simulated or differently sourced score cells.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for name in frame["Benchmark"]:
        if name not in {"Vendor", "Release Date"}:
            groups[_benchmark_identity(name)[0]].append(name)
    aliases = {}
    for names in groups.values():
        report_names = [name for name in names if is_report_row(name)]
        if not report_names:
            continue
        preferred = [name for name in names if name in official_rows] or report_names
        winner = min(preferred, key=lambda name: (not name.endswith(_SHARED_SCOPE), name.casefold(), name))
        aliases.update({name: winner for name in names if name != winner
                        and (not keep_report_protocols or (not is_report_row(name) and name not in official_rows))})
    return frame.loc[~frame["Benchmark"].isin(aliases)].reset_index(drop=True), aliases
