"""Registry of first-party vendor reports / model cards with numeric benchmark tables.

Every entry in :data:`REPORT_SOURCES` was fetched live from the vendor's own
domain (or the vendor's own model repository of record) and read cell by cell
against the rendered page; the capture date of the verification is noted in
each entry's ``note``.  Only **aggregate benchmark scores** are configured --
no task text, no examples, nothing that could leak benchmark content -- and
every number must be printed in the publication as text.  Figures that exist
only inside a chart or an image are *not* registered: a pixel is not evidence.

Contract (consumed by :mod:`web_app.vendor_reports`)
----------------------------------------------------
``models``
    ``{casefolded+whitespace-collapsed EXACT displayed header/row label: {
    "name", "vendor", "date"}}``.  ``name`` is a canonical model name from
    ``web_app.catalog.MODEL_CATALOG`` when the model is registered there.  An
    effort-qualified variant is carried as its *own* label and its own name
    (e.g. ``"Claude Mythos 5"`` vs ``"Claude Mythos Preview"``); it is never
    folded into the unqualified model.
``benchmarks``
    Exact allowlist of printed benchmark labels.  Rows outside it (parameter
    counts, prices, "Vendor", "Release Date", category headers) never become
    benchmark rows even when a stray percentage appears in their cells.
``bare_percent``
    Printed labels whose cells are percentage points without a ``%`` sign.
``benchmark_headers``
    Non-standard dimension headers ("Eval" rather than "Benchmark"/"Task").
``tables``
    Verified 1-based ordinals of the HTML tables to read.  Only used where the
    label geometry (offset column runs) would otherwise be ambiguous; numbers
    are pinned to the table the verification actually walked.

Row scoping
-----------
Parsed records keep their publication-scoped raw labels in the cache. The
matrix merger pools equivalent normalized labels across sources and retains
any explicit harness, subset, metric, or tool context. Keep those qualifiers
in the configured display labels; do not alias distinct protocols.

Use the first-party model cards where launch pages only offer charts, PDFs,
pricing, or JS-rendered summaries. Each fetch reports its own live record count
rather than relying on a hard-coded count from source verification.
"""

from __future__ import annotations

from .vendor_report_sources_open_weights import ADDITIONAL_REPORTS

# --------------------------------------------------------------------------- #
# Shared display labels -> canonical model names
# --------------------------------------------------------------------------- #
# Dated releases of models that are not (yet) in ``catalog.MODEL_CATALOG`` keep
# their canonical vendor naming; catalog-registered names are copied verbatim.
GPT_56_SOL = "GPT-5.6 Sol"
GPT_56_TERRA = "GPT-5.6 Terra"
GPT_56_LUNA = "GPT-5.6 Luna"
GPT_6_ASTRA = "GPT-6 Astra"
GPT_6_LUNA = "GPT-6 Luna"
CLAUDE_MYTHOS_5 = "Claude Mythos 5"
CLAUDE_MYTHOS_PREVIEW = "Claude Mythos Preview"
CLAUDE_FABLE_5 = "Claude Fable 5"
CLAUDE_FABLE_51 = "Claude Fable 5.1"
CLAUDE_OPUS_48 = "Claude Opus 4.8"
CLAUDE_OPUS_5 = "Claude Opus 5"
CLAUDE_OPUS_55 = "Claude Opus 5.5"
CLAUDE_SONNET_55 = "Claude Sonnet 5.5"
CLAUDE_HAIKU_45 = "Claude Haiku 4.5"
CLAUDE_HAIKU_55 = "Claude Haiku 5.5"
GEMINI_31_PRO_PREVIEW = "Gemini 3.1 Pro Preview"
GEMINI_35_FLASH = "Gemini 3.5 Flash"
GEMINI_4_CARBON = "Gemini 4 Carbon"
QWEN_38_MAX = "Qwen3.8-Max"
QWEN_37_MAX = "Qwen3.7-Max"
DS_V4_PRO_MAX = "DeepSeek-V4-Pro-Max"


def _model(name: str, vendor: str, date: str) -> dict[str, str]:
    """One ``models`` value.  ``date`` = ISO model release; "" when uncertain."""
    return {"name": name, "vendor": vendor, "date": date}


def _models(entries: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """Casefold + collapse whitespace the displayed labels (parser contract)."""
    return {" ".join(label.split()).casefold(): spec for label, spec in entries.items()}


def _labels(*names: str) -> tuple[str, ...]:
    """Exact printed benchmark labels for an allowlist."""
    return tuple(names)


# --------------------------------------------------------------------------- #
# 1. OpenAI -- GPT-5.6 release page (first-party evaluation tables)
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: 11 <table> elements, model names as <th> column headers,
# benchmark labels in the first cell, scores printed as "64.6%" / "80%".
# Elo and index figures ("1,747.8 Elo", "58.9 Index score") are deliberately
# not configured. Rows marked "(Internal)" are vendor-internal evals and are
# excluded so that internal and public benchmarks never share a row space.
_OPENAI_GPT_56 = _models({
    "GPT‑5.6 Sol": _model(GPT_56_SOL, "OpenAI", "2026-08-04"),
    "GPT‑5.6 Sol Ultra": _model("GPT-5.6 Sol Ultra", "OpenAI", ""),   # effort variant of Sol
    "GPT‑5.6 Terra": _model(GPT_56_TERRA, "OpenAI", "2026-08-04"),
    "GPT‑5.6 Luna": _model(GPT_56_LUNA, "OpenAI", "2026-08-04"),
    "GPT‑5.5": _model("GPT-5.5", "OpenAI", "2026-05-21"),
    "GPT‑5.5-Pro": _model("GPT-5.5-Pro", "OpenAI", "2026-06-18"),
    # comparison columns printed by OpenAI (foreign vendors, captured as printed)
    "Claude Mythos 5": _model(CLAUDE_MYTHOS_5, "Anthropic", ""),
    "Claude Mythos Preview": _model(CLAUDE_MYTHOS_PREVIEW, "Anthropic", ""),
    "Claude Fable 5": _model(CLAUDE_FABLE_5, "Anthropic", "2026-06-08"),
    "Claude Opus 4.8": _model(CLAUDE_OPUS_48, "Anthropic", "2026-07-14"),
    "Gemini 3.1 Pro Preview": _model(GEMINI_31_PRO_PREVIEW, "Google", "2026-02-19"),
    "Gemini 3.5 Flash": _model(GEMINI_35_FLASH, "Google", "2026-06-10"),
})

# --------------------------------------------------------------------------- #
# 2. Anthropic -- Claude Opus 5.5 model page
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: one <table>, model names as <th> (row 1), labels built
# from <span class="...category"> + <span class="...benchmark">, scores as
# "66.4%".  Qualifier spans ("with tools", "partial") are separate labels and
# stay separate rows.  GDPval-AA / AA-Briefcase are Elo and are not configured.
_ANTHROPIC_OPUS_55 = _models({
    "Opus 5.5": _model(CLAUDE_OPUS_55, "Anthropic", "2026-10-27"),
    "Fable 5.1": _model(CLAUDE_FABLE_51, "Anthropic", "2026-08-11"),
    "Opus 5": _model(CLAUDE_OPUS_5, "Anthropic", "2026-08-25"),
    "GPT-6 Astra": _model(GPT_6_ASTRA, "OpenAI", "2026-09-15"),
    "GPT-5.6 Sol": _model(GPT_56_SOL, "OpenAI", "2026-08-04"),
})

# --------------------------------------------------------------------------- #
# 3. Anthropic -- Claude Haiku 5.5 model page
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: one <table>; header row 1.  HLE prints two conditions
# ("45.9% no tools" / "57.4% with tools") in separate rows -> both registered.
_ANTHROPIC_HAIKU_55 = _models({
    "Haiku 5.5": _model(CLAUDE_HAIKU_55, "Anthropic", "2026-09-30"),
    "Haiku 4.5": _model(CLAUDE_HAIKU_45, "Anthropic", "2025-10-15"),
    "GPT-6 Luna": _model(GPT_6_LUNA, "OpenAI", "2026-09-15"),
    "Sonnet 5.5": _model(CLAUDE_SONNET_55, "Anthropic", "2026-10-27"),
})

# --------------------------------------------------------------------------- #
# 4. Anthropic -- Claude Fable 5.2 / Mythos 5.2 announcement
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: one <table>, 30 rows.  Some rows print an effort tag
# ("49.1% Xhigh effort"), those cells are rejected by the parser; the Fable 5.2
# row carries its own variant cells ("75.3% (Mythos 5.2)") that belong to
# Mythos 5.2 -- configured as a distinct column.  "Protein design" prints bare
# values (85.1 / 79.1) -> bare_percent; chart images are ignored.
_ANTHROPIC_FABLE_52 = _models({
    "Fable 5.2": _model("Claude Fable 5.2", "Anthropic", "2026-11-09"),
    "Fable 5.1": _model(CLAUDE_FABLE_51, "Anthropic", "2026-08-11"),
    "Opus 5.5": _model(CLAUDE_OPUS_55, "Anthropic", "2026-10-27"),
    "GPT-6 Astra": _model(GPT_6_ASTRA, "OpenAI", "2026-09-15"),
    "Gemini 4 Carbon": _model(GEMINI_4_CARBON, "Google", "2026-10-08"),
})

# --------------------------------------------------------------------------- #
# 7. Zhipu (Z.ai) -- GLM-5.3 model card
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: one Markdown table, header ["Benchmark", "GLM-5.3", ...],
# cells are bare percentage points.  "(w/ fallback)" is an inclusion condition,
# not the plain Fable 5 score, so it is its own effort/condition variant.
# "ExploitGym (2h / 6h)" prints a pair and GDPval-AA prints an Elo -> neither
# is a bounded rate and neither is configured.
_ZHIPU_GLM_53 = _models({
    "GLM-5.3": _model("GLM-5.3", "Zhipu", "2026-09-16"),
    "GLM-5.2": _model("GLM-5.2", "Zhipu", "2026-07-28"),
    "Kimi K3": _model("Kimi-K3", "Moonshot", "2026-09-09"),
    "DeepSeek-V4 Pro-0813": _model("DeepSeek-V4-Pro", "DeepSeek", "2026-08-13"),
    "Qwen3.8-Max": _model(QWEN_38_MAX, "Alibaba", "2026-09-02"),
    "Opus 4.8": _model(CLAUDE_OPUS_48, "Anthropic", "2026-07-14"),
    "Fable 5 (w/ fallback)": _model("Claude Fable 5 (fallback)", "Anthropic", "2026-06-08"),
    "GPT-5.6 Sol": _model(GPT_56_SOL, "OpenAI", "2026-08-04"),
})

# --------------------------------------------------------------------------- #
# 8. MiniMax -- M2.5 model card
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: one Markdown table, header ["Benchmark", "MiniMax-M2.5",
# ...], bare percentage points.  "GPT-5.2 (thinking)" is an effort variant and
# is registered as such rather than merged with plain GPT-5.2.
_MINIMAX_M25 = _models({
    "MiniMax-M2.5": _model("MiniMax-M2.5", "MiniMax", "2026-04-23"),
    "MiniMax-M2.1": _model("MiniMax-M2.1", "MiniMax", ""),
    "Claude Sonnet 4.5": _model("Claude Sonnet 4.5", "Anthropic", "2025-09-29"),
    "Claude Opus 4.5": _model("Claude Opus 4.5", "Anthropic", "2025-11-24"),
    "Claude Opus 4.6": _model("Claude Opus 4.6", "Anthropic", "2026-02-05"),
    "Gemini 3 Pro": _model("Gemini 3 Pro", "Google", "2025-11-18"),
    "GPT-5.2 (thinking)": _model("GPT-5.2 (thinking)", "OpenAI", "2025-12-11"),
})

# --------------------------------------------------------------------------- #
# 9. Mistral -- Mistral Small 3.1 model card
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: five Markdown tables with models as ROWS
# (header ["Model", "MMLU", ...]); cells carry an explicit "%" sign.
# "MM MT Bench" prints a 0-10 score -> not a bounded rate, not configured.
_MISTRAL_SMALL_31 = _models({
    "Small 3.1 24B Base": _model("Mistral-Small-3.1-24B-Base", "Mistral", "2025-03-17"),
    "Small 3.1 24B Instruct": _model("Mistral-Small-3.1", "Mistral", "2025-03-17"),
    "Gemma 3 27B PT": _model("Gemma-3-27B-PT", "Google", "2025-03-12"),
    "Gemma 3 27B IT": _model("Gemma-3-27B-it", "Google", "2025-03-12"),
    "GPT4o Mini": _model("GPT-4o mini", "OpenAI", "2024-07-18"),
    "Claude 3.5 Haiku": _model("Claude 3.5 Haiku", "Anthropic", "2024-10-22"),
    "Cohere Aya-Vision 32B": _model("Aya-Vision-32B", "Cohere", ""),
})

# --------------------------------------------------------------------------- #
# 5. DeepSeek -- official model card (Hugging Face, deepseek-ai org)
# --------------------------------------------------------------------------- #
# Verified 2026-12-07 (README.md resolved from the deepseek-ai repository that
# the official release note links to).  Markdown tables; the vendor's own
# comparison columns name competitor variants ("Opus-4.6 Max", "K2.6
# Thinking", ...) that cannot be resolved to a single canonical model column
# and are therefore left unregistered.  Metrics printed in the label
# parentheses, e.g. "GPQA Diamond (Pass@1)".
_DEEPSEEK_V4_CARD = _models({
    "DS-V4-Pro Max": _model(DS_V4_PRO_MAX, "DeepSeek", "2026-04-24"),
    "V4-Pro Max": _model(DS_V4_PRO_MAX, "DeepSeek", "2026-04-24"),
    "V4-Pro High": _model("DeepSeek-V4-Pro-High", "DeepSeek", "2026-08-13"),
    "V4-Pro Non-Think": _model("DeepSeek-V4-Pro-Non-Think", "DeepSeek", "2026-08-13"),
    "V4-Flash Max": _model("DeepSeek-V4-Flash-Max", "DeepSeek", "2026-04-24"),
    "V4-Flash High": _model("DeepSeek-V4-Flash-High", "DeepSeek", "2026-04-24"),
    "V4-Flash Non-Think": _model("DeepSeek-V4-Flash-Non-Think", "DeepSeek", "2026-04-24"),
    "DeepSeek-V4-Pro": _model("DeepSeek-V4-Pro", "DeepSeek", "2026-04-24"),
    "DeepSeek-V4-Flash": _model("DeepSeek-V4-Flash", "DeepSeek", "2026-04-24"),
    "DeepSeek-V3.2-Base": _model("DeepSeek-V3.2-Base", "DeepSeek", "2025-12-01"),
    "DeepSeek-V4-Pro-Base": _model("DeepSeek-V4-Pro-Base", "DeepSeek", "2026-04-24"),
    "DeepSeek-V4-Flash-Base": _model("DeepSeek-V4-Flash-Base", "DeepSeek", "2026-04-24"),
})

# --------------------------------------------------------------------------- #
# 6. Alibaba / Qwen -- official model card of Qwen3.8-Max
# --------------------------------------------------------------------------- #
# Verified 2026-12-07: the README publishes its benchmark table as inline HTML
# inside Markdown (``format="markdown"`` still feeds the HTML table parser).
# Header row is ("", "Opus 4.8", "Fable 5", "GPT 5.6 Sol (max)", "Qwen3.7-Max",
# "Qwen3.8-Max"); category rows use colspan and are expanded as repeated label
# text, which is not in ``benchmarks`` and therefore dropped.  Cells are bare
# percentage points ("84.6") -> bare_percent.  FrontierSWE is the benchmark's
# official leaderboard MEAN@5 (footnote 6), so its row is aliased to the
# shared protocol; every other row stays Qwen-source scoped because the
# harnesses differ ("Evaluated with the Claude Code harness").
_QWEN_38_MAX_CARD = _models({
    "Qwen3.8-Max": _model(QWEN_38_MAX, "Alibaba", "2026-09-02"),
    "Qwen3.7-Max": _model(QWEN_37_MAX, "Alibaba", ""),
    "Opus 4.8": _model(CLAUDE_OPUS_48, "Anthropic", "2026-07-14"),
    "Fable 5": _model(CLAUDE_FABLE_5, "Anthropic", "2026-06-08"),
    "GPT 5.6 Sol (max)": _model(GPT_56_SOL, "OpenAI", "2026-08-04"),
})


def qwen_blog_source(path: str, model: str, published_date: str = '') -> dict:
    from urllib.parse import urlencode

    return {'id': 'qwen_blog_' + path.replace('-', '_'), 'vendor': 'Alibaba',
            'url': 'https://qwen.ai/blog?' + urlencode({'id': path}),
            'fetch_url': 'https://qwen.ai/api/v2/article/?' + urlencode({'language': 'en-US', 'path': path, 'type': 'qwen_ai'}),
            'format': 'qwen_article', 'article_path': path, 'dynamic': True,
            'primary_model': model, 'discovered_date': published_date}


REPORT_SOURCES: tuple[dict, ...] = (
    {**qwen_blog_source('qwen4-max', 'Qwen4-Max', '2026-11-16'),
     'models': {'qwen4-max': _model('Qwen4-Max', 'Alibaba', '2026-11-16'),
                'qwen3.8-max': _model('Qwen3.8-Max', 'Alibaba', '')},
     'score_units': {'Work360': 'percent'},
     'raster_figures': ('https://img.alicdn.com/imgextra/i3/O1CN01d8WOyjWDWEKAxlwO_!!6000000007934-2-tps-5400-3600.png',)},
    # ------------------------------------------------------------------ #
    # OpenAI
    # ------------------------------------------------------------------ #
    {
        "id": "openai_gpt_5_6",
        "vendor": "OpenAI",
        "url": "https://openai.com/index/gpt-5-6/",
        "models": _OPENAI_GPT_56,
        "benchmark_headers": _labels("Eval"),
        "benchmarks": _labels(
            "Agents' Last Exam",
            "Big Finance Bench",
            "Artificial Analysis Coding Agent Index v1.1",
            "SWE-Bench Pro",
            "DeepSWE v1.1",
            "Terminal-Bench 2.1",
            "GeneBench Pro",
            "LifeSciBench",
            "HealthBench Professional",
            "OSWorld 2.0",
            "BrowseComp",
            "BenchCAD",
            "BenchCAD (python tool)",
            "Capture-the-Flag Challenges",
            "SEC-Bench Pro",
            "ExploitBench",
            "ExploitGym",
            "KernelGen 1P",
            "NanoGPT",
            "PostTrainBench Lite",
            "RSI Index",
            "MMMU Pro (no tools)",
            "MMMU Pro (with tools)",
            "gdp.pdf",
            "GPQA Diamond",
            "FrontierMath Tier 1-3 (v2)",
            "FrontierMath Tier 4 (v2)",
            "AutomationBench",
            "Toolathlon",
            "OpenAI MRCR v2 8-needle 256K-512K",
            "OpenAI MRCR v2 8-needle 512K-1M",
            "GraphWalks BFS 256k f1",
            "GraphWalks BFS 1mil f1",
            "ARC-AGI-3",
        ),
        "note": (
            "Verified 2026-12-07. 11 HTML tables, <th> model columns. "
            "Elo/index figures and '(Internal)' rows excluded."
        ),
    },
    # ------------------------------------------------------------------ #
    # Anthropic
    # ------------------------------------------------------------------ #
    {
        "id": "anthropic_claude_opus_5_5",
        "vendor": "Anthropic",
        "url": "https://www.anthropic.com/claude-opus-5-5",
        "models": _ANTHROPIC_OPUS_55,
        "score_qualifiers": ("with tools", "partial"),
        "benchmark_labels": {
            "Agentic codingTerminal-Bench 4.0\u00b9": "Terminal-Bench 4.0",
            "Agentic codingFrontierCode v1.1 (Main)": "FrontierCode v1.1 (Main)",
            "Agentic codingCursorBench 4.0": "CursorBench 4.0",
            "Business workflowsAutomationBench\u00b2": "AutomationBench",
            "Multidisciplinary reasoningHumanity's Last Exam": "Humanity's Last Exam",
            "Agentic scientific researchTerminal-Bench-Science 0.1\u00b3": "Terminal-Bench-Science 0.1",
            "Computer useOSWorld 2.1": "OSWorld 2.1",
            "Visual chart recognitionChartography": "Chartography",
        },
        "note": (
            "Verified 2026-12-07. Single HTML table; category+benchmark spans "
            "concatenate into the label. Elo rows excluded."
        ),
    },
    {
        "id": "anthropic_claude_haiku_5_5",
        "vendor": "Anthropic",
        "url": "https://www.anthropic.com/claude-haiku-5-5",
        "models": _ANTHROPIC_HAIKU_55,
        "score_qualifiers": ("Offline subset", "no tools", "with tools", "Xhigh"),
        "benchmark_labels": {
            "Computer useOSWorld 2.1": "OSWorld 2.1",
            "Multidisciplinary reasoningHumanity\u2019s Last Exam": "Humanity's Last Exam",
            "Agentic codingTerminal-Bench 4.0": "Terminal-Bench 4.0",
            "Agentic codingFrontierCode 1.1 (Main)": "FrontierCode 1.1 (Main)",
            "Visual reasoningChartography": "Chartography",
        },
        "note": (
            "Verified 2026-12-07. HLE prints no-tools and with-tools rows "
            "separately; both registered. Elo rows excluded."
        ),
    },
    {
        "id": "anthropic_claude_fable_5_2",
        "vendor": "Anthropic",
        "url": "https://www.anthropic.com/claude-fable-and-mythos-5-2",
        "models": _ANTHROPIC_FABLE_52,
        "benchmarks": _labels(
            "Agentic codingFrontierCode 2.0",
            "Agentic codingFrontierSWE v2",
            "Business workflowsAutomationBench",
            "Agentic scientific researchTerminal-Bench-Science 0.1",
            "CybersecurityCyScenarioBench",
            "CybersecurityCVE Rediscovery",
            "Protein designDe novo binder design (24 hr)",
            "Agentic searchWANDR (relaxed score)",
            "Computer useOSWorld 2.1 (offline set, partial)",
            "RoboticsRoboDojo Sim",
            "Knowledge workRemote Labor Index (RLI)",
            "Multidisciplinary reasoningHumanity\u2019s Last Exam (with tools)",
            "Visual chart recognitionChartography (no tools)",
        ),
        "bare_percent": _labels("Protein designDe novo binder design (24 hr)"),
        "note": (
            "Verified 2026-12-07. 30-row table; effort-tagged cells are dropped "
            "by the parser. 'Protein design De novo binder design (24 hr)' "
            "prints bare values."
        ),
    },
    # ------------------------------------------------------------------ #
    # DeepSeek
    # ------------------------------------------------------------------ #
    {
        "id": "deepseek_v4_model_card",
        "vendor": "DeepSeek",
        "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/resolve/main/README.md",
        "format": "markdown",
        "models": _DEEPSEEK_V4_CARD,
        "benchmarks": _labels(
            # base-model pretraining table (zero-shot / few-shot, no % sign)
            "AGIEval (EM)", "MMLU (EM)", "MMLU-Redux (EM)", "MMLU-Pro (EM)",
            "MMMLU (EM)", "C-Eval (EM)", "CMMLU (EM)", "MultiLoKo (EM)",
            "Simple-QA verified (EM)", "SuperGPQA (EM)", "FACTS Parametric (EM)",
            "TriviaQA (EM)", "BBH (EM)", "DROP (F1)", "HellaSwag (EM)",
            "WinoGrande (EM)", "CLUEWSC (EM)", "BigCodeBench (Pass@1)",
            "HumanEval (Pass@1)", "GSM8K (EM)", "MATH (EM)", "MGSM (EM)",
            "CMath (EM)", "LongBench-V2 (EM)",
            # reasoning / agentic tables (instruction-tuned models)
            "Chinese-SimpleQA (Pass@1)", "GPQA Diamond (Pass@1)",
            "HLE (Pass@1)", "LiveCodeBench (Pass@1)",
            "HMMT 2026 Feb (Pass@1)", "IMOAnswerBench (Pass@1)",
            "Apex (Pass@1)", "Apex Shortlist (Pass@1)", "MRCR 1M (MMR)",
            "CorpusQA 1M (ACC)", "Terminal Bench 2.0 (Acc)",
            "SWE Verified (Resolved)", "SWE Pro (Resolved)",
            "SWE Multilingual (Resolved)", "BrowseComp (Pass@1)",
            "HLE w/ tools (Pass@1)", "MCPAtlas Public (Pass@1)",
            "MCPAtlas (Pass@1)", "Toolathlon (Pass@1)",
        ),
        "bare_percent": _labels(
            "AGIEval (EM)", "MMLU (EM)", "MMLU-Redux (EM)", "MMLU-Pro (EM)",
            "MMMLU (EM)", "C-Eval (EM)", "CMMLU (EM)", "MultiLoKo (EM)",
            "Simple-QA verified (EM)", "SuperGPQA (EM)", "FACTS Parametric (EM)",
            "TriviaQA (EM)", "BBH (EM)", "DROP (F1)", "HellaSwag (EM)",
            "WinoGrande (EM)", "CLUEWSC (EM)", "BigCodeBench (Pass@1)",
            "HumanEval (Pass@1)", "GSM8K (EM)", "MATH (EM)", "MGSM (EM)",
            "CMath (EM)", "LongBench-V2 (EM)", "Chinese-SimpleQA (Pass@1)",
            "GPQA Diamond (Pass@1)", "HLE (Pass@1)", "LiveCodeBench (Pass@1)",
            "HMMT 2026 Feb (Pass@1)", "IMOAnswerBench (Pass@1)",
            "Apex (Pass@1)", "Apex Shortlist (Pass@1)", "MRCR 1M (MMR)",
            "CorpusQA 1M (ACC)", "Terminal Bench 2.0 (Acc)",
            "SWE Verified (Resolved)", "SWE Pro (Resolved)",
            "SWE Multilingual (Resolved)", "BrowseComp (Pass@1)",
            "HLE w/ tools (Pass@1)", "MCPAtlas Public (Pass@1)",
            "MCPAtlas (Pass@1)", "Toolathlon (Pass@1)",
        ),
        "benchmark_headers": _labels("Benchmark (Metric)"),
        "tables": (2, 5),
        "note": (
            "Verified 2026-12-07. Markdown model card (README) of the repository "
            "linked from the official release note; publisher = DeepSeek. "
            "Dimension header is 'Benchmark (Metric)'. Tables by ordinal: 2 = "
            "base-model few-shot table, 5 = reasoning-mode comparison. Cells are "
            "bare percentage points; '-' marks a missing result. The "
            "'DS-V4-Pro Max vs Frontier Models' table names competitor variants "
            "(Opus-4.6 Max, K2.6 Thinking, GLM-5.1 Thinking) that do not resolve "
            "to one canonical column and is left unregistered."
        ),
    },
    # ------------------------------------------------------------------ #
    # Alibaba (Qwen)
    # ------------------------------------------------------------------ #
    {
        "id": "qwen_3_8_max_model_card",
        "vendor": "Alibaba",
        "url": "https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/resolve/main/README.md",
        "format": "markdown",
        "models": _QWEN_38_MAX_CARD,
        "benchmarks": _labels(
            "Terminal Bench 2.1", "SWE-bench Pro", "DeepSWE 1.1",
            "NL2Repo-Bench", "FrontierSWE", "MLS-Bench-Lite", "PaperBench",
            "AndroidBench", "SkillsBench", "QwenSWEBench", "QwenQoderBench",
            "Automation-Bench", "WideSearch", "CoWorkBench",
            "GPQA Diamond", "AIME 2026", "HMMT 2026 Feb", "HLE",
            "LiveCodeBench", "Codeforces", "Apex", "IMOAnswerBench",
            "MMLU-Pro", "SuperGPQA", "SimpleQA-Verified",
        ),
        "bare_percent": _labels(
            "Terminal Bench 2.1", "SWE-bench Pro", "DeepSWE 1.1",
            "NL2Repo-Bench", "FrontierSWE", "MLS-Bench-Lite", "PaperBench",
            "AndroidBench", "SkillsBench", "QwenSWEBench", "QwenQoderBench",
            "Automation-Bench", "WideSearch", "CoWorkBench",
            "GPQA Diamond", "AIME 2026", "HMMT 2026 Feb", "HLE",
            "LiveCodeBench", "Codeforces", "Apex", "IMOAnswerBench",
            "MMLU-Pro", "SuperGPQA", "SimpleQA-Verified",
        ),
        "note": (
            "Verified 2026-12-07. Benchmark table is inline HTML inside the "
            "Markdown README; cells are bare percentage points. Category rows "
            "(colspan) are excluded by the allowlist. Every row stays "
            "Qwen-source scoped: the card evaluates Qwen models with its own "
            "harness, so its numbers are not pooled with other publications."
        ),
    },
    # ------------------------------------------------------------------ #
    # Zhipu
    # ------------------------------------------------------------------ #
    {
        "id": "zhipu_glm_5_3_model_card",
        "vendor": "Zhipu",
        "url": "https://huggingface.co/zai-org/GLM-5.3/resolve/main/README.md",
        "format": "markdown",
        "models": _ZHIPU_GLM_53,
        "benchmarks": _labels(
            "Terminal Bench 2.1",
            "Terminal Bench 3.0",
            "DeepSWE (v1.1)",
            "NL2Repo",
            "ProgramBench (Almost Solved)",
            "FrontierSWE",
            "SWE-Marathon (v1.1)",
            "PostTrainBench",
            "CyberGym",
            "ExploitBench",
            "Toolathlon Verified",
            "AutomationBench (v1.0.6)",
            "Agents' Last Exam (ALE-CLI)",
            "HLE w/ Tools",
        ),
        "bare_percent": _labels(
            "Terminal Bench 2.1",
            "Terminal Bench 3.0",
            "DeepSWE (v1.1)",
            "NL2Repo",
            "ProgramBench (Almost Solved)",
            "FrontierSWE",
            "SWE-Marathon (v1.1)",
            "PostTrainBench",
            "CyberGym",
            "ExploitBench",
            "Toolathlon Verified",
            "AutomationBench (v1.0.6)",
            "Agents' Last Exam (ALE-CLI)",
            "HLE w/ Tools",
        ),
        "note": (
            "Verified 2026-12-07. One Markdown table, bare percentage points. "
            "GDPval-AA (Elo) and 'ExploitGym (2h / 6h)' (two numbers per cell) "
            "are not configured."
        ),
    },
    # ------------------------------------------------------------------ #
    # MiniMax
    # ------------------------------------------------------------------ #
    {
        "id": "minimax_m2_5_model_card",
        "vendor": "MiniMax",
        "url": "https://huggingface.co/MiniMaxAI/MiniMax-M2.5/resolve/main/README.md",
        "format": "markdown",
        "models": _MINIMAX_M25,
        "benchmarks": _labels(
            "AIME25", "GPQA-D", "HLE w/o tools", "SciCode", "IFBench", "AA-LCR",
        ),
        "bare_percent": _labels(
            "AIME25", "GPQA-D", "HLE w/o tools", "SciCode", "IFBench", "AA-LCR",
        ),
        "note": (
            "Verified 2026-12-07. One Markdown table of six aggregate scores, "
            "bare percentage points."
        ),
    },
    # ------------------------------------------------------------------ #
    # Mistral
    # ------------------------------------------------------------------ #
    {
        "id": "mistral_small_3_1_model_card",
        "vendor": "Mistral",
        "url": (
            "https://huggingface.co/mistralai/"
            "Mistral-Small-3.1-24B-Instruct-2503/resolve/main/README.md"
        ),
        "format": "markdown",
        "models": _MISTRAL_SMALL_31,
        "benchmarks": _labels(
            "MMLU (5-shot)", "MMLU Pro (5-shot CoT)", "TriviaQA",
            "GPQA Main (5-shot CoT)", "MMMU",
            "MMLU", "MATH", "GPQA Diamond (5-shot CoT )", "MBPP", "HumanEval",
            "SimpleQA (TotalAcc)",
            "MMMU PRO", "Mathvista", "ChartQA", "DocVQA", "AI2D",
            "Average", "European", "East Asian", "Middle Eastern",
            "LongBench v2", "RULER 32K", "RULER 128K",
        ),
        "note": (
            "Verified 2026-12-07. Models as rows across five tables; cells "
            "carry an explicit '%'. 'MM MT Bench' (0-10 score) is not "
            "configured."
        ),
    },
    *ADDITIONAL_REPORTS,
)