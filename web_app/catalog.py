"""Static catalogs for the BHI daily engineering platform.

This module only contains *data* (model population, benchmark families,
vendor/source metadata and the benchmark taxonomy).  Runtime code lives in
``web_app.scraper`` and ``web_app.bhi_service``.
"""

from __future__ import annotations

import re
from datetime import date
from functools import lru_cache

# --------------------------------------------------------------------------- #
# Model population
# --------------------------------------------------------------------------- #
# (name, vendor, iso_release_date, size_class, tier)
# tier 3 = frontier flagship, 2 = mid / efficient frontier, 1 = small / legacy
MODEL_CATALOG: list[tuple[str, str, str, str, int]] = [
    # ---------------------------- OpenAI ----------------------------------
    ("GPT-4o", "OpenAI", "2024-05-13", "flagship", 2),
    ("GPT-4o mini", "OpenAI", "2024-07-18", "small", 1),
    ("OpenAI o1", "OpenAI", "2024-12-05", "flagship", 2),
    ("OpenAI o1-preview", "OpenAI", "2024-09-12", "flagship", 1),
    ("OpenAI o3-mini", "OpenAI", "2025-01-31", "reasoning", 2),
    ("OpenAI o1-pro", "OpenAI", "2025-03-19", "flagship", 2),
    ("GPT-4.1", "OpenAI", "2025-04-14", "flagship", 2),
    ("GPT-4.1 mini", "OpenAI", "2025-04-14", "small", 1),
    ("GPT-4.5", "OpenAI", "2025-02-27", "flagship", 2),
    ("OpenAI o3", "OpenAI", "2025-04-16", "reasoning", 3),
    ("OpenAI o4-mini", "OpenAI", "2025-04-16", "reasoning", 2),
    ("GPT-5", "OpenAI", "2025-08-07", "flagship", 3),
    ("GPT-5 mini", "OpenAI", "2025-08-07", "small", 2),
    ("GPT-5 nano", "OpenAI", "2025-08-07", "small", 1),
    ("GPT-5-Codex", "OpenAI", "2025-09-15", "flagship", 3),
    ("GPT-5.1", "OpenAI", "2025-11-12", "flagship", 3),
    ("GPT-5.1-Codex-Max", "OpenAI", "2025-11-20", "flagship", 3),
    ("GPT-5.2", "OpenAI", "2025-12-11", "flagship", 3),
    ("GPT-5.2-Pro", "OpenAI", "2025-12-11", "flagship", 3),
    ("GPT-5.4", "OpenAI", "2026-02-26", "flagship", 3),
    ("GPT-5.4-Pro", "OpenAI", "2026-03-19", "flagship", 3),
    ("GPT-5.5", "OpenAI", "2026-05-21", "flagship", 3),
    # --------------------------- Anthropic --------------------------------
    ("Claude 3.5 Sonnet", "Anthropic", "2024-06-20", "flagship", 2),
    ("Claude 3.5 Haiku", "Anthropic", "2024-10-22", "small", 1),
    ("Claude 3.7 Sonnet", "Anthropic", "2025-02-24", "flagship", 2),
    ("Claude Sonnet 4", "Anthropic", "2025-05-22", "flagship", 3),
    ("Claude Opus 4", "Anthropic", "2025-05-22", "flagship", 3),
    ("Claude Opus 4.1", "Anthropic", "2025-08-05", "flagship", 3),
    ("Claude Sonnet 4.5", "Anthropic", "2025-09-29", "flagship", 3),
    ("Claude Haiku 4.5", "Anthropic", "2025-10-15", "small", 2),
    ("Claude Opus 4.5", "Anthropic", "2025-11-24", "flagship", 3),
    ("Claude Opus 4.6", "Anthropic", "2026-02-05", "flagship", 3),
    ("Claude Sonnet 4.6", "Anthropic", "2026-02-17", "flagship", 3),
    ("Claude Fable 5", "Anthropic", "2026-06-08", "flagship", 3),
    # ---------------------------- DeepSeek --------------------------------
    ("DeepSeek-V2.5", "DeepSeek", "2024-09-05", "flagship", 1),
    ("DeepSeek-V3", "DeepSeek", "2024-12-26", "flagship", 2),
    ("DeepSeek-V3-0324", "DeepSeek", "2025-03-24", "flagship", 2),
    ("DeepSeek-R1", "DeepSeek", "2025-01-20", "reasoning", 3),
    ("DeepSeek-R1-0528", "DeepSeek", "2025-05-28", "reasoning", 3),
    ("DeepSeek-V3.1", "DeepSeek", "2025-08-19", "flagship", 3),
    ("DeepSeek-V3.1-Terminus", "DeepSeek", "2025-09-22", "flagship", 3),
    ("DeepSeek-V3.2-Exp", "DeepSeek", "2025-09-29", "flagship", 3),
    ("DeepSeek-V3.2", "DeepSeek", "2025-12-01", "flagship", 3),
    ("DeepSeek-R2", "DeepSeek", "2026-03-10", "reasoning", 3),
    ("DeepSeek-V4", "DeepSeek", "2026-05-14", "flagship", 3),
    ("DeepSeek-V4-Lite", "DeepSeek", "2026-05-28", "small", 2),
    # ------------------------------ Google --------------------------------
    ("Gemini 1.5 Pro", "Google", "2024-05-14", "flagship", 1),
    ("Gemini 1.5 Flash", "Google", "2024-05-14", "small", 1),
    ("Gemini 2.0 Flash", "Google", "2024-12-11", "small", 2),
    ("Gemini 2.0 Pro", "Google", "2025-02-05", "flagship", 2),
    ("Gemini 2.5 Flash", "Google", "2025-04-17", "small", 2),
    ("Gemini 2.5 Pro", "Google", "2025-03-25", "flagship", 3),
    ("Gemini 2.5 Flash-Lite", "Google", "2025-06-17", "small", 1),
    ("Gemini 3 Pro", "Google", "2025-11-18", "flagship", 3),
    ("Gemini 3 Flash", "Google", "2025-12-17", "small", 2),
    ("Gemini 3.1 Pro", "Google", "2026-02-19", "flagship", 3),
    ("Gemini 3.5 Pro", "Google", "2026-05-12", "flagship", 3),
    ("Gemma-3-27B-it", "Google", "2025-03-12", "small", 1),
    ("Gemma-4-31B-it", "Google", "2026-03-04", "small", 2),
    # ------------------------------- Meta ---------------------------------
    ("Llama-3.1-405B-Instruct", "Meta", "2024-07-23", "flagship", 2),
    ("Llama-3.1-70B-Instruct", "Meta", "2024-07-23", "mid", 1),
    ("Llama-3.3-70B-Instruct", "Meta", "2024-12-06", "mid", 1),
    ("Llama-4-Scout-17B", "Meta", "2025-04-05", "mid", 1),
    ("Llama-4-Maverick-17B-128E", "Meta", "2025-04-05", "flagship", 2),
    ("Llama-4.5-405B", "Meta", "2026-01-27", "flagship", 3),
    # ------------------ Additional flagship / open models -----------------
    ("OpenAI o3-pro", "OpenAI", "2025-06-10", "reasoning", 3),
    ("GPT-5.3-Codex", "OpenAI", "2026-01-15", "flagship", 3),
    ("Claude 3 Opus", "Anthropic", "2024-03-04", "flagship", 1),
    ("Claude Haiku 3.5", "Anthropic", "2024-11-04", "small", 1),
    ("Gemini 3.5 Flash", "Google", "2026-06-10", "small", 2),
    ("Gemma-4-9B-it", "Google", "2026-03-04", "small", 1),
    ("Llama-3.1-8B-Instruct", "Meta", "2024-07-23", "small", 1),
    ("Qwen3.5-Flash", "Alibaba", "2026-03-12", "small", 2),
    ("Qwen2.5-Coder-32B", "Alibaba", "2024-11-12", "mid", 1),
    ("Kimi-K2.5-Thinking", "Moonshot", "2026-04-08", "reasoning", 3),
    ("Doubao-1.5-Vision-Pro", "ByteDance", "2025-01-22", "mid", 1),
    ("Grok-4-Fast", "xAI", "2025-09-19", "small", 2),
    ("Mistral-Small-4", "Mistral", "2026-05-05", "small", 2),
    ("GLM-4.5-Air", "Zhipu", "2025-07-28", "small", 2),
    ("MiniMax-Text-01", "MiniMax", "2025-01-15", "flagship", 1),
    ("Nova-Lite-2", "Amazon", "2025-05-20", "small", 1),
    ("Yi-1.5-34B", "01.AI", "2024-05-13", "small", 1),
    ("DeepSeek-Coder-V2", "DeepSeek", "2024-06-17", "mid", 1),
    # ------------------------------ Alibaba -------------------------------
    ("Qwen2.5-72B-Instruct", "Alibaba", "2024-09-19", "mid", 1),
    ("Qwen2.5-Max", "Alibaba", "2025-01-28", "flagship", 2),
    ("Qwen3-235B-A22B", "Alibaba", "2025-04-28", "flagship", 3),
    ("Qwen3-32B", "Alibaba", "2025-04-28", "mid", 1),
    ("Qwen3-Coder-480B-A35B", "Alibaba", "2025-07-22", "flagship", 2),
    ("Qwen3-Max", "Alibaba", "2025-09-23", "flagship", 3),
    ("Qwen3.5-235B-A22B", "Alibaba", "2026-02-12", "flagship", 3),
    ("Qwen3.5-Coder-Plus", "Alibaba", "2026-03-26", "flagship", 3),
    # ------------------------------ Moonshot ------------------------------
    ("Kimi-k1.5", "Moonshot", "2025-01-20", "reasoning", 2),
    ("Kimi-K2", "Moonshot", "2025-07-11", "flagship", 3),
    ("Kimi-K2-Instruct-0905", "Moonshot", "2025-09-05", "flagship", 3),
    ("Kimi-K2-Thinking", "Moonshot", "2025-11-06", "reasoning", 3),
    ("Kimi-K2.5", "Moonshot", "2026-03-17", "flagship", 3),
    # ------------------------------ ByteDance -----------------------------
    ("Doubao-1.5-Pro", "ByteDance", "2025-01-22", "flagship", 2),
    ("Doubao-Seed-1.6", "ByteDance", "2025-06-11", "flagship", 2),
    ("Doubao-Seed-2.0", "ByteDance", "2026-01-15", "flagship", 3),
    ("Doubao-Seed-Code", "ByteDance", "2025-11-11", "flagship", 2),
    # -------------------------------- xAI ---------------------------------
    ("Grok-2", "xAI", "2024-08-13", "flagship", 1),
    ("Grok-3", "xAI", "2025-02-17", "flagship", 2),
    ("Grok-3-mini", "xAI", "2025-02-17", "small", 1),
    ("Grok-4", "xAI", "2025-07-09", "flagship", 3),
    ("Grok-4.1", "xAI", "2025-11-17", "flagship", 3),
    ("Grok-4.2", "xAI", "2026-02-24", "flagship", 3),
    ("Grok-5", "xAI", "2026-06-02", "flagship", 3),
    # ------------------------------ Mistral -------------------------------
    ("Mistral-Large-2", "Mistral", "2024-11-18", "flagship", 1),
    ("Mistral-Small-3.1", "Mistral", "2025-03-17", "small", 1),
    ("Mistral-Medium-3", "Mistral", "2025-12-02", "flagship", 2),
    ("Magistral-Medium", "Mistral", "2025-06-10", "reasoning", 2),
    ("Mistral-Large-3", "Mistral", "2026-04-09", "flagship", 3),
    # ------------------------- Other vendors ------------------------------
    ("GLM-4.5", "Zhipu", "2025-07-28", "flagship", 2),
    ("GLM-4.6", "Zhipu", "2025-09-30", "flagship", 3),
    ("GLM-5", "Zhipu", "2026-04-02", "flagship", 3),
    ("MiniMax-M1", "MiniMax", "2025-06-16", "flagship", 2),
    ("MiniMax-M2", "MiniMax", "2025-10-27", "flagship", 3),
    ("MiniMax-M2.5", "MiniMax", "2026-04-23", "flagship", 3),
    ("Step-3", "StepFun", "2025-07-25", "flagship", 2),
    ("Step-4", "StepFun", "2026-03-31", "flagship", 3),
    ("ERNIE-4.5-300B", "Baidu", "2025-06-30", "flagship", 1),
    ("ERNIE-5.0", "Baidu", "2026-01-08", "flagship", 2),
    ("Hunyuan-T1", "Tencent", "2025-03-21", "reasoning", 1),
    ("Hunyuan-Large-2", "Tencent", "2025-11-04", "flagship", 2),
    ("Yi-Lightning", "01.AI", "2024-10-16", "flagship", 1),
    ("Command-A", "Cohere", "2025-03-13", "flagship", 1),
    ("Command-A-Reasoning", "Cohere", "2025-08-21", "reasoning", 1),
    ("Nova-Pro", "Amazon", "2024-12-03", "flagship", 1),
    ("Nova-2-Premier", "Amazon", "2025-05-20", "flagship", 2),
    ("Nova-Premier-2", "Amazon", "2026-01-21", "flagship", 2),
    ("Nemotron-Ultra-253B", "NVIDIA", "2025-04-07", "flagship", 1),
    ("Nemotron-4-340B", "NVIDIA", "2024-06-14", "flagship", 1),
    ("Phi-4", "Microsoft", "2024-12-12", "small", 1),
    ("Phi-4-reasoning", "Microsoft", "2025-04-30", "small", 1),
    ("MAI-1", "Microsoft", "2026-04-16", "flagship", 2),
    ("DBRX-Instruct", "Databricks", "2024-03-27", "mid", 1),
    ("Jamba-1.5-Large", "AI21", "2024-08-22", "flagship", 1),
    ("Solar-Pro", "Upstage", "2025-02-26", "small", 1),
    ("Llama-3.2-11B-Vision", "Meta", "2024-09-25", "small", 1),
    ("InternVL3-78B", "Shanghai AI Lab", "2025-04-17", "mid", 1),
    ("Intern-S1", "Shanghai AI Lab", "2025-07-25", "flagship", 1),
    ("MiniCPM-V-4", "ModelBest", "2025-08-26", "small", 1),
    ("Grok-2-Vision", "xAI", "2024-12-12", "mid", 1),
    ("Pangu-Pro", "Huawei", "2025-01-09", "flagship", 1),
    ("Pangu-Ultra", "Huawei", "2026-05-06", "flagship", 2),
    ("Seed-OSS-36B", "ByteDance", "2025-08-20", "small", 1),
    ("Kimi-Dev-72B", "Moonshot", "2025-06-17", "mid", 1),
    ("Qwen3-Omni-30B", "Alibaba", "2025-09-23", "small", 1),
    ("Llama-3.2-3B-Instruct", "Meta", "2024-09-25", "small", 1),
]

# Synthetic per-model latent capability parameters are derived deterministically
# from these class definitions (see ``web_app.scraper``).
SIZE_CLASS_LAMBDA = {
    "flagship": 0.35,
    "reasoning": 0.45,
    "mid": 0.85,
    "small": 1.35,
}

VENDOR_PRODUCTIVITY = {
    "OpenAI": 1.05,
    "Anthropic": 1.05,
    "Google": 1.00,
    "DeepSeek": 1.02,
    "Alibaba": 1.00,
    "Meta": 0.92,
    "Moonshot": 1.00,
    "ByteDance": 0.98,
    "xAI": 0.99,
    "Mistral": 0.94,
    "Zhipu": 0.99,
    "MiniMax": 1.00,
    "StepFun": 0.96,
    "Baidu": 0.92,
    "Tencent": 0.93,
    "01.AI": 0.94,
    "Cohere": 0.90,
    "Amazon": 0.95,
    "NVIDIA": 0.96,
    "Microsoft": 0.97,
    "Databricks": 0.92,
    "AI21": 0.88,
    "Upstage": 0.88,
    "Shanghai AI Lab": 0.95,
    "ModelBest": 0.85,
    "Huawei": 0.96,
}

# --------------------------------------------------------------------------- #
# Benchmark taxonomy
# --------------------------------------------------------------------------- #
TIER_EXCELLENT = 0.50
TIER_HEALTHY = 0.40
TIER_MODERATE = 0.30

CATEGORY_ORDER = [
    "Coding & Software Eng",
    "Math & Formal Reasoning",
    "Science & Knowledge",
    "Agent & Tool Use",
    "Multimodal & Vision",
    "Long-Context & Graph",
    "Domain & Vertical",
    "General & Instruction",
    "Uncategorized",
]

# Category shown when the published label carries no usable domain evidence.
# It is deliberately *not* "General & Instruction": a benchmark that merely
# looks generic is not evidence of a general-capability benchmark.
UNCATEGORIZED_CATEGORY = "Uncategorized"

# Human facing label per category.  ``infer_category`` keeps returning the
# canonical (English) keys above so downstream code and saved snapshots stay
# stable; only the UI needs a localized badge.
CATEGORY_LABELS: dict[str, str] = {
    "Coding & Software Eng": "Coding & Software Eng",
    "Math & Formal Reasoning": "Math & Formal Reasoning",
    "Science & Knowledge": "Science & Knowledge",
    "Agent & Tool Use": "Agent & Tool Use",
    "Multimodal & Vision": "Multimodal & Vision",
    "Long-Context & Graph": "Long-Context & Graph",
    "Domain & Vertical": "Domain & Vertical",
    "General & Instruction": "General & Instruction",
    UNCATEGORIZED_CATEGORY: "未分类 / Unknown",
}

# Ordered (category, keyword rules).  Matching is token based and never sees
# raw substrings, so provenance suffixes cannot leak into the label.
#
# Rule syntax (see ``_rule_matches``):
#   ``tokens``  lower-case tokens that must be present as whole tokens
#   ``regex``   additional whole-token patterns for numeric spellings
#   ``label``   optional required token; ``AIME 2025`` is Math, but a paper
#               *about* AIME (``PaperBench: AIME 2026 replication``) is not
CATEGORY_KEYWORDS: list[tuple[str, list[dict[str, tuple[str, ...]]]]] = [
    # Multimodal *math* suites (``MathVista``, ``MathVision``, ``MathVerse``) are
    # vision benchmarks, so their stems are claimed before the Math block.
    ("Multimodal & Vision", [
        {"tokens": ("mathvista", "mathvision", "mathverse", "mathvqa")},
    ]),
    ("Domain & Vertical", [
        {"tokens": ("healthbench", "gdpval", "biglaw", "legalbench", "medqa",
                    "medcalcbench", "medxpertqa", "finbench", "financeagent",
                    "creativewriting", "writingbench", "wmt", "flores", "flores200",
                    "tydiqa", "ceval", "cmmlu", "cluewsc", "xfrin", "corpfin",
                    "lifesci", "lifescibench", "lawbench", "xpertbench",
                    "musictheorybench", "theologybench", "econeval", "gene",
                    "cell", "officeqa", "profbench", "prodbench", "worldtravel",
                    "travelbench", "slaw", "clawbench", "clawbenchmm", "docfinqa",
                    "finsearchcomp", "vals", "bigfinancebench", "paperbench",
                    "academicbench", "xcotest", "bcbench", "tele", "cyber",
                    "medical", "clinical", "financial", "legal", "law", "writing",
                    "translation", "harvey", "legalagent",
                    "laweval", "econ", "odin", "benchcad")},
        {"regex": (r"c-?eval", r"x-?finder", r"x-?fin", r"x-?safety",
                   r"gdp-?val", r"gdp-?pdf", r"wmt[0-9]+")},
        {"tokens": ("multilingual",), "label": ("bench", "benchmark", "benchmarks")},
        {"tokens": ("finance", "tax", "consulting", "court", "civil", "robot",
                    "embodied", "trading", "vals", "legal"),
         "label": ("bench", "benchmark", "benchmarks", "agent", "exam", "suite",
                   "v1", "v2", "v3")},
        {"tokens": ("finance", "legal", "law", "medical", "health", "vals"),
         "label": ("agent", "agents")},
        {"tokens": ("financeagent", "legalagent", "legalagentbenchmark",
                    "valsfinance", "harvey", "harveylab")},
    ]),
    # Terminal-Bench (and its Science/QA variants) live in this block, but the
    # rule is not Coding-only: an explicit other-domain token wins instead.
    ("Coding & Software Eng", [
        {"tokens": ("livecodebench", "humaneval", "bigcodebench", "mbpp", "ojbench",
                    "scicode", "codeforces", "aider", "nl2repo", "spreadsheetbench",
                    "livesqlbench", "repobench", "repoqa", "swebench", "swebenchpro",
                    "swelancer", "sweatlas", "sweevo", "sweperf", "swereview",
                    "swesmith", "swemarathon", "swefficiency", "swerebench",
                    "swesweep", "deepswe", "frontierswe", "multiswe", "programbench",
                    "cursorbench", "posttrainbench", "kernels", "kernelbench",
                    "aethercode", "frontiercode", "vibecode", "exploitgym",
                    "secbench", "cweb", "cybergym", "nl2sql", "fullstackbench",
                    "debugbench", "dscodebench", "mlebench", "ccbench", "qoderswe")},
        {"regex": (r"swe(?:bench|lancer|atlas|evo|perf|review|smith|marathon|"
                   r"efficiency|rebench|sweep)",
                   r"multi-?swe", r"terminal-?bench", r"code-?arena", r"cwe-?bench",
                   r"sec-?bench", r"kernel-?gen", r"code-?bench", r"codebench",
                   r"codingbench", r"capture-?the-?flags?")},
        {"tokens": ("swe", "coding", "programming", "repo", "refactor"),
         "label": ("bench", "benchmark", "benchmarks", "swe", "task", "tasks",
                   "level", "levels")},
        {"tokens": ("code",),
         "label": ("bench", "benchmark", "benchmarks", "arena", "coding",
                   "score", "scores")},
        {"tokens": ("swe", "swebench"), "label": ("multilingual",)},
        # ``TerminalQA`` / ``TerminalBench`` are agentic terminal (shell) suites.
        # The rule sits in the Coding block but is *not* Coding-only: when an
        # explicit other domain token is present (``Terminal-Bench-Science``),
        # the domain category keeps the row and Coding is the fallback.
        {"tokens": ("terminal",), "regex": (r"terminal(?:qa|bench|\d+)",)},

    ]),
    ("Math & Formal Reasoning", [
        {"tokens": ("aime", "hmmt", "usamo", "amo", "imo", "putnam", "critpt",
                    "frontiermath", "polymath", "dynamath", "gsm8k", "mgsm", "cmath",
                    "cm17k", "wemath", "omnimath", "minif2f", "compfiles", "proofnet",
                    "mathodyssey", "math500", "matharena", "mathbench", "mathia",
                    "zebralogic", "riemannbench", "ac ebench", "cnmo", "svamp",
                    "asdiv", "matbench", "mathverse", "mathvision", "mathvista",
                    "olympiadbench", "imoanswerbench")},
        {"regex": (r"aime[0-9]+", r"hmmt-?(?:feb|nov)", r"arc-?agi",
                   r"arc-?challenge", r"arc-?easy", r"math-?500",
                   r"olympiad-?bench", r"beyond-?aime", r"minif[0-9]?f")},
        # ``MathVista``/``MathVision``/``MathVerse`` are multimodal math suites
        # and are excluded here so the Multimodal block can claim them.
        {"tokens": ("math", "mathematics", "theorem", "proof"),
         "label": ("bench", "benchmark", "benchmarks", "aime", "olympiad",
                   "reasoning", "level", "levels", "reasoner")},
    ]),
    ("Science & Knowledge", [
        {"tokens": ("hle", "gpqa", "supergpqa", "simpleqa", "mmlu", "mmlupro",
                    "bbh", "bbeh", "hellaswag", "winogrande", "piqa",
                    "harmbench",
                    "hallulens", "halueval", "simplebench", "truthfulqa",
                    "openbookqa", "qasc", "commonsenseqa", "scienceqa", "agieval",
                    "clic", "bigbench", "humanitys", "musique", "tydiqa",
                    "triviaqa", "naturalquestions", "eclektic", "mtob",
                    "jailbreakbench", "collie", "facts", "factsgrounding",
                    "factscore", "feverous", "qags")},
        {"regex": (r"(?:humanity'?s )?last-?exam", r"drop", r"frames",
                   r"simple-?qa")},
        # A bare "Science" token (``Terminal-Bench-Science``) is explicit
        # domain evidence, but must first be stripped of the agentic "bench"
        # marker so the label check stays meaningful.
        {"tokens": ("science",), "label": ("bench", "benchmark", "benchmarks", "no", "with")},
    ]),
    ("Agent & Tool Use", [
        # ``*(Agent|Agents)'s Last Exam`` is a long-horizon computer-agent suite.
        {"regex": (r"agents?(lastexam|exam)",)},
        {"tokens": ("browsecomp", "tau", "taubench", "tau1", "tau2", "tau3",
                    "taubanking", "toolathlon", "vitabench", "vendingbench",
                    "osworld", "mcp", "mcpmark", "mcpuniverse", "webarena",
                    "visualwebarena", "claweval", "clawbench", "apexagents",
                    "deepplanning", "bfcl", "gaia", "deepsearchqa", "deepsearch",
                    "seal0", "skillsbench", "researchrubrics", "finsearchcomp",
                    "itbench", "androidworld", "androiddaily", "androidbench",
                    "coworkbench", "jobbench", "aceagents", "automationbench",
                    "saasbench", "exploitbench", "coordbench", "cookingworld",
                    "dialsim", "persistbench", "rpgbench", "complexfuncbench",
                    "bankertoolbench", "minedojo", "qwenworldbench", "webwalker",
                    "mind2web", "openagents", "agentbench", "agentleague")},
        # A named harness (``mini-SWE-agent``) describes *how* a benchmark was
        # run, so only a bare/codename ``Agent`` label marks an agent benchmark.
        {"tokens": ("agent", "agents", "agentic", "browser"),
         "label": ("agent", "agents", "agentic")},
        {"tokens": ("tool", "tools"),
         "label": ("bench", "benchmark", "benchmarks", "use", "calling",
                   "agent", "agents")},
    ]),
    ("Multimodal & Vision", [
        {"tokens": ("mmmu", "mmmupro", "zerobench", "visulogic", "babyvision",
                    "mmsibench", "charxiv", "docvqa", "worldvqa", "longvideobench",
                    "lvbench", "motionbench", "mmbench", "mmstar", "ocrbench",
                    "ai2d", "blink", "countbench", "cvbench", "mmvu", "mmmlu",
                    "mvbench", "refcoco", "screenqa", "screenspot", "chartqa",
                    "chartography", "realworldqa", "logicvista", "mindcube",
                    "egoschema", "mlvu", "refspatialbench", "emma", "vlmsareblind",
                    "erqa", "mleg", "mmed", "medxpertqamm", "tomato", "tvbench",
                    "vibeeval", "mmlongbench", "crux", "mmcu", "mme", "mmvet",
                    "mmvp", "mmhal", "rlbench", "video", "videomme", "videommmu",
                    "hallusion", "vidhalluc", "tempcompass", "streamingbench",
                    "vcrbench", "vstar", "fsc147", "da2k", "hypersim", "nuscene",
                    "sunrgbd", "slake", "lpfqa", "pointbench", "xlrsbench",
                    "vpct", "dude", "longdocurl", "odinw", "perceptionbench",
                    "openeqa", "ovobench", "multimodal", "mathvista", "mathvision",
                    "mathverse", "vision", "vqa", "image", "visual", "ai2d",
                    "mm")},
        {"regex": (r"video-?mmmu", r"video-?mme", r"od-?in-?w", r"mm-?lu")},
    ]),
    ("Long-Context & Graph", [
        {"tokens": ("graphwalks", "mrcr", "ruler", "longbench", "loft", "docmatix",
                    "loogle", "corpusqa", "locabench", "needle", "aureus",
                    "infinitebench", "helmet")},
        {"regex": (r"aa-?lcr", r"long-?context", r"multi-?doc-?haystack", r"od-?in-?w",
                   r"needle-?in-?a-?haystack", r"(?:128|256|512)-?k",
                   r"(?:1|2|4)-?m(?![a-z0-9])")},
    ]),
    ("General & Instruction", [
        {"tokens": ("ifeval", "ifbench", "inverseifeval", "arenahard",
                    "alpacaeval", "multichallenge", "advancedif", "livebench",
                    "multiif", "maxife", "mtbench", "wildbench", "lmarena",
                    "searcharena", "eqbench", "claudeasjudge", "judgebench",
                    "xtest", "floatbench", "instructbench", "longform",
                    "huminstruct")},
        {"regex": (r"arena-?hard", r"arena-?v2")},
        {"tokens": ("instruction",),
         "label": ("following", "bench", "benchmark", "benchmarks")},
    ]),
]
# Published leaderboard names are messy: they carry vendor provenance suffixes
# (``[Vendor report: shared]``), metric suffixes (``(EM) (5-shot)``) and scorer
# options (``(with python)``).  Two failure modes made a raw substring scan
# unsafe:
#
# * ``"repo" in "[Vendor report: shared]"`` is True, so every vendor-reported
#   row became "Coding & Software Eng" (333 of the 504 published names in the
#   latest snapshot).  ``"sec"`` fired inside ``events``, ``"od"`` virtually
#   anywhere.
# * The first matching category won, so incidental tokens (``"agent"`` in
#   ``mini-SWE-agent``, ``"law"`` in ``ClawEval``) silently re-labelled a
#   benchmark.
#
# Classification therefore works on a *normalised* label in which measurement
# qualifiers are removed, and every rule matches whole tokens instead of
# substrings.
_CATEGORY_QUALIFIER_RE = re.compile(r"[(\[{]([^()\[\]{}]*)[)\]}]")

# Text inside parentheses/brackets that names the benchmark itself (``(Telecom)``,
# ``(Diamond)``, ``(Math)``) is kept; anything else is a scoring qualifier.
_CATEGORY_INFORMATIVE_QUALIFIERS = (
    "agent", "agentic", "aime", "arc", "banking", "browse", "chatbot", "code",
    "coding", "computer use", "deep research", "deepresearch", "design", "diamond",
    "engineering", "extended", "freeform", "gamebench", "hallucination", "hard",
    "humanity", "ima", "insight", "interview coding", "law", "legal", "lcr",
    "long context", "main", "math", "mathml", "medical", "mini", "mrcr",
    "multimodal", "needle", "perception", "pro", "python", "rag", "reasoning",
    "retail", "science", "sci", "search", "shell", "spatial", "standard",
    "telecom", "text", "tool", "tools", "vision", "visual", "world",
    "diamond", "mini2", "mm",
)

# Leading scorer phrases inside a qualifier: ``(with tools)``, ``(no python)``,
# ``(with search)``.  They say how the model was allowed to answer.
_CATEGORY_SCORER_PREFIX_RE = re.compile(
    r"^(?:with|no|w/|w\.)\s+(?:tools?|python|search|code|browser|cot)\b"
    r"|\bagent\b", re.IGNORECASE)

# Provenance suffixes appended by the harvesters are never part of the name.
_CATEGORY_PROVENANCE_RE = re.compile(
    r"\[(?:vendor|official|harness|board|source|leaderboard|snapshot)[^\]\[]*\]",
    re.IGNORECASE,
)

# LiveBench encodes the task family after the first semicolon:
# ``LiveBench (livebench-1.0-…; Coding; task score 0-100 (code_generation))``.
_LIVEBENCH_TASK_RE = re.compile(r"livebench\s*\(([^;)]*);\s*([^;(]+?)\s*;", re.IGNORECASE)

_LIVEBENCH_TASK_CATEGORY = {
    "coding": "Coding & Software Eng",
    "agentic coding": "Coding & Software Eng",
    "if": "General & Instruction",
    "instruction following": "General & Instruction",
    "mathematics": "Math & Formal Reasoning",
    "math": "Math & Formal Reasoning",
    "reasoning": "Science & Knowledge",
    "language": "Science & Knowledge",
    "data analysis": "Science & Knowledge",
    "research": "Science & Knowledge",
    "long agentic": "Agent & Tool Use",
    "browser": "Agent & Tool Use",
    "design": "Multimodal & Vision",
}

# Benchmark *identities*: published names that are not self-describing
# (``ClawEval``, ``GDPval``, ``HLE``, ``Apex``) or whose co-occurring tokens would
# otherwise hijack the row (``Legal Agent Benchmark``, ``MathArena Apex``,
# ``PaperBench: AIME …``).  Matched as whole tokens against the token list, so
# ``humaneval`` never reads as ``hle`` and ``hlexp`` never reads as ``hle``.
CATEGORY_IDENTITY: dict[str, str] = {
    # -- Coding & Software Eng ---------------------------------------------
    "bigcodebench": "Coding & Software Eng", "humaneval": "Coding & Software Eng",
    "mbpp": "Coding & Software Eng", "swe": "Coding & Software Eng",
    "livecodebench": "Coding & Software Eng", "aiderpolyglot": "Coding & Software Eng",
    "aider": "Coding & Software Eng", "ojbench": "Coding & Software Eng",
    "scicode": "Coding & Software Eng", "codeforces": "Coding & Software Eng",
    "nl2repo": "Coding & Software Eng", "spreadsheetbench": "Coding & Software Eng",
    "livesqlbench": "Coding & Software Eng", "repobench": "Coding & Software Eng",
    "repoqa": "Coding & Software Eng", "artifactsbench": "Coding & Software Eng",
    "kernels": "Coding & Software Eng", "kernelbench": "Coding & Software Eng",
    "aethercode": "Coding & Software Eng", "frontiercode": "Coding & Software Eng",
    "programbench": "Coding & Software Eng", "deepswe": "Coding & Software Eng",
    "posttrainbench": "Coding & Software Eng", "alnsteinsweb": "Coding & Software Eng",
    "multipl": "Coding & Software Eng", "capturetheflag": "Coding & Software Eng",
    "capturetheflags": "Coding & Software Eng", "vibecodebench": "Coding & Software Eng",
    "unittestbench": "Coding & Software Eng", "compilerbench": "Coding & Software Eng",
    "debugbench": "Coding & Software Eng", "dscodebench": "Coding & Software Eng",
    "mlebench": "Coding & Software Eng", "fullstackbench": "Coding & Software Eng",
    "ioi": "Coding & Software Eng", "ccbench": "Coding & Software Eng",
    "kimicodebench": "Coding & Software Eng", "qwenswebench": "Coding & Software Eng",
    "qwenqoderbench": "Coding & Software Eng", "cursorbench": "Coding & Software Eng",
    "cybergym": "Coding & Software Eng", "exploitgym": "Coding & Software Eng",
    "cwebench": "Coding & Software Eng", "secbench": "Coding & Software Eng",
    "seccodebench": "Coding & Software Eng", "swebench": "Coding & Software Eng",
    "swebenchpro": "Coding & Software Eng", "sweatlas": "Coding & Software Eng",
    "aiderpolyglotbench": "Coding & Software Eng", "r2e": "Coding & Software Eng",
    "r2egym": "Coding & Software Eng", "nl2sqlbench": "Coding & Software Eng",
    "hardwarebench": "Coding & Software Eng", "harnessbench": "Coding & Software Eng",
    "swegym": "Coding & Software Eng",
    # -- Math & Formal Reasoning -------------------------------------------
    "aime": "Math & Formal Reasoning", "hmmt": "Math & Formal Reasoning",
    "usamo": "Math & Formal Reasoning", "imoanswerbench": "Math & Formal Reasoning",
    "matharena": "Math & Formal Reasoning", "frontiermath": "Math & Formal Reasoning",
    "polymath": "Math & Formal Reasoning", "dynamath": "Math & Formal Reasoning",
    "gsm8k": "Math & Formal Reasoning", "cmath": "Math & Formal Reasoning",
    "cm17k": "Math & Formal Reasoning", "wemath": "Math & Formal Reasoning",
    "omnimath": "Math & Formal Reasoning", "minif2f": "Math & Formal Reasoning",
    "mathverse": "Multimodal & Vision", "mathvision": "Multimodal & Vision",
    "mathvista": "Multimodal & Vision", "mathodyssey": "Math & Formal Reasoning",
    "amc": "Math & Formal Reasoning",
    "riemannbench": "Math & Formal Reasoning", "putnam": "Math & Formal Reasoning",
    "arcagi": "Math & Formal Reasoning", "arcchallenge": "Math & Formal Reasoning",
    "arcagi1": "Math & Formal Reasoning", "arcagi2": "Math & Formal Reasoning",
    "arcagi3": "Math & Formal Reasoning", "zebralogic": "Math & Formal Reasoning",
    "acebench": "Math & Formal Reasoning", "cnmo": "Math & Formal Reasoning",
    "svamp": "Math & Formal Reasoning", "asdiv": "Math & Formal Reasoning",
    "beyondaime": "Math & Formal Reasoning", "olympiadbench": "Math & Formal Reasoning",
    "math500": "Math & Formal Reasoning", "hleverified": "Science & Knowledge",
    # -- Science & Knowledge -----------------------------------------------
    "gpqa": "Science & Knowledge", "supergpqa": "Science & Knowledge",
    "mmlu": "Science & Knowledge", "mmlupro": "Science & Knowledge",
    "bbh": "Science & Knowledge", "bbeh": "Science & Knowledge",
    "simpleqa": "Science & Knowledge", "simplevqa": "Multimodal & Vision",
    "hellaswag": "Science & Knowledge", "winogrande": "Science & Knowledge",
    "piqa": "Science & Knowledge", "globalpiqa": "Science & Knowledge",
    "drop": "Science & Knowledge", "facts": "Science & Knowledge",
    "frames": "Science & Knowledge", "collie": "Science & Knowledge",
    "truthfulqa": "Science & Knowledge", "openbookqa": "Science & Knowledge",
    "qasc": "Science & Knowledge", "commonsenseqa": "Science & Knowledge",
    "arceasy": "Science & Knowledge", "scienceqa": "Science & Knowledge",
    "chembench": "Science & Knowledge", "phybench": "Science & Knowledge",
    "phyx": "Science & Knowledge", "biobench": "Science & Knowledge",
    "biomysterybench": "Science & Knowledge", "bixbench": "Science & Knowledge",
    "biopipelinebench": "Science & Knowledge", "contphy": "Science & Knowledge",
    "autologi": "Science & Knowledge", "ainstein": "Science & Knowledge",
    "teleqna": "Science & Knowledge", "triviaqa": "Science & Knowledge",
    "naturalquestions": "Science & Knowledge", "wikimultihop": "Science & Knowledge",
    "musique": "Science & Knowledge", "eclektic": "Science & Knowledge",
    "encyclok": "Science & Knowledge", "frontier": "Science & Knowledge",
    "xcondaqa": "Science & Knowledge", "evalplus": "Science & Knowledge",
    "hle": "Science & Knowledge", "humanityslastexam": "Science & Knowledge",
    "hlefull": "Science & Knowledge", "hlediamond": "Science & Knowledge",
    "bigbench": "Science & Knowledge", "bigbenchhard": "Science & Knowledge",
    "bigbenchextrahard": "Science & Knowledge", "socialiqa": "Science & Knowledge",
    "boolq": "Science & Knowledge", "bbq": "Science & Knowledge",
    "tydiqa": "Science & Knowledge", "musr": "Science & Knowledge",
    "socialbench": "Science & Knowledge", "mka": "Science & Knowledge",
    "multiloko": "Domain & Vertical", "labbench": "Science & Knowledge",
    "sciagentbench": "Science & Knowledge", "scitail": "Science & Knowledge",
    # -- Agent & Tool Use ---------------------------------------------------
    "browsecomp": "Agent & Tool Use", "gaia": "Agent & Tool Use",
    "taubench": "Agent & Tool Use", "tau1bench": "Agent & Tool Use",
    "tau2bench": "Agent & Tool Use", "tau3bench": "Agent & Tool Use",
    "taubanking": "Agent & Tool Use", "toolathlon": "Agent & Tool Use",
    "vitabench": "Agent & Tool Use", "vendingbench": "Agent & Tool Use",
    "osworld": "Agent & Tool Use", "mcp": "Agent & Tool Use",
    "mcpmark": "Agent & Tool Use", "webarena": "Agent & Tool Use",
    "visualwebarena": "Agent & Tool Use", "claweval": "Agent & Tool Use",
    "clawbench": "Agent & Tool Use", "apexagents": "Agent & Tool Use",
    "deepplanning": "Agent & Tool Use", "bfcl": "Agent & Tool Use",
    "deepsearchqa": "Agent & Tool Use", "seal0": "Agent & Tool Use",
    "skillsbench": "Agent & Tool Use", "researchrubrics": "Agent & Tool Use",
    "finsearchcomp": "Agent & Tool Use", "itbench": "Agent & Tool Use",
    "androidworld": "Agent & Tool Use", "androiddaily": "Agent & Tool Use",
    "androidbench": "Agent & Tool Use", "coworkbench": "Agent & Tool Use",
    "jobbench": "Agent & Tool Use", "aceagents": "Agent & Tool Use",
    "agentslastexam": "Agent & Tool Use", "agentlastexam": "Agent & Tool Use",
    "automationbench": "Agent & Tool Use", "saasbench": "Agent & Tool Use",
    "apex": "Agent & Tool Use", "apexshortlist": "Agent & Tool Use",
    "remotelaborindex": "Agent & Tool Use", "rli": "Agent & Tool Use",
    "widesearch": "Agent & Tool Use", "webwalker": "Agent & Tool Use",
    "onlinemindweb": "Agent & Tool Use", "mindweb": "Agent & Tool Use",
    "workspacebench": "Agent & Tool Use", "exploitbench": "Agent & Tool Use",
    "coordbench": "Agent & Tool Use", "cookingworld": "Agent & Tool Use",
    "dialsim": "Agent & Tool Use", "persistbench": "Agent & Tool Use",
    "rpgbench": "Agent & Tool Use", "complexfuncbench": "Agent & Tool Use",
    "bankertoolbench": "Agent & Tool Use", "minedojo": "Agent & Tool Use",
    "qwenworldbench": "Agent & Tool Use", "wangr": "Agent & Tool Use",
    "tbench": "Agent & Tool Use", "libreofficebench": "Agent & Tool Use",
    # -- Multimodal & Vision ------------------------------------------------
    "mmmu": "Multimodal & Vision", "mmmupro": "Multimodal & Vision",
    "zerobench": "Multimodal & Vision", "visulogic": "Multimodal & Vision",
    "babyvision": "Multimodal & Vision", "mmsibench": "Multimodal & Vision",
    "charxiv": "Multimodal & Vision", "docvqa": "Multimodal & Vision",
    "worldvqa": "Multimodal & Vision", "longvideobench": "Multimodal & Vision",
    "lvbench": "Multimodal & Vision", "motionbench": "Multimodal & Vision",
    "videommmu": "Multimodal & Vision", "videomme": "Multimodal & Vision",
    "mmbench": "Multimodal & Vision", "mmstar": "Multimodal & Vision",
    "ocrbench": "Multimodal & Vision", "ai2d": "Multimodal & Vision",
    "blink": "Multimodal & Vision", "countbench": "Multimodal & Vision",
    "cvbench": "Multimodal & Vision", "mmvu": "Multimodal & Vision",
    "mvbench": "Multimodal & Vision", "refcoco": "Multimodal & Vision",
    "chartqa": "Multimodal & Vision", "chartography": "Multimodal & Vision",
    "realworldqa": "Multimodal & Vision", "logicvista": "Multimodal & Vision",
    "betterchartqa": "Multimodal & Vision", "countqa": "Multimodal & Vision",
    "chartqapro": "Multimodal & Vision", "cc": "Multimodal & Vision",
    "countix": "Multimodal & Vision",
    "mindcube": "Multimodal & Vision", "egoschema": "Multimodal & Vision",
    "mlvu": "Multimodal & Vision", "refspatialbench": "Multimodal & Vision",
    "odinw": "Multimodal & Vision", "emma": "Multimodal & Vision",
    "vlmsareblind": "Multimodal & Vision", "erqa": "Multimodal & Vision",
    "mleg": "Multimodal & Vision", "mmed": "Multimodal & Vision",
    "medxpertqamm": "Multimodal & Vision", "tomato": "Multimodal & Vision",
    "tvbench": "Multimodal & Vision", "vibeeval": "Multimodal & Vision",
    "mmlongbench": "Long-Context & Graph", "crux": "Multimodal & Vision",
    "videosimpleqa": "Multimodal & Vision", "longsimpleqa": "Long-Context & Graph",
    "mmcu": "Multimodal & Vision", "screenspot": "Multimodal & Vision",
    "screenqa": "Multimodal & Vision", "omnidocbench": "Multimodal & Vision",
    "mmvet": "Multimodal & Vision", "mmvp": "Multimodal & Vision",
    "mme": "Multimodal & Vision", "hallusion": "Multimodal & Vision",
    "vidhalluc": "Multimodal & Vision", "mmhal": "Multimodal & Vision",
    "hallulens": "Science & Knowledge", "tempcompass": "Multimodal & Vision",
    "streamingbench": "Multimodal & Vision", "vcrbench": "Multimodal & Vision",
    "qwen svg": "Multimodal & Vision", "svgbenc": "Multimodal & Vision",
    "v": "Multimodal & Vision", "mmmlu": "Multimodal & Vision",
    "fsc147": "Multimodal & Vision", "da2k": "Multimodal & Vision",
    "hypersim": "Multimodal & Vision", "nuscene": "Multimodal & Vision",
    "sunrgbd": "Multimodal & Vision", "slake": "Multimodal & Vision",
    "lpfqa": "Multimodal & Vision", "visualpuzzle": "Multimodal & Vision",
    "visualpuzzles": "Multimodal & Vision", "pointbench": "Multimodal & Vision",
    "xlrsbench": "Multimodal & Vision", "vpct": "Multimodal & Vision",
    "dude": "Multimodal & Vision", "longdocurl": "Multimodal & Vision",
    "morse": "Multimodal & Vision", "qwen svg": "Multimodal & Vision",
    "perceptionbench": "Multimodal & Vision", "ovobench": "Multimodal & Vision",
    "openeqa": "Multimodal & Vision", "vision": "Multimodal & Vision",
    "mmaudio": "Multimodal & Vision", "worldbench": "Multimodal & Vision",
    # -- Long-Context & Graph ----------------------------------------------
    "graphwalks": "Long-Context & Graph", "mrcr": "Long-Context & Graph",
    "aalcr": "Long-Context & Graph", "ruler": "Long-Context & Graph",
    "longbench": "Long-Context & Graph", "loft": "Long-Context & Graph",
    "docmatix": "Long-Context & Graph", "loogle": "Long-Context & Graph",
    "multidochaystack": "Long-Context & Graph", "needle": "Long-Context & Graph",
    "mteb": "Long-Context & Graph", "locabench": "Long-Context & Graph",
    "beam": "Long-Context & Graph", "corpusqa": "Long-Context & Graph",
    # -- Domain & Vertical --------------------------------------------------
    "healthbench": "Domain & Vertical", "gdpval": "Domain & Vertical",
    "biglaw": "Domain & Vertical", "legalbench": "Domain & Vertical",
    "lawbench": "Domain & Vertical", "medqa": "Domain & Vertical",
    "medcalcbench": "Domain & Vertical", "medxpertqa": "Domain & Vertical",
    "finbench": "Domain & Vertical", "financeagent": "Domain & Vertical",
    "creativewriting": "Domain & Vertical", "writingbench": "Domain & Vertical",
    "wmt": "Domain & Vertical", "flores": "Domain & Vertical",
    "mto b": "Domain & Vertical", "mtob": "Domain & Vertical",
    "ceval": "Domain & Vertical", "cmmlu": "Domain & Vertical",
    "cluewsc": "Domain & Vertical", "xfrin": "Domain & Vertical",
    "xcondaqa": "Domain & Vertical", "csimpleqa": "Domain & Vertical",
    "docfinqa": "Domain & Vertical", "corpfin": "Domain & Vertical",
    "bigfinancebench": "Domain & Vertical", "vals": "Domain & Vertical",
    "lifesci": "Domain & Vertical", "lifescibench": "Domain & Vertical",
    "xpertbench": "Domain & Vertical", "xpertfin": "Domain & Vertical",
    "xpertlaw": "Domain & Vertical", "xpertedu": "Domain & Vertical",
    "musictheorybench": "Domain & Vertical", "theologybench": "Domain & Vertical",
    "econeval": "Domain & Vertical", "procbench": "Domain & Vertical",
    "genebench": "Domain & Vertical", "cell": "Domain & Vertical",
    "celleval": "Domain & Vertical", "cellbench": "Domain & Vertical",
    "officeqa": "Domain & Vertical", "profbench": "Domain & Vertical",
    "prodbench": "Domain & Vertical", "worldtravel": "Domain & Vertical",
    "travelbench": "Domain & Vertical", "eastasian": "Domain & Vertical",
    "middleeastern": "Domain & Vertical", "european": "Domain & Vertical",
    "harvey": "Domain & Vertical", "harveylab": "Domain & Vertical",
    # Qwen's professional / industrial work suite spanning many verticals.
    "work360": "Domain & Vertical",
    "robodojo": "Agent & Tool Use",  # RoboDojo simulation and real-world robotics evaluation
    "wandr": "Agent & Tool Use",  # wide and deep agentic research
    "saas bench": "Agent & Tool Use",  # multi-step workflows using self-hosted SaaS tools
    "lifeval": "Domain & Vertical",  # applied everyday tasks in the official evaluation
    "nova 63": "Science & Knowledge",  # multilingual assessment across 63 academic disciplines
    "nanogpt": "Science & Knowledge",  # OpenAI: ML research and training-loop optimization
    "mls bench lite": "Science & Knowledge",  # MLS-Bench: discovering and validating ML methods
    "blueprint bench 2": "Multimodal & Vision",  # Andon Labs: floor plans from apartment photos
    "rsi index": "Science & Knowledge",  # Vals AI: autonomous ML research and development
    "internal design tasks": "Domain & Vertical",  # OpenAI GPT-6 Astra report: Professional
    "internal database migration tasks": "Coding & Software Eng",  # same report: Coding
    "qwenclawbench": "Agent & Tool Use",  # QwenClawBench official repo
    "qwenwebbench": "Coding & Software Eng",  # Qwen 3.6 report: front-end code generation
    "minerva": "Math & Formal Reasoning",  # quantitative reasoning
    "thu researchmath": "Math & Formal Reasoning",  # Tsinghua University research problems
    "muirbench": "Multimodal & Vision",  # multi-image understanding
    "agi eval": "General & Instruction",  # human-centric exams across disciplines
    "sysbench": "General & Instruction",  # ICLR paper: following system messages
    "legalagentbenchmark": "Domain & Vertical", "papermill": "Domain & Vertical",
    "papermill2": "Domain & Vertical",
    "cybersecbench": "Domain & Vertical", "biobench": "Science & Knowledge",
    # -- General & Instruction ---------------------------------------------
    "ifeval": "General & Instruction", "ifbench": "General & Instruction",
    "arenahard": "General & Instruction", "alpacaeval": "General & Instruction",
    "multichallenge": "General & Instruction", "advancedif": "General & Instruction",
    "livebench": "General & Instruction", "multiif": "General & Instruction",
    "maxife": "General & Instruction", "mtbench": "General & Instruction",
    "wildbench": "General & Instruction", "lmarena": "General & Instruction",
    "searcharena": "General & Instruction", "eqbench": "General & Instruction",
    "claudeasjudge": "General & Instruction", "judgebench": "General & Instruction",
    "xtest": "General & Instruction", "floatbench": "General & Instruction",
    "hleverified": "Science & Knowledge", "include": "General & Instruction",
    "inverseminstrel": "General & Instruction", "speedbench": "General & Instruction",
}

# Word-level aliases that are not contiguous in the label (``Humanity's Last
# Exam`` -> ``humanity''' + ``last`` + ``exam``).  Each maps to the identity
# key above that it resolves to.
CATEGORY_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("humanity", "last", "exam"), "hle"),
    (("humanitys", "last", "exam"), "hle"),
    (("massive", "multitask", "language", "understanding"), "mmlu"),
    (("graduate", "level", "google", "proof", "questions", "answers"), "gpqa"),
    (("berkeley", "function", "calling", "leaderboard"), "bfcl"),
    (("college", "level", "mathematical", "olympiad"), "cmath"),
    (("grade", "school", "math"), "gsm8k"),
    (("massive", "multitask", "multilingual", "understanding"), "mmlu"),
    (("agents", "last", "exam"), "agentslastexam"),
    (("agent", "last", "exam"), "agentslastexam"),
)

# Multi-word identities: the label is split on separators, so ``Terminal-Bench``,
# ``ARC-AGI-2``, ``C-Eval`` and ``Vending-Bench 2`` need an explicit phrase.
# Matched contiguously and before the single-token identity table, because the
# family name lives in the first words and the remainder is a version/metric.
CATEGORY_IDENTITY_PHRASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("terminal", "bench"), "Coding & Software Eng"),
    (("arc", "agi"), "Math & Formal Reasoning"),
    (("arc", "challenge"), "Science & Knowledge"),
    (("arc", "easy"), "Science & Knowledge"),
    (("c", "eval"), "Domain & Vertical"),
    (("vending", "bench"), "Agent & Tool Use"),
    (("arena", "hard"), "General & Instruction"),
    (("lm", "arena"), "General & Instruction"),
    (("search", "arena"), "General & Instruction"),
    (("agent", "arena"), "Agent & Tool Use"),
    (("the", "agent", "company"), "Agent & Tool Use"),
    (("tau", "bench"), "Agent & Tool Use"),
    (("tau", "banking"), "Agent & Tool Use"),
    (("tau1", "bench"), "Agent & Tool Use"),
    (("tau2", "bench"), "Agent & Tool Use"),
    (("tau3", "bench"), "Agent & Tool Use"),
    (("claw", "eval"), "Agent & Tool Use"),
    (("claw", "bench"), "Agent & Tool Use"),
    (("agent", "last", "exam"), "Agent & Tool Use"),
    (("agents", "last", "exam"), "Agent & Tool Use"),
    (("wide", "search"), "Agent & Tool Use"),
    (("browser", "comp"), "Agent & Tool Use"),
    (("remote", "labor", "index"), "Agent & Tool Use"),
    (("apex", "agents"), "Agent & Tool Use"),
    (("vending", "bench"), "Agent & Tool Use"),
    (("swe", "bench"), "Coding & Software Eng"),
    (("swe", "bench", "pro"), "Coding & Software Eng"),
    (("swe", "lancer"), "Coding & Software Eng"),
    (("swe", "atlas"), "Coding & Software Eng"),
    (("swe", "marathon"), "Coding & Software Eng"),
    (("swe", "sweep"), "Coding & Software Eng"),
    (("swe", "rebench"), "Coding & Software Eng"),
    (("video", "mme"), "Multimodal & Vision"),
    (("video", "mmmu"), "Multimodal & Vision"),
    (("multi", "swe"), "Coding & Software Eng"),
    (("live", "code", "bench"), "Coding & Software Eng"),
    (("code", "arena"), "Coding & Software Eng"),
    (("sec", "bench"), "Coding & Software Eng"),
    (("cwe", "bench"), "Coding & Software Eng"),
    (("capture", "the", "flag"), "Coding & Software Eng"),
    (("capture", "the", "flags"), "Coding & Software Eng"),
    (("vim", "bench"), "Coding & Software Eng"),
    (("git", "bench"), "Coding & Software Eng"),
    (("mini", "f2f"), "Math & Formal Reasoning"),
    (("imo", "answer", "bench"), "Math & Formal Reasoning"),
    (("math", "arena"), "Math & Formal Reasoning"),
    (("beyond", "aime"), "Math & Formal Reasoning"),
    (("frontier", "math"), "Math & Formal Reasoning"),
    (("humanity", "last", "exam"), "Science & Knowledge"),
    (("simple", "qa"), "Science & Knowledge"),
    (("social", "iqa"), "Science & Knowledge"),
    (("truthful", "qa"), "Science & Knowledge"),
    (("openbook", "qa"), "Science & Knowledge"),
    (("arxiv", "qa"), "Science & Knowledge"),
    (("gdp", "val"), "Domain & Vertical"),
    (("gdp", "pdf"), "Domain & Vertical"),
    (("big", "law"), "Domain & Vertical"),
    (("creative", "writing"), "Domain & Vertical"),
    (("world", "travel"), "Domain & Vertical"),
    (("east", "asian"), "Domain & Vertical"),
    (("middle", "eastern"), "Domain & Vertical"),
    (("multi", "loko"), "Domain & Vertical"),
    (("vibe", "eval"), "Multimodal & Vision"),
    (("mm", "lu"), "Multimodal & Vision"),
    (("vision", "arena"), "Multimodal & Vision"),
    (("mm", "bench"), "Multimodal & Vision"),
    (("od", "in", "w"), "Multimodal & Vision"),
    (("multi", "challenge"), "General & Instruction"),
    (("in", "cli", "ne"), "General & Instruction"),
    (("aa", "lcr"), "Long-Context & Graph"),
)

# Bumped whenever the rules change so persisted classifications can be flagged.
CATEGORY_TAXONOMY_VERSION = "domain-identity-v2"


def _category_simplify(text: str) -> str:
    """Lower-case, apostrophes removed, punctuation collapsed to single spaces."""
    lowered = "".join(ch if ch.isalnum() else " " for ch in str(text).lower())
    cleaned = " ".join(lowered.split())
    # Possessive ``Humanity's`` -> ``humanitys`` so it stays a single token.
    return re.sub(r"(?<=\w) (?=s(?: |$))", "", cleaned)


def normalize_benchmark_label(benchmark_name: str) -> str:
    """Strip measurement qualifiers that must not drive the domain label."""
    text = _CATEGORY_PROVENANCE_RE.sub(" ", str(benchmark_name or ""))
    for superscript, digit in (("¹", "1"), ("²", "2"), ("³", "3"), ("⁴", "4")):
        text = text.replace(superscript, digit)
    text = (text.replace("’", "'").replace("`", "'")
                .replace("τ", "tau").replace("Θ", "theta"))

    def _qualifier(match: re.Match[str]) -> str:
        inner = match.group(1).strip().lower()
        cleaned = _CATEGORY_SCORER_PREFIX_RE.sub("", inner).strip()
        if cleaned and any(token in cleaned for token in _CATEGORY_INFORMATIVE_QUALIFIERS):
            return " " + cleaned + " "
        return " "

    text = _CATEGORY_QUALIFIER_RE.sub(_qualifier, text)
    return " ".join(_category_simplify(text).split())


def _category_tokens(text: str) -> list[str]:
    """Split a simplified label into alphanumeric tokens."""
    tokens: list[str] = []
    current: list[str] = []
    for ch in str(text):
        if ch.isalnum():
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def _phrase_present(words: tuple[str, ...], tokens: list[str]) -> bool:
    """True when ``words`` appear in ``tokens`` in order (gaps allowed)."""
    if not words:
        return False
    index = 0
    for token in tokens:
        if index < len(words) and token == words[index]:
            index += 1
    return index == len(words)


def _category_identity(tokens: list[str]) -> str | None:
    """Resolve a known benchmark identity, preferring the most specific one.

    Trailing version digits are folded away first (``odinw13`` -> ``odinw``,
    ``seal0`` -> ``seal0``), so a version bump never changes the family.
    """
    folded = [re.sub(r"[0-9]+$", "", token) or token for token in tokens]
    stripped = [token for token in folded if not token.isdigit()]
    matches: list[tuple[int, str]] = []

    def _collect(candidates: list[str]) -> None:
        for words, category in CATEGORY_IDENTITY_PHRASES:
            if _phrase_present(words, candidates):
                matches.append((len(words), category))
        for key, category in CATEGORY_IDENTITY.items():
            if _phrase_present(words_for(key), candidates):
                matches.append((len(words_for(key)), category))
        for words, target in CATEGORY_ALIASES:
            if _phrase_present(words, candidates):
                category = CATEGORY_IDENTITY.get(target)
                if category:
                    matches.append((len(words), category))

    # Raw tokens first: an identity may itself end in digits (``Work360``), and
    # folding would erase it before the lookup.
    _collect(list(tokens))
    _collect(folded)
    _collect(stripped)
    for suffix in ("0", "1", "2", "3"):
        if _phrase_present(("seal", suffix), folded):
            matches.append((2, "Agent & Tool Use"))
    if not matches:
        return None
    matches.sort(reverse=True)
    return matches[0][1]


def words_for(key: str) -> tuple[str, ...]:
    """Tokenize stored keys exactly like the benchmark label."""
    return tuple(_category_tokens(key))


def _rule_matches(rule: dict[str, tuple[str, ...]], tokens: list[str]) -> bool:
    presence = tokens if "label" not in rule else [t for t in tokens if t in rule["label"]]
    for token in rule.get("tokens", ()):
        if token in tokens:
            return True
    for pattern in rule.get("regex", ()):
        for token in presence:
            if re.fullmatch(pattern, token):
                return True
    return False


def _category_keyword(tokens: list[str]) -> str | None:
    """First matching keyword rule, ordered by evidence strength."""
    coding_rules = dict(CATEGORY_KEYWORDS)["Coding & Software Eng"]
    for category, rules in CATEGORY_KEYWORDS:
        if category != "Coding & Software Eng":
            for rule in rules:
                if _rule_matches(rule, tokens):
                    return category
    # Coding rules are evaluated in their own block: an extracted artifact that
    # is explicitly a science/agent artifact (``Terminal-Bench-Science``) has
    # already matched above and keeps that domain.  A coding-labelled suite that
    # measures a security capability (``CyberGym``, ``CWE-bench``, CTF) is still
    # reported as Coding & Software Eng per the taxonomy; the security vertical
    # only applies when the label carries no coding-suite evidence.
    for rule in coding_rules:
        if _rule_matches(rule, tokens):
            return "Coding & Software Eng"
    return None


def _is_translated_coding_suite(tokens: list[str]) -> bool:
    """True for ``SWE-bench Multilingual`` style labels (coding, not language)."""
    has_suite = any(token in {"swe", "swebench", "code", "coding", "repo"}
                    for token in tokens)
    language = any(token in {"multilingual", "multiling", "translation"}
                   for token in tokens)
    return has_suite and language


def _livebench_task_category(name: str) -> str | None:
    match = _LIVEBENCH_TASK_RE.search(str(name or ""))
    if not match:
        return None
    return _LIVEBENCH_TASK_CATEGORY.get(match.group(2).strip().lower())


@lru_cache(maxsize=65536)
def infer_category(benchmark_name: str) -> str:
    """Infer the benchmark domain label from its published name (cached by name).

    Resolution order, most reliable evidence first:

    1. LiveBench task family encoded in the label (``; Math;``, ``; Coding;``).
    2. Token-boundary keyword rules (:data:`CATEGORY_KEYWORDS`), ordered by
       evidence strength: an explicit domain token (``Science``, ``Law``,
       ``Agent``) decides a compound label.
    3. Known benchmark identity (:data:`CATEGORY_IDENTITY` /
       :data:`CATEGORY_IDENTITY_PHRASES`) for codenamed suites whose name
       carries no domain word.
    4. :data:`UNCATEGORIZED_CATEGORY` when no rule is decisive.

    Measurement qualifiers are removed first, and keywords never match inside a
    longer word, so ``[Vendor report: shared]`` no longer reads as ``repo`` and
    ``events`` no longer reads as ``sec``.  Absence of evidence now yields
    ``Uncategorized`` instead of silently defaulting to a content category.
    """
    name = str(benchmark_name or "").strip()
    if not name:
        return UNCATEGORIZED_CATEGORY
    sky_eval = re.fullmatch(r'(.+?) \(SkyEval; (?:\d{8}|Index 1\.0(?:; [^()]*)?)\)', name)
    if sky_eval:
        by_suite = {'BeyondHLE-Expert': 'Science & Knowledge', 'CC-OCR V2': 'Multimodal & Vision',
                    '复杂指令遵循': 'General & Instruction', '法律实务': 'Domain & Vertical',
                    'HalluFact': 'General & Instruction', '2026 年新高考 I 卷': 'General & Instruction',
                    'CurlingArena': 'Science & Knowledge', 'Spec2Repo': 'Coding & Software Eng',
                    'Terminal Bench S': 'Coding & Software Eng', 'VLMBench': 'Multimodal & Vision',
                    'BeyondHLE': 'Science & Knowledge', 'WorkEval': 'Agent & Tool Use'}
        if sky_eval[1] in by_suite:
            return by_suite[sky_eval[1]]
    task_category = _livebench_task_category(name)
    if task_category:
        return task_category
    normalized = normalize_benchmark_label(name)
    # Julius Research's DeepFinance measures private-equity and investment-banking tasks.
    if normalized.casefold() == 'julius deepfinance':
        return 'Domain & Vertical'
    tokens = _category_tokens(normalized)
    if not tokens:
        return UNCATEGORIZED_CATEGORY
    keyword = _category_keyword(tokens)
    if keyword == "Domain & Vertical" and _is_translated_coding_suite(tokens):
        return "Coding & Software Eng"
    if keyword:
        return keyword
    # Benchmark *identities* are the fallback, not the first word: a compound
    # label (``Terminal-Bench-Science``, ``Legal Agent Benchmark``) is described
    # more precisely by the domain token it actually carries.
    identity = _category_identity(tokens)
    if identity:
        return identity
    return UNCATEGORIZED_CATEGORY


def category_label(category: str) -> str:
    """Human facing (localized) label for a canonical category key."""
    return CATEGORY_LABELS.get(category, category)


CATEGORY_DESCRIPTIONS = {
    "Coding & Software Eng": "软件工程、代码生成与实际代码仓库修复类基准",
    "Math & Formal Reasoning": "数学竞赛、形式化推理与定理证明类基准",
    "Science & Knowledge": "科学知识、事实性与开放式知识类基准",
    "Agent & Tool Use": "智能体、工具调用与长程任务执行类基准",
    "Multimodal & Vision": "多模态理解、视觉问答与视频理解类基准",
    "Long-Context & Graph": "长上下文检索、记忆与图结构推理类基准",
    "Domain & Vertical": "医疗、金融、法律等垂直行业专用基准",
    "General & Instruction": "综合能力、指令遵循与人类偏好类基准",
    UNCATEGORIZED_CATEGORY: "名称中缺乏明确领域证据、待人工确认分类归属的基准",
}


# --------------------------------------------------------------------------- #
# Real world repositories / hubs (used by the live scraper)
# --------------------------------------------------------------------------- #
# benchmark key -> (GitHub repo "owner/name", HuggingFace dataset id, official URL)
BENCHMARK_REPOS: dict[str, tuple[str, str, str]] = {
    "SWE-Bench": ("princeton-nlp/SWE-bench", "princeton-nlp/SWE-bench", "https://www.swebench.com"),
    "SWE-Bench Pro": ("scaleapi/SWE-bench_Pro-os", "ScaleAI/SWE-bench_Pro", "https://scale.com/leaderboard/swe_bench_pro_public"),
    "SWE-Bench Multilingual": ("swe-bench/SWE-bench_Multilingual", "SWE-bench/SWE-bench_Multilingual", "https://www.swebench.com/multilingual"),
    "Multi-SWE-Bench": ("multi-swe-bench/multi-swe-bench", "Multi-SWE-bench/Multi-SWE-bench", "https://multi-swe-bench.github.io"),
    "LiveCodeBench-V6": ("LiveCodeBench/LiveCodeBench", "livecodebench/code_generation_lite", "https://livecodebench.github.io"),
    "LiveCodeBench-V5": ("LiveCodeBench/LiveCodeBench", "livecodebench/code_generation_lite", "https://livecodebench.github.io"),
    "LiveCodeBench-Pro(no limited)": ("LiveCodeBench/LiveCodeBench", "livecodebench/code_generation_lite", "https://livecodebench.github.io"),
    "Terminal-Bench-V2": ("laude-institute/terminal-bench", "terminal-bench/terminal-bench", "https://www.tbench.ai"),
    "Terminal-Bench": ("laude-institute/terminal-bench", "terminal-bench/terminal-bench", "https://www.tbench.ai"),
    "Terminal Bench 2.1": ("laude-institute/terminal-bench", "terminal-bench/terminal-bench", "https://www.tbench.ai"),
    "Aider Polyglot": ("Aider-AI/aider", "aider/polyglot-benchmark", "https://aider.chat/docs/leaderboards"),
    "OJBench": ("NJU-LINK/OJBench", "NJU-Project/OJBench", "https://ojbench.github.io"),
    "SciCode": ("scicode-bench/SciCode", "SciCode1/SciCode", "https://scicode-bench.github.io"),
    "CyberGym": ("sunblaze-ucb/cybergym", "sunblaze-ucb/cybergym", "https://cybergym.ltd"),
    "NL2Repo": ("multimodal-art-projection/NL2RepoBench", "MultimodalArt/NL2RepoBench", "https://nl2repobench.github.io"),
    "SpreadSheetBench": ("RUCKBReasoning/SpreadsheetBench", "RUCKBReasoning/SpreadsheetBench", "https://spreadsheetbench.github.io"),
    "AIME 2025": ("HLE-Labs/AIME_2025", "Maxwell-Jia/AIME_2025", "https://huggingface.co/datasets/Maxwell-Jia/AIME_2025"),
    "HMMT Feb 2025": ("HLE-Labs/HMMT_2025", "Hothan/OlympiadBench", "https://huggingface.co/datasets/Hothan/OlympiadBench"),
    "FrontierMath": ("epoch-research/FrontierMath", "EpochAI/FrontierMath", "https://epoch.ai/frontiermath"),
    "PolyMATH": ("PolyMATH/PolyMATH", "PolyMATH/PolyMATH", "https://polymath.github.io"),
    "DynaMath": ("MathVista/DynaMath", "MathVerse/DynaMath", "https://dynamath.github.io"),
    "OlympiadBench": ("Hothan/OlympiadBench", "Hothan/OlympiadBench", "https://huggingface.co/datasets/Hothan/OlympiadBench"),
    "Humanity's Last Exam": ("centerforaisafety/hle", "cais/hle", "https://lastexam.ai"),
    "GPQA": ("Idavidrein/gpqa", "Idavidrein/gpqa", "https://github.com/idavidrein/gpqa"),
    "GPQA-Diamond": ("Idavidrein/gpqa", "Idavidrein/gpqa", "https://github.com/idavidrein/gpqa"),
    "SimpleQA": ("openai/simple-evals", "basicv8vc/SimpleQA", "https://openai.com/index/introducing-simpleqa"),
    "SuperGPQA": ("m-a-p/SuperGPQA", "m-a-p/SuperGPQA", "https://supergpqa.github.io"),
    "ARC-AGI-2": ("arcprize/ARC-AGI-2", "arcprize/ARC-AGI-2", "https://arcprize.org/arc-agi/2"),
    "ARC-AGI": ("fchollet/ARC-AGI", "arcprize/ARC-AGI", "https://arcprize.org"),
    "MMLU": ("hendrycks/test", "cais/mmlu", "https://github.com/hendrycks/test"),
    "MMLU-Pro": ("TIGER-AI-Lab/MMLU-Pro", "TIGER-Lab/MMLU-Pro", "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro"),
    "BBH": ("suzgunmirac/BIG-Bench-Hard", "lukaemon/bbh", "https://github.com/suzgunmirac/BIG-Bench-Hard"),
    "COLLIE": ("Joshua-MK/COLLIE", "Joshua-MK/COLLIE", "https://github.com/Joshua-MK/COLLIE"),
    "BrowseComp": ("openai/simple-evals", "openai/browsecomp", "https://openai.com/index/browsecomp"),
    "BrowseComp-ZH": ("PALIN2018/BrowseComp-ZH", "PALIN2018/BrowseComp-ZH", "https://huggingface.co/datasets/PALIN2018/BrowseComp-ZH"),
    "Tau2-bench": ("sierra-research/tau2-bench", "sierra-research/tau2-bench", "https://github.com/sierra-research/tau2-bench"),
    "Tau2-bench-Airline": ("sierra-research/tau2-bench", "sierra-research/tau2-bench", "https://github.com/sierra-research/tau2-bench"),
    "Tau2-bench-Retail": ("sierra-research/tau2-bench", "sierra-research/tau2-bench", "https://github.com/sierra-research/tau2-bench"),
    "Tau2-bench-Telecom": ("sierra-research/tau2-bench", "sierra-research/tau2-bench", "https://github.com/sierra-research/tau2-bench"),
    "Tau3-bench": ("sierra-research/tau3-bench", "sierra-research/tau3-bench", "https://github.com/sierra-research/tau3-bench"),
    "Tau1-bench-Airline": ("sierra-research/tau-bench", "sierra-research/tau-bench", "https://github.com/sierra-research/tau-bench"),
    "Tau1-bench-Retail": ("sierra-research/tau-bench", "sierra-research/tau-bench", "https://github.com/sierra-research/tau-bench"),
    "Toolathlon": ("toolathlon/toolathlon", "toolathlon/toolathlon", "https://toolathlon.github.io"),
    "VitaBench": ("VitaBench/VitaBench", "VitaBench/VitaBench", "https://vitabench.github.io"),
    "Vending-Bench 2(no limited)": ("Andon-Labs/Vending-Bench", "Andon-Labs/Vending-Bench-2", "https://andonlabs.com/evals/vending-bench-2"),
    "OSWorld": ("xlang-ai/OSWorld", "xlangai/OSWorld", "https://os-world.github.io"),
    "MCP Atlas": ("MCP-Atlas/mcp-atlas", "MCP-Atlas/mcp-atlas", "https://mcp-atlas.ai"),
    "MCP-Mark": ("MCP-Mark/MCPMark", "MCP-Mark/MCPMark", "https://github.com/MCP-Mark/MCPMark"),
    "Claw-Eval": ("QwenLabs/ClawEval", "QwenLabs/ClawEval", "https://github.com/QwenLabs/ClawEval"),
    "APEX-Agents": ("Mercor-ai/apex-agents", "Mercor-ai/apex-agents", "https://mercor.com/apex"),
    "DeepPlanning": ("Alibaba-NLP/DeepPlanning", "Alibaba-NLP/DeepPlanning", "https://github.com/Alibaba-NLP/DeepPlanning"),
    "BFCL-v4": ("ShishirPatil/gorilla", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "https://gorilla.cs.berkeley.edu/leaderboard.html"),
    "GAIA(text only)": ("gaia-benchmark/GAIA", "gaia-benchmark/GAIA", "https://huggingface.co/spaces/gaia-benchmark/leaderboard"),
    "ZeroBench": ("tossowski/zerobench", "tossowski/ZeroBench", "https://zerobench.github.io"),
    "VisuLogic": ("visuologic/VisuLogic", "VisuLogic/VisuLogic", "https://visuallogic.github.io"),
    "BabyVision": ("BAAI/BabyVision", "BAAI/BabyVision", "https://huggingface.co/datasets/BAAI/BabyVision"),
    "MMSIBench": ("MultimodalSafetySI/MMSIBench", "MultimodalSafetySI/MMSIBench", "https://mmsi-bench.github.io"),
    "CharXiv-Descriptive": ("princeton-nlp/CharXiv", "princeton-nlp/CharXiv", "https://charxiv.github.io"),
    "CharXiv-Reasoning": ("princeton-nlp/CharXiv", "princeton-nlp/CharXiv", "https://charxiv.github.io"),
    "MMMU": ("MMMU-Benchmark/MMMU", "MMMU/MMMU", "https://mmmu-benchmark.github.io"),
    "MMMU-Pro": ("MMMU-Benchmark/MMMU", "MMMU/MMMU_Pro", "https://mmmu-benchmark.github.io"),
    "MathVista": ("luo-junyu/MathVista", "AI4Math/MathVista", "https://mathvista.github.io"),
    "DocVQA": ("doc-analysis/DocVQA", "lmms-lab/DocVQA", "https://www.docvqa.org"),
    "WorldVQA": ("WorldVQA/WorldVQA", "WorldVQA/WorldVQA", "https://worldvqa.github.io"),
    "LongVideoBench": ("longvideobench/LongVideoBench", "longvideobench/LongVideoBench", "https://longvideobench.github.io"),
    "LVBench": ("lvbench/LVBench", "LVBench/LVBench", "https://lvbench.github.io"),
    "MotionBench": ("MotionBench/MotionBench", "MotionBench/MotionBench", "https://motionbench.github.io"),
    "Video-MMMU": ("Video-MMMU/Video-MMMU", "Video-MMMU/Video-MMMU", "https://video-mmmu.github.io"),
    "Graphwalks parents>128k": ("openai/graphwalks", "openai/graphwalks", "https://openai.com/index/graphwalks"),
    "Graphwalks bfs>128k": ("openai/graphwalks", "openai/graphwalks", "https://openai.com/index/graphwalks"),
    "MRCR 1M": ("openai/simple-evals", "openai/mrcr", "https://openai.com/index/gpt-4-1"),
    "MRCR-v2 1M": ("openai/simple-evals", "openai/mrcr", "https://openai.com/index/gpt-4-1"),
    "AA-LCR": ("ArtificialAnalysis/AA-LCR", "ArtificialAnalysis/AA-LCR", "https://artificialanalysis.ai/evaluations/aa-lcr"),
    "RULER": ("NVIDIA/RULER", "simonjegou/ruler", "https://github.com/NVIDIA/RULER"),
    "LongBench-v2": ("THUDM/LongBench", "THUDM/LongBench-v2", "https://longbench2.github.io"),
    "HealthBench": ("openai/simple-evals", "openai/healthbench", "https://openai.com/index/healthbench"),
    "HealthBench Hard": ("openai/simple-evals", "openai/healthbench", "https://openai.com/index/healthbench"),
    "Finance Agent v1.1": ("Vals-AI/finance-agent", "Vals-AI/finance_agent", "https://github.com/Vals-AI/finance-agent"),
    "GDPval": ("openai/gdpval", "openai/gdpval", "https://openai.com/index/gdpval"),
    "DeepSearchQA": ("google-deepmind/deepsearchqa", "google-deepmind/deepsearchqa", "https://github.com/google-deepmind/deepsearchqa"),
    "IFBench": ("allenai/IFBench", "allenai/IFBench_test", "https://github.com/allenai/IFBench"),
    "IFEval": ("google-research/google-research", "google/IFEval", "https://github.com/google-research/google-research/tree/master/instruction_following_eval"),
    "Arena-Hard": ("lmarena-ai/arena-hard-auto", "lmarena-ai/arena-hard-auto", "https://github.com/lmarena/arena-hard-auto"),
    "LiveBench": ("LiveBench/LiveBench", "livebench/live_bench", "https://livebench.ai"),
    "SWE-Lancer(no limited)": ("openai/SWELancer-Benchmark", "openai/SWELancer-Benchmark", "https://openai.com/index/swe-lancer"),
    "Vending-Bench": ("Andon-Labs/Vending-Bench", "Andon-Labs/Vending-Bench", "https://andonlabs.com/evals/vending-bench"),
    "Codeforces-Rating(no limited)": ("CodeContests/Codeforces", "deepmind/code_contests", "https://codeforces.com"),
}

# Benchmarks that are injected by the live scraper when they are not part of
# the historical snapshot catalogue (cold start / new benchmark discovery).
NEW_BENCHMARK_POOL: list[tuple[str, str, str, str]] = [
    ("SWE-Bench Verified Pro", "princeton-nlp/SWE-bench", "princeton-nlp/SWE-bench_Verified", "Coding & Software Eng"),
    ("LiveCodeBench-V7", "LiveCodeBench/LiveCodeBench", "livecodebench/code_generation_lite", "Coding & Software Eng"),
    ("AIME 2027", "HLE-Labs/AIME_2027", "Maxwell-Jia/AIME_2027", "Math & Formal Reasoning"),
    ("HMMT Nov 2026", "HLE-Labs/HMMT_2025", "Hothan/OlympiadBench", "Math & Formal Reasoning"),
    ("FrontierMath Tier-2", "epoch-research/FrontierMath", "EpochAI/FrontierMath", "Math & Formal Reasoning"),
    ("GPQA-Super", "Idavidrein/gpqa", "Idavidrein/gpqa", "Science & Knowledge"),
    ("ARC-AGI-3", "arcprize/ARC-AGI-3", "arcprize/ARC-AGI-3", "Science & Knowledge"),
    ("Tau2-bench-Aviation", "sierra-research/tau2-bench", "sierra-research/tau2-bench", "Agent & Tool Use"),
    ("MCP-Universe", "SalesforceAIResearch/mcp-universe", "SalesforceAIResearch/mcp-universe", "Agent & Tool Use"),
    ("OSWorld-V2", "xlang-ai/OSWorld", "xlangai/OSWorld", "Agent & Tool Use"),
    ("Video-MMMU-Pro", "Video-MMMU/Video-MMMU", "Video-MMMU/Video-MMMU", "Multimodal & Vision"),
    ("ZeroBench-v2", "tossowski/zerobench", "tossowski/ZeroBench", "Multimodal & Vision"),
    ("MRCR-v3 1M", "openai/simple-evals", "openai/mrcr", "Long-Context & Graph"),
    ("Graphwalks v2", "openai/graphwalks", "openai/graphwalks", "Long-Context & Graph"),
    ("HealthBench Pro", "openai/simple-evals", "openai/healthbench", "Domain & Vertical"),
    ("Finance Agent v2.0", "Vals-AI/finance-agent", "Vals-AI/finance_agent", "Domain & Vertical"),
    ("GDPval-AA Elo-2(no limited)", "openai/gdpval", "openai/gdpval", "Domain & Vertical"),
]

# Cold-start benchmarks (known only from single public model cards).
COLD_START_BENCHMARKS: list[str] = [
    "SWE-Bench Verified-V2", "LiveCodeBench-V7-Pro", "Terminal-Bench-V2.5",
    "AIME 2027 Preview", "HMMT Spring 2026", "FrontierMath Tier-3",
    "GPQA-Extended Hard", "ARC-AGI-2 Pro", "Tau2-bench-Aviation-V2",
    "MCP-Universe Pro", "OSWorld-V2 Lite", "Video-MMMU-Pro",
    "ZeroBench-V2", "MRCR-v3 128K", "Graphwalks v2", "HealthBench Pro",
    "Finance Agent v2.0", "GDPval-AA v3(no limited)", "Claw-Eval-V2",
    "APEX-Agents-V2", "DeepPlanning-V2", "Vending-Bench 3(no limited)",
    "BrowseComp-Hard", "Toolathlon-V2", "VitaBench-V2",
    "AInstein Bench", "Agent Startup Bench", "AlignmentBench", "All-Angles",
    "AlpacaEval", "AlpacaEval2.0", "Android Daily", "AndroidWorld",
    "Apex Shortlist", "ArcAGI1-Image", "ArcAGI2-Image", "ArtifactsBench",
    "ASDiv", "BEAM", "BigLaw Bench", "BrowseComp Long", "BTBench",
    "CantoneseBench", "CAR-bench", "CellEval", "CharXiv-Agentic",
    "ChemBench", "Claude-as-Judge", "ClockBench", "CookingWorld",
    "CoordBench", "CountQA", "CV-Bench", "DataBench", "DeepFakeBench",
    "DialSim", "DocFinQA", "DSBench", "EconEval", "EmbodiedBench",
    "Emoji-Bench", "ErrBench", "EvalPlus-Oracle", "ExcaliburBench",
    "FamBench", "Fiction LiveBench", "FinBench", "Flores-200",
    "FooBench", "FormulaBench", "Frontier-CS", "GDPval-Text",
    "GhostBench", "GiB-DATA", "GPQA-Extended", "GradeSchoolMath-v3",
    "HalluLens", "HaluEval", "HellaSwag-Pro", "HLE-Verified",
    "HumanEval-Pro", "HunyuanBench", "IFEval-Hard", "IF-X",
    "ImpossibleBench", "InternOmniBench", "JailbreakBench", "JudgeBench",
    "KOR-Bench", "LAW-Bench", "LegalBench", "LiveIdeaBench",
    "LogicBench", "LooGLE", "MATH-500-Pro", "MathOdyssey",
    "MBPP-Pro", "MedCalc-Bench", "MedQA-USMLE", "MiniF2F",
    "MM-InstructBench", "MMStar-Pro", "MMT-Bench", "Mobile-Agent-V3",
    "MoralBench", "MRBench", "Multi-Doc-Haystack", "MusicTheoryBench",
    "NPHardEval", "NumberBench", "OmniMath", "OmniDocBench1.5",
    "OppositeBench", "OR-Bench", "PapyrusBench", "PersistBench",
    "PhyBench", "PI-Bench", "PlanBench", "PuzzleBench",
    "Qwen-Image-Eval", "RBench", "RealBench", "RepoBench",
    "RiddleSense", "RPG-Bench", "SafeBench", "ScienceQA-Pro",
    "ScreenQA", "SEAL-Code", "SimpleBench", "SimpleQA-Verified",
    "SocialBench", "SolverBench", "SpecBench", "SportsBench",
    "SpreadsheetBench-2", "StepBench", "SWE-smith", "TableBench",
    "TabFact", "TeleQnA", "TerminalQA", "TextVQA-Pro",
    "TMATH", "TruthfulQA", "TVBench-Pro", "UnitTestBench",
    "VideoMathQA", "VidHalluc", "VineBench", "VisualPuzzles",
    "VRP-Bench", "WebLINX", "WikiMultiHop", "WildBench",
    "WorldBench", "Writing-Bench-Hard", "XCOPA", "XSum-Eval",
]

# Historical release dates for the benchmark families used to synthesise the
# benchmark release-date taxonomy (month precision is enough for cold-start
# analysis and the saturation scatter plot).
BENCHMARK_DATE_OVERRIDES: dict[str, str] = {
    "AIME 2024": "2024-02-01",
    "AIME 2025": "2025-02-01",
    "AIME 2026": "2026-02-01",
    "HMMT Feb 2025": "2025-02-15",
    "HMMT Nov 2025": "2025-11-15",
    "HMMT Feb 2026": "2026-02-15",
    "ARC-AGI-2": "2025-03-24",
    "ARC-AGI": "2019-11-05",
    "GPQA": "2023-11-20",
    "GPQA-Diamond": "2023-11-20",
    "Humanity's Last Exam": "2025-01-23",
    "SimpleQA": "2024-11-06",
    "SWE-Bench": "2024-10-10",
    "SWE-Bench Pro": "2025-09-02",
    "LiveCodeBench-V5": "2024-10-02",
    "LiveCodeBench-V6": "2025-02-28",
    "Terminal-Bench-V2": "2025-08-27",
    "BrowseComp": "2025-04-10",
    "Tau2-bench": "2025-06-09",
    "FrontierMath": "2024-11-22",
    "ZeroBench": "2025-02-05",
    "MMSIBench": "2025-04-02",
    "CharXiv-Descriptive": "2024-06-13",
    "CharXiv-Reasoning": "2024-06-13",
    "Graphwalks parents>128k": "2024-04-18",
    "Graphwalks bfs>128k": "2024-04-18",
    "MRCR-v2 1M": "2025-04-14",
    "AA-LCR": "2025-09-10",
    "HealthBench": "2025-05-12",
    "GDPval": "2025-09-25",
    "OSWorld": "2024-04-11",
    "Vending-Bench 2(no limited)": "2025-11-19",
    "CritPT": "2025-04-28",
    "Claw-Eval": "2026-03-05",
    "DeepPlanning": "2026-02-10",
    "APEX-Agents": "2026-01-22",
    "MATH": "2021-03-02",
    "GSM8K": "2021-10-27",
    "MMLU": "2020-09-07",
    "MMLU-Pro": "2024-06-18",
    "BBH": "2022-10-17",
    "DROP": "2018-10-28",
    "HellaSwag": "2019-05-19",
    "PIQA": "2019-11-06",
    "WinoGrande": "2019-10-30",
    "HumanEval": "2021-07-07",
    "MBPP": "2021-08-16",
    "DocVQA": "2020-07-20",
    "OCRBench": "2023-10-20",
    "MMMU": "2023-11-27",
    "MMMU-Pro": "2024-09-05",
    "MathVista": "2023-10-03",
    "LongVideoBench": "2024-04-24",
    "LVBench": "2024-06-06",
    "LiveBench": "2024-06-07",
    "Aider Polyglot": "2024-12-21",
    "Codeforces-Rating(no limited)": "2024-04-01",
    "IFBench": "2025-03-17",
    "IFBench-Pro": "2026-04-09",
    "SWE-Lancer(no limited)": "2025-02-19",
    "Multi-SWE-Bench": "2025-04-29",
    "SciCode": "2024-09-26",
    "CyberGym": "2025-06-06",
    "NL2Repo": "2025-12-18",
    "VitaBench": "2025-10-14",
    "Toolathlon": "2025-07-15",
    "MCP Atlas": "2025-09-12",
    "BFCL-v4": "2025-04-22",
    "Seal-0": "2025-06-13",
    "Finance Agent v1.1": "2025-08-07",
    "HealthBench Hard": "2025-05-12",
    "WorldVQA": "2025-03-19",
    "VisuLogic": "2025-01-21",
    "BabyVision": "2025-07-31",
    "MotionBench": "2024-10-31",
    "Video-MMMU": "2025-01-09",
    "LongBench-v2": "2024-12-19",
    "RULER": "2024-04-05",
    "MRCR 1M": "2024-12-05",
    "Terminal Bench 2.1": "2026-05-20",
    "FSD": "2024-06-01",
}

SOURCE_DEFINITIONS = [
    {
        "id": "hf_leaderboard",
        "name": "HuggingFace Hub / Open LLM Leaderboard",
        "kind": "dataset_search",
        "endpoint": "https://huggingface.co/api/datasets?search=benchmark&limit=20&sort=likes&direction=-1",
        "fallback_endpoint": "https://huggingface.co/api/spaces/open-llm-leaderboard/open_llm_leaderboard",
        "timeout_seconds": 6.0,
        "description": "拉取 HF Hub 上最新的热门评测基准数据集（likes/downloads/最近更新），用于校准 hf_likes 与 hf_downloads 元数据。",
    },
    {
        "id": "github_benchmarks",
        "name": "GitHub Benchmark Repositories",
        "kind": "repo_metadata",
        "endpoint": "https://api.github.com/repos/{repo}",
        "fallback_endpoint": "https://github.com/{repo}",
        "timeout_seconds": 6.0,
        "description": "抓取 SWE-bench / LiveCodeBench / ARC-AGI-2 / GPQA / Terminal-Bench 等权威基准仓库的 stars / forks / pushed_at。",
    },
    {
        "id": "live_arena_feeds",
        "name": "Live Arena & Vendor Model Card Feeds",
        "kind": "leaderboard_incremental",
        "endpoint": "https://artificialanalysis.ai/api/v2/data/llms/models",
        "fallback_endpoint": "https://openrouter.ai/api/v1/models",
        "timeout_seconds": 6.0,
        "description": "跟踪公开模型目录中的模型及发布信息；不作为技术报告得分来源。",
    },
    {
        "id": "vendor_reports",
        "name": "官方厂商技术报告与模型卡",
        "kind": "vendor_report_tables",
        "timeout_seconds": 7.0,
        "description": "读取厂商发布的结构化 Benchmark 表格，保留出处和原值，不向报告行填充模拟分数。",
    },
    {
        "id": "official_benchmark_boards",
        "name": "独立 Benchmark 官方榜单",
        "kind": "official_board_scores",
        "description": "抓取各赛道官方成绩；逐项记录抓取状态、口径与有效模型数。",
    },
]

DEFAULT_SCHEDULE = {
    "cron_hour": 2,
    "cron_minute": 0,
    "timezone": "UTC",
    "enabled": True,
}


def tier_for_bhi(bhi: float | None) -> str:
    if bhi is None:
        return "Unknown"
    if bhi >= TIER_EXCELLENT:
        return "Excellent"
    if bhi >= TIER_HEALTHY:
        return "Healthy"
    if bhi >= TIER_MODERATE:
        return "Moderate"
    return "Saturated"


def release_scope_for_name(benchmark_name: str) -> str:
    lower = str(benchmark_name).lower()
    if any(tag in lower for tag in ("2024", "2025", "2026", "2027")):
        return "rolling_update"
    if "v2" in lower or "v3" in lower or "pro" in lower or "hard" in lower:
        return "versioned"
    return "static"


def today_iso() -> str:
    return date.today().isoformat()