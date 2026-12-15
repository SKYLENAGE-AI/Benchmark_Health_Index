"""Verified text benchmark tables from DeepMind and open-weight model cards."""
from __future__ import annotations


def _models(*rows: tuple[str, str, str, str]) -> dict[str, dict[str, str]]:
    return {label.casefold(): {"name": name, "vendor": vendor, "date": released}
            for label, name, vendor, released in rows}


_LLAMA_CARD = "https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama4/MODEL_CARD.md"
_LLAMA_BASE_BENCHMARKS = ("MMLU", "MMLU-Pro", "MATH", "MBPP", "TydiQA", "ChartQA", "DocVQA")
_LLAMA_INSTRUCT_BENCHMARKS = (
    "MMMU", "MMMU Pro^", "MathVista", "ChartQA", "DocVQA (test)",
    "LiveCodeBench (10/01/2024-02/01/2025)", "MMLU Pro", "GPQA Diamond", "MGSM",
)
_PHI_BENCHMARKS = (
    "Arena Hard", "BigBench Hard (0-shot, CoT)", "MMLU (5-shot)", "MMLU-Pro (0-shot, CoT)",
    "ARC Challenge (10-shot)", "BoolQ (2-shot)", "GPQA (0-shot, CoT)", "HellaSwag (5-shot)",
    "OpenBookQA (10-shot)", "PIQA (5-shot)", "Social IQA (5-shot)", "TruthfulQA (MC2) (10-shot)",
    "Winogrande (5-shot)", "Multilingual MMLU (5-shot)", "MGSM (0-shot, CoT)",
    "GSM8K (8-shot, CoT)", "MATH (0-shot, CoT)",
)
_NEMOTRON_BENCHMARKS = (
    "MMLU-Pro", "AIME25 (no tools)", "AIME25 (with tools)", "GPQA (no tools)", "GPQA (with tools)",
    "LiveCodeBench (v6 2025-08–2025-05)", "SciCode (subtask)", "HLE (no tools)", "HLE (with tools)",
    "MiniF2F pass@1", "MiniF2F pass@32", "Terminal Bench (hard subset)", "SWE-Bench (OpenHands)",
    "TauBench V2 (Airline)", "TauBench V2 (Retail)", "TauBench V2 (Telecom)", "TauBench V2 (Average)",
    "BFCL v4", "IFBench (prompt)", "Scale AI Multi Challenge", "Arena-Hard-V2 (Hard Prompt)",
    "Arena-Hard-V2 (Creative Writing)", "Arena-Hard-V2 (Average)", "AA-LCR", "RULER-100@256k",
    "RULER-100@512k", "RULER-100@1M", "MMLU-ProX (avg over langs)", r"WMT24++ (en-\>xx)",
)

_KIMI_K3_BENCHMARKS = (
    "GPQA Diamond", "CritPt", "AA-LCR", "DeepSWE", "ProgramBench", "Terminal-Bench 2.1", "FrontierSWE",
    "SWE-Marathon", "PostTrainBench", "MLS-Bench-Lite", "SciCode", "Kimi Code Bench 2.0", "BrowseComp",
    "DeepSearchQA (F1)", "ResearchRubrics", "Toolathlon-Verified", "MCPMark-Verified", "MCP-Atlas",
    "AutomationBench", "JobBench", "Agents' Last Exam", "APEX-Agents", "OfficeQA Pro", "SpreadsheetBench 2",
    "OSWorld-Verified", "OSWorld 2.0", "SaaS-Bench", "τ³-Banking", "Harvey Lab-AA", "CorpFin v2", "Finance Agent v2",
    "Legal Research Bench", "WorldVQA ForceAnswer", "OmniDocBench", "PerceptionBench", "Video-MME (w. sub)",
    "MMVU", "BabyVision w/ python",
)
_KIMI_K26_BENCHMARKS = (
    "HLE-Full (w/ tools)", "BrowseComp", "DeepSearchQA (f1-score)", "DeepSearchQA (accuracy)", "WideSearch (item-f1)",
    "Toolathlon", "MCPMark", "Claw Eval (pass^3)", "Claw Eval (pass@3)", "APEX-Agents", "OSWorld-Verified",
    "Terminal-Bench 2.0 (Terminus-2)", "SWE-Bench Pro", "SWE-Bench Multilingual", "SWE-Bench Verified", "SciCode",
    "OJBench (python)", "LiveCodeBench (v6)", "HLE-Full", "AIME 2026", "HMMT 2026 (Feb)", "IMO-AnswerBench",
    "GPQA-Diamond", "MMMU-Pro", "MMMU-Pro (w/ python)", "CharXiv (RQ)", "CharXiv (RQ) (w/ python)",
    "MathVision", "MathVision (w/ python)", "BabyVision", "BabyVision (w/ python)", "V* (w/ python)",
)

ADDITIONAL_REPORTS: tuple[dict, ...] = (
    {
        "id": "moonshot_kimi_k3_card", "vendor": "Moonshot", "format": "markdown", "keep_header_sup": True,
        "url": "https://huggingface.co/moonshotai/Kimi-K3/raw/main/README.md",
        "benchmarks": _KIMI_K3_BENCHMARKS, "bare_percent": _KIMI_K3_BENCHMARKS,
        "models": _models(
            ("Kimi K3 (max)", "Kimi-K3 (max)", "Moonshot", ""),
            ("Claude Fable 5 (max, w/ fallback)", "Claude Fable 5 (max, w/ fallback)", "Anthropic", ""),
            ("GPT-5.6 Sol (max)", "GPT-5.6 Sol (max)", "OpenAI", ""),
            ("Claude Opus 4.8 (max)", "Claude Opus 4.8 (max)", "Anthropic", ""),
            ("GPT-5.5 (xhigh)", "GPT-5.5 (xhigh)", "OpenAI", ""),
            ("GLM-5.2 (max)", "GLM-5.2 (max)", "Zhipu", ""),
        ),
    },
    {
        "id": "moonshot_kimi_k2_6_card", "vendor": "Moonshot", "format": "markdown", "keep_header_sup": True,
        "url": "https://huggingface.co/moonshotai/Kimi-K2.6/raw/main/README.md",
        "benchmarks": _KIMI_K26_BENCHMARKS, "bare_percent": _KIMI_K26_BENCHMARKS,
        "models": _models(
            ("Kimi K2.6", "Kimi-K2.6", "Moonshot", ""),
            ("GPT-5.4 (xhigh)", "GPT-5.4 (xhigh)", "OpenAI", ""),
            ("Claude Opus 4.6 (max effort)", "Claude Opus 4.6 Thinking (Max)", "Anthropic", ""),
            ("Gemini 3.1 Pro (thinking high)", "Gemini 3.1 Pro Thinking (High)", "Google", "2026-02-19"),
            ("Kimi K2.5", "Kimi-K2.5", "Moonshot", ""),
        ),
    },
    {
        "id": "google_gemini_4_carbon_card", "vendor": "Google",
        "url": "https://deepmind.google/models/model-cards/gemini-4-carbon/", "tables": (1,),
        "context_columns": ("Notes",),
        "benchmarks": (
            "Vals Index v2.2", "SWE-sweep", "FrontierSWE 2", "Terminal-Bench 4.0 (AA)", "Agents' Last Exam v1.1",
            "OSWorld-2.1", "AutomationBench", "Chartography", "Blueprint-Bench 2", "GraphWalks", "RiemannBench",
            "Terminal-Bench-Science 0.1 (AA)", "CWE-bench", "ExploitGym", "SEC-bench Pro",
        ),
        "models": _models(
            ("Gemini 4 Carbon", "Gemini 4 Carbon", "Google", ""),
            ("Gemini 4 Argon", "Gemini 4 Argon", "Google", ""),
            ("GPT-6 Astra", "GPT-6 Astra", "OpenAI", ""),
            ("Claude Opus 5.5", "Claude Opus 5.5", "Anthropic", ""),
            ("Claude Fable 5.1", "Claude Fable 5.1", "Anthropic", ""),
        ),
    },
    {
        "id": "google_gemini_3_1_pro_card", "vendor": "Google",
        "url": "https://deepmind.google/models/model-cards/gemini-3-1-pro/", "tables": (1,),
        "context_columns": ("Notes",), "score_qualifiers": ("(Codex)",),
        "benchmark_labels": {
            "Humanity's Last Exam Academic reasoning (full set, text + MM)": "Humanity's Last Exam (full set, text + MM)",
            "ARC-AGI-2 Abstract reasoning puzzles": "ARC-AGI-2",
            "GPQA Diamond Scientific knowledge": "GPQA Diamond",
            "Terminal-Bench 2.0 Agentic terminal coding": "Terminal-Bench 2.0",
            "SWE-Bench Verified Agentic coding": "SWE-Bench Verified",
            "SWE-Bench Pro (Public) Diverse agentic coding tasks": "SWE-Bench Pro (Public)",
            "SciCode Scientific research coding": "SciCode",
            "APEX-Agents Long horizon professional tasks": "APEX-Agents",
            "τ2-bench Agentic and tool use": "τ2-bench",
            "MCP Atlas Multi-step workflows using MCP": "MCP Atlas",
            "BrowseComp Agentic search": "BrowseComp",
            "MMMU-Pro Multimodal understanding and reasoning": "MMMU-Pro",
            "MMMLU Multilingual Q&A": "MMMLU",
            "MRCR v2 (8-needle) Long context performance": "MRCR v2 (8-needle)",
        },
        "models": _models(
            ("Gemini 3.1 Pro Thinking (High)", "Gemini 3.1 Pro Thinking (High)", "Google", "2026-02-19"),
            ("Gemini 3 Pro Thinking (High)", "Gemini 3 Pro Thinking (High)", "Google", ""),
            ("Sonnet 4.6 Thinking (Max)", "Claude Sonnet 4.6 Thinking (Max)", "Anthropic", ""),
            ("Opus 4.6 Thinking (Max)", "Claude Opus 4.6 Thinking (Max)", "Anthropic", ""),
            ("GPT-5.2 Thinking (xhigh)", "GPT-5.2 Thinking (xhigh)", "OpenAI", ""),
            ("GPT-5.3-Codex Thinking (xhigh)", "GPT-5.3-Codex Thinking (xhigh)", "OpenAI", ""),
        ),
    },
    {
        "id": "google_gemma_4_card", "vendor": "Google",
        "url": "https://huggingface.co/google/gemma-4-31B-it/raw/main/README.md", "format": "markdown",
        "models": _models(
            ("Gemma 4 31B", "Gemma-4-31B-it", "Google", ""),
            ("Gemma 4 26B A4B", "Gemma-4-26B-A4B-it", "Google", ""),
            ("Gemma 4 12B Unified", "Gemma-4-12B-it", "Google", ""),
            ("Gemma 4 E4B", "Gemma-4-E4B-it", "Google", ""),
            ("Gemma 4 E2B", "Gemma-4-E2B-it", "Google", ""),
            ("Gemma 3 27B (no think)", "Gemma-3-27B-it", "Google", "2025-03-12"),
        ),
        "benchmarks": (
            "MMLU Pro", "AIME 2026 no tools", "LiveCodeBench v6", "GPQA Diamond", "Tau2 (average over 3)",
            "HLE no tools", "HLE with search", "BigBench Extra Hard", "MMMLU", "MMMU Pro", "MATH-Vision",
            "MedXPertQA MM", "MRCR v2 8 needle 128k (average)",
        ),
    },
    {
        "id": "meta_llama_4_base_card", "vendor": "Meta", "url": _LLAMA_CARD, "format": "markdown",
        "tables": (3,), "benchmarks": _LLAMA_BASE_BENCHMARKS, "bare_percent": _LLAMA_BASE_BENCHMARKS,
        "models": _models(
            ("Llama 3.1 70B", "Llama-3.1-70B-Base", "Meta", "2024-07-23"),
            ("Llama 3.1 405B", "Llama-3.1-405B-Base", "Meta", "2024-07-23"),
            ("Llama 4 Scout", "Llama-4-Scout-17B-Base", "Meta", "2025-04-05"),
            ("Llama 4 Maverick", "Llama-4-Maverick-17B-128E-Base", "Meta", "2025-04-05"),
        ),
    },
    {
        "id": "meta_llama_4_instruct_card", "vendor": "Meta", "url": _LLAMA_CARD, "format": "markdown",
        "tables": (4,), "benchmarks": _LLAMA_INSTRUCT_BENCHMARKS, "bare_percent": _LLAMA_INSTRUCT_BENCHMARKS,
        "models": _models(
            ("Llama 3.3 70B", "Llama-3.3-70B-Instruct", "Meta", "2024-12-06"),
            ("Llama 3.1 405B", "Llama-3.1-405B-Instruct", "Meta", "2024-07-23"),
            ("Llama 4 Scout", "Llama-4-Scout-17B", "Meta", "2025-04-05"),
            ("Llama 4 Maverick", "Llama-4-Maverick-17B-128E", "Meta", "2025-04-05"),
        ),
    },
    {
        "id": "microsoft_phi_4_mini_card", "vendor": "Microsoft", "format": "markdown",
        "url": "https://huggingface.co/microsoft/Phi-4-mini-instruct/raw/main/README.md",
        "benchmarks": _PHI_BENCHMARKS, "bare_percent": _PHI_BENCHMARKS,
        "models": _models(
            ("Phi-4 mini-Ins", "Phi-4-mini-instruct", "Microsoft", "2025-02-26"),
            ("Phi-3.5-mini-Ins", "Phi-3.5-mini-instruct", "Microsoft", "2024-08-20"),
            ("Llama-3.2-3B-Ins", "Llama-3.2-3B-Instruct", "Meta", "2024-09-25"),
            ("Llama-3.1-8B-Ins", "Llama-3.1-8B-Instruct", "Meta", "2024-07-23"),
            ("Gemma2-9B-Ins", "Gemma-2-9B-it", "Google", ""),
            ("GPT-4o-mini-2024-07-18", "GPT-4o-mini", "OpenAI", "2024-07-18"),
        ),
    },
    {
        "id": "nvidia_nemotron_3_nano_card", "vendor": "NVIDIA", "format": "markdown",
        "url": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/raw/main/README.md",
        "benchmarks": _NEMOTRON_BENCHMARKS, "bare_percent": _NEMOTRON_BENCHMARKS,
        "models": _models(
            ("NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "NVIDIA", "2025-12-15"),
            ("Qwen3-30B-A3B-Thinking-2507", "Qwen3-30B-A3B-Thinking-2507", "Alibaba", ""),
            ("GPT-OSS-20B", "gpt-oss-20b", "OpenAI", "2025-08-05"),
        ),
    },
)
