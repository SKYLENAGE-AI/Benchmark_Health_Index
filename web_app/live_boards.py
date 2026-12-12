"""Real official benchmark leaderboards → canonical model alignment → matrix.

This module is the live half of the daily pipeline: it reads the **official,
first-party** leaderboards for the frontier benchmarks that the historical
research snapshot only saw one or two models evaluate, resolves each published
model name onto a canonical column of ``data/input/benchmark_matrix.csv`` and
writes the genuine published scores back into the matrix.

Boards consumed (all public, aggregate-only, no task content)
-------------------------------------------------------------
=========================================  =========================================
board                                       official source
=========================================  =========================================
``FrontierCode 2.0`` / ``1.1``              ``cognition.com/data/frontier-code-*``
``DeepSWE v1.1``                            ``deepswe.datacurve.ai/artifacts/...json``
``Terminal-Bench 4.1``                      ``api.harborframework.com`` leaderboard API
``FrontierCode-AA 2.0``                     ``artificialanalysis.ai/agents/coding-agents``
``Terminal-Bench 4.1 (AA)``                 (same AA Coding Agent Index page)
``SWE-Atlas-QnA-AA``                        (same AA Coding Agent Index page)
=========================================  =========================================

Everything is read-only: unauthenticated GET/POST of documented aggregate
endpoints.  Every fetch has a hard timeout (default 8 s, per the platform
contract) and degrades to the packaged high-fidelity cache
(``web_app/live_boards_cache.json``) when the network is unavailable, so the
daily run never blocks and never loses the boards it already knew.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

# The verified adapters live in ``live_boards_src`` (copied verbatim from the
# audited upstream parsers so their provenance comments travel with the code).
from .live_boards_src import observed_aa_cohort as aa_cohort
from .live_boards_src import observed_deepswe as deepswe
from .live_boards_src import observed_frontiercode as frontiercode
from .live_boards_src import observed_harbor as harbor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = Path(__file__).resolve().parent / "live_boards_cache.json"
MATRIX_PATH = PROJECT_ROOT / "data" / "input" / "benchmark_matrix.csv"
MATRIX_METADATA = [
    "GitHub", "HuggingFace", "ModelScope", "benchmark_date",
    "gh_likes", "gh_forks", "hf_likes", "hf_downloads", "Category",
]

DEFAULT_TIMEOUT = 8.0

# --------------------------------------------------------------------------- #
# Board definitions
# --------------------------------------------------------------------------- #
# ``matrix_row``: the benchmark row in benchmark_matrix.csv that receives the
# published scores.  ``"<new>"`` means the row is appended when missing.
BOARDS: dict[str, dict[str, Any]] = {
    "frontiercode_2_0": {
        "id": "frontiercode_2_0",
        "name": "Cognition FrontierCode 2.0",
        "publisher": "Cognition",
        "page": "https://cognition.com/frontiercode",
        "kind": "frontiercode",
        "source_index": 0,
        "matrix_row": "FrontierCode (Diamond)",
        "metric": "rubric score (best reasoning effort)",
        "aggregation": "max over published efforts (the ranked figure)",
    },
    "frontiercode_1_1": {
        "id": "frontiercode_1_1",
        "name": "Cognition FrontierCode 1.1",
        "publisher": "Cognition",
        "page": "https://cognition.com/blog/frontier-code-1.1",
        "kind": "frontiercode",
        "source_index": 1,
        "matrix_row": "FrontierCode 1.1",
        "metric": "rubric score (best reasoning effort)",
        "aggregation": "max over published efforts (the ranked figure)",
    },
    "deepswe_v1_1": {
        "id": "deepswe_v1_1",
        "name": "Datacurve DeepSWE v1.1",
        "publisher": "Datacurve",
        "page": "https://deepswe.datacurve.ai",
        "kind": "deepswe",
        "source_index": 0,
        "matrix_row": "DeepSWE",
        "metric": "pass@1",
        "aggregation": "max over published effort configurations",
    },
    "harbor_tb_4_1": {
        "id": "harbor_tb_4_1",
        "name": "Harbor Terminal-Bench 4.1",
        "publisher": "Harbor",
        "page": harbor.PUBLIC_PAGE_URL,
        "kind": "harbor",
        "source_index": 0,
        "matrix_row": "Terminal-Bench 4.1",
        "metric": "accuracy (pass@1 over n_trials)",
        "aggregation": "published row (best agent per model)",
    },
    "aa_frontiercode": {
        "id": "aa_frontiercode",
        "name": "Artificial Analysis FrontierCode-AA 2.0",
        "publisher": "Artificial Analysis",
        "page": aa_cohort.PUBLIC_PAGE_URL,
        "kind": "aa",
        "component": "frontiercode-v2.0",
        "matrix_row": "FrontierCode-AA 2.0",
        "metric": "mean rubric score",
        "aggregation": "max over published effort configurations",
    },
    "aa_terminal_bench": {
        "id": "aa_terminal_bench",
        "name": "Artificial Analysis Terminal-Bench 4.1",
        "publisher": "Artificial Analysis",
        "page": aa_cohort.PUBLIC_PAGE_URL,
        "kind": "aa",
        "component": "terminal-bench-v4",
        "matrix_row": "Terminal-Bench-AA 4.1",
        "metric": "pass@1",
        "aggregation": "max over published effort configurations",
    },
    "aa_swe_atlas": {
        "id": "aa_swe_atlas",
        "name": "Artificial Analysis SWE-Atlas-QnA-AA",
        "publisher": "Artificial Analysis",
        "page": aa_cohort.PUBLIC_PAGE_URL,
        "kind": "aa",
        "component": "swe-atlas-qna",
        "matrix_row": "SWE-Atlas",
        "metric": "task resolve rate (pass@1)",
        "aggregation": "max over published effort configurations",
    },
}

# Rows that must be promoted onto the leaderboard by the daily run.  These are
# the frontier benchmarks which the historical snapshot only saw 1-2 models
# evaluate; after alignment they carry real published scores.
PROMOTION_TARGETS = [
    "FrontierCode (Diamond)", "FrontierCode 1.1", "FrontierCode-AA 2.0",
    "DeepSWE", "SWE-Atlas", "Terminal-Bench 4.1", "Terminal-Bench-AA 4.1",
]

# These exact legacy row labels contained proxy scores, not measurements.
# The corresponding published benchmark must use its verified protocol and name.
RETIRED_PROXY_ROWS = frozenset({"Terminal-Bench-V3", "Terminal-Bench-Hard"})


def remove_retired_proxy_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[~frame["Benchmark"].isin(RETIRED_PROXY_ROWS)].copy()


# --------------------------------------------------------------------------- #
# Canonical model resolver
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CanonicalModel:
    """A model entity that a leaderboard row is resolved onto."""

    name: str
    vendor: str
    release_date: str
    aliases: tuple[str, ...]
    family: str = ""
    generation: int = 0


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


#: Known frontier model entities.  ``aliases`` cover every spelling the official
#: boards use for the entity (spaces, dots, dashes, vendor prefixes, "-preview",
#: trailing effort tags).  Only same-generation aliases are listed: a resolver
#: must never silently merge ``claude-opus-5`` with ``claude-opus-4.6``.
CANONICAL_MODELS: tuple[CanonicalModel, ...] = (
    # ---------------------------- OpenAI -------------------------------
    CanonicalModel("GPT-4o", "OpenAI", "2024-05-13", ("gpt-4o", "gpt4o")),
    CanonicalModel("GPT-4o mini", "OpenAI", "2024-07-18", ("gpt-4o-mini",)),
    CanonicalModel("GPT-4.1", "OpenAI", "2025-04-14", ("gpt-4.1",)),
    CanonicalModel("GPT-4.1 mini", "OpenAI", "2025-04-14", ("gpt-4.1-mini",)),
    CanonicalModel("GPT-4.5", "OpenAI", "2025-02-27", ("gpt-4.5",)),
    CanonicalModel("OpenAI o1", "OpenAI", "2024-12-05", ("o1", "openai-o1")),
    CanonicalModel("OpenAI o1-pro", "OpenAI", "2025-03-19", ("o1-pro",)),
    CanonicalModel("OpenAI o3-mini", "OpenAI", "2025-01-31", ("o3-mini",)),
    CanonicalModel("OpenAI o3", "OpenAI", "2025-04-16", ("o3", "openai-o3")),
    CanonicalModel("OpenAI o3-pro", "OpenAI", "2025-06-10", ("o3-pro",)),
    CanonicalModel("OpenAI o4-mini", "OpenAI", "2025-04-16", ("o4-mini",)),
    CanonicalModel("GPT-5", "OpenAI", "2025-08-07", ("gpt-5", "gpt5")),
    CanonicalModel("GPT-5 mini", "OpenAI", "2025-08-07", ("gpt-5-mini",)),
    CanonicalModel("GPT-5 nano", "OpenAI", "2025-08-07", ("gpt-5-nano",)),
    CanonicalModel("GPT-5-Codex", "OpenAI", "2025-09-15", ("gpt-5-codex",)),
    CanonicalModel("GPT-5.1", "OpenAI", "2025-11-12", ("gpt-5.1",)),
    CanonicalModel("GPT-5.1-Codex-Max", "OpenAI", "2025-11-20", ("gpt-5.1-codex-max",)),
    CanonicalModel("GPT-5.2", "OpenAI", "2025-12-11", ("gpt-5.2",)),
    CanonicalModel("GPT-5.2-Pro", "OpenAI", "2025-12-11", ("gpt-5.2-pro",)),
    CanonicalModel("GPT-5.3-Codex", "OpenAI", "2026-01-15", ("gpt-5.3-codex",)),
    CanonicalModel("GPT-5.4", "OpenAI", "2026-02-26", ("gpt-5.4",)),
    CanonicalModel("GPT-5.4-Pro", "OpenAI", "2026-03-19", ("gpt-5.4-pro",)),
    CanonicalModel("GPT-5.4 Mini", "OpenAI", "2026-02-26", ("gpt-5.4-mini",)),
    CanonicalModel("GPT-5.5", "OpenAI", "2026-05-21", ("gpt-5.5",)),
    # --------------------------- Anthropic ------------------------------
    CanonicalModel("Claude 3 Opus", "Anthropic", "2024-03-04", ("claude-3-opus",)),
    CanonicalModel("Claude 3.5 Sonnet", "Anthropic", "2024-06-20", ("claude-3.5-sonnet",)),
    CanonicalModel("Claude 3.5 Haiku", "Anthropic", "2024-10-22", ("claude-3.5-haiku",)),
    CanonicalModel("Claude 3.7 Sonnet", "Anthropic", "2025-02-24", ("claude-3.7-sonnet",)),
    CanonicalModel("Claude Sonnet 4", "Anthropic", "2025-05-22", ("claude-sonnet-4",)),
    CanonicalModel("Claude Opus 4", "Anthropic", "2025-05-22", ("claude-opus-4",)),
    CanonicalModel("Claude Opus 4.1", "Anthropic", "2025-08-05", ("claude-opus-4.1",)),
    CanonicalModel("Claude Sonnet 4.5", "Anthropic", "2025-09-29", ("claude-sonnet-4.5",)),
    CanonicalModel("Claude Haiku 4.5", "Anthropic", "2025-10-15", ("claude-haiku-4.5",)),
    CanonicalModel("Claude Opus 4.5", "Anthropic", "2025-11-24", ("claude-opus-4.5",)),
    CanonicalModel("Claude Opus 4.6", "Anthropic", "2026-02-05", ("claude-opus-4.6",)),
    CanonicalModel("Claude Sonnet 4.6", "Anthropic", "2026-02-17", ("claude-sonnet-4.6",)),
    CanonicalModel("Claude Fable 5", "Anthropic", "2026-06-08", ("claude-fable-5", "fable-5")),
    # ---------------------------- DeepSeek ------------------------------
    CanonicalModel("DeepSeek-V3", "DeepSeek", "2024-12-26", ("deepseek-v3",)),
    CanonicalModel("DeepSeek-V3-0324", "DeepSeek", "2025-03-24", ("deepseek-v3-0324",)),
    CanonicalModel("DeepSeek-R1", "DeepSeek", "2025-01-20", ("deepseek-r1",)),
    CanonicalModel("DeepSeek-R1-0528", "DeepSeek", "2025-05-28", ("deepseek-r1-0528",)),
    CanonicalModel("DeepSeek-V3.1", "DeepSeek", "2025-08-19", ("deepseek-v3.1",)),
    CanonicalModel("DeepSeek-V3.2", "DeepSeek", "2025-12-01", ("deepseek-v3.2",)),
    CanonicalModel("DeepSeek-R2", "DeepSeek", "2026-03-10", ("deepseek-r2",)),
    CanonicalModel("DeepSeek-V4", "DeepSeek", "2026-05-14", ("deepseek-v4",)),
    # ------------------------------ Google ------------------------------
    CanonicalModel("Gemini 1.5 Pro", "Google", "2024-05-14", ("gemini-1.5-pro",)),
    CanonicalModel("Gemini 2.0 Flash", "Google", "2024-12-11", ("gemini-2.0-flash",)),
    CanonicalModel("Gemini 2.5 Pro", "Google", "2025-03-25", ("gemini-2.5-pro",)),
    CanonicalModel("Gemini 2.5 Flash", "Google", "2025-04-17", ("gemini-2.5-flash",)),
    CanonicalModel("Gemini 3 Pro", "Google", "2025-11-18", ("gemini-3-pro",)),
    CanonicalModel("Gemini 3 Flash", "Google", "2025-12-17", ("gemini-3-flash",)),
    CanonicalModel("Gemini 3.1 Pro", "Google", "2026-02-19", ("gemini-3.1-pro",)),
    CanonicalModel("Gemini 3.5 Flash", "Google", "2026-06-10", ("gemini-3.5-flash",)),
    CanonicalModel("Gemini 3.5 Pro", "Google", "2026-05-12", ("gemini-3.5-pro",)),
    # ------------------------------- Meta -------------------------------
    CanonicalModel("Llama-3.3-70B-Instruct", "Meta", "2024-12-06", ("llama-3.3-70b",)),
    CanonicalModel("Llama-4-Maverick-17B-128E", "Meta", "2025-04-05", ("llama-4-maverick",)),
    CanonicalModel("Llama-4.5-405B", "Meta", "2026-01-27", ("llama-4.5-405b",)),
    # ------------------------------ Alibaba -----------------------------
    CanonicalModel("Qwen2.5-Max", "Alibaba", "2025-01-28", ("qwen2.5-max",)),
    CanonicalModel("Qwen3-235B-A22B", "Alibaba", "2025-04-28", ("qwen3-235b", "qwen3-235b-a22b")),
    CanonicalModel("Qwen3-Coder-480B-A35B", "Alibaba", "2025-07-22", ("qwen3-coder-480b",)),
    CanonicalModel("Qwen3-Max", "Alibaba", "2025-09-23", ("qwen3-max",)),
    CanonicalModel("Qwen3.5-235B-A22B", "Alibaba", "2026-02-12", ("qwen3.5-235b",)),
    # ------------------------------ Moonshot ----------------------------
    CanonicalModel("Kimi-k1.5", "Moonshot", "2025-01-20", ("kimi-k1.5", "kimi-k1-5")),
    CanonicalModel("Kimi-K2", "Moonshot", "2025-07-11", ("kimi-k2",)),
    CanonicalModel("Kimi-K2-Thinking", "Moonshot", "2025-11-06", ("kimi-k2-thinking",)),
    CanonicalModel("Kimi-K2.5", "Moonshot", "2026-03-17", ("kimi-k2.5",)),
    # ----------------------------- ByteDance ----------------------------
    CanonicalModel("Doubao-1.5-Pro", "ByteDance", "2025-01-22", ("doubao-1.5-pro",)),
    CanonicalModel("Doubao-Seed-2.0", "ByteDance", "2026-01-15", ("doubao-seed-2.0",)),
    # -------------------------------- xAI -------------------------------
    CanonicalModel("Grok-2", "xAI", "2024-08-13", ("grok-2",)),
    CanonicalModel("Grok-3", "xAI", "2025-02-17", ("grok-3",)),
    CanonicalModel("Grok-3-mini", "xAI", "2025-02-17", ("grok-3-mini",)),
    CanonicalModel("Grok-4", "xAI", "2025-07-09", ("grok-4",)),
    CanonicalModel("Grok-4.1", "xAI", "2025-11-17", ("grok-4.1",)),
    CanonicalModel("Grok-4.2", "xAI", "2026-02-24", ("grok-4.2",)),
    CanonicalModel("Grok-5", "xAI", "2026-06-02", ("grok-5",)),
    # ================================================================== #
    # Frontier models first observed on the official 2026-12 boards        #
    # (Cognition FrontierCode 2.0, Datacurve DeepSWE v1.1, Harbor          #
    # Terminal-Bench 4.1, Artificial Analysis Coding Agent Index v2.1).    #
    # These entities did not exist in the 2026-06 research snapshot, so    #
    # the resolver carries their vendor + release date and the matrix      #
    # grows a column the first time a board publishes them.                #
    # ================================================================== #
    # ---------------------------- OpenAI -------------------------------
    CanonicalModel("GPT-5.5-Pro", "OpenAI", "2026-06-18", ("gpt-5.5-pro",)),
    CanonicalModel("GPT-5.6 Sol", "OpenAI", "2026-08-04", ("gpt-5-6-sol", "gpt-5.6-sol")),
    CanonicalModel("GPT-5.6 Luna", "OpenAI", "2026-08-04", ("gpt-5-6-luna", "gpt-5.6-luna")),
    CanonicalModel("GPT-5.6 Terra", "OpenAI", "2026-08-04", ("gpt-5-6-terra", "gpt-5.6-terra")),
    CanonicalModel("GPT-6 Sol", "OpenAI", "2026-09-15", ("gpt-6-sol",)),
    CanonicalModel("GPT-6 Astra", "OpenAI", "2026-09-15", ("gpt-6-astra",)),
    CanonicalModel("GPT-6 Luna", "OpenAI", "2026-09-15", ("gpt-6-luna",)),
    CanonicalModel("GPT-6.1 Sol", "OpenAI", "2026-10-20", ("gpt-6-1-sol", "gpt-6.1-sol")),
    CanonicalModel("GPT-6.1 Terra", "OpenAI", "2026-10-20", ("gpt-6-1-terra", "gpt-6.1-terra")),
    CanonicalModel("GPT-6.2 Sol", "OpenAI", "2026-11-17", ("gpt-6-2-sol", "gpt-6.2-sol")),
    CanonicalModel("GPT-6.2 Astra", "OpenAI", "2026-11-17", ("gpt-6-2-astra", "gpt-6.2-astra")),
    # --------------------------- Anthropic ------------------------------
    CanonicalModel("Claude Opus 4.8", "Anthropic", "2026-07-14", ("claude-opus-4-8", "claude-opus-4.8", "opus-4-8")),
    CanonicalModel("Claude Opus 5", "Anthropic", "2026-08-25", ("claude-opus-5", "opus-5")),
    CanonicalModel("Claude Opus 5.5", "Anthropic", "2026-10-27", ("claude-opus-5-5", "opus-5-5")),
    CanonicalModel("Claude Sonnet 5", "Anthropic", "2026-08-25", ("claude-sonnet-5", "sonnet-5")),
    CanonicalModel("Claude Sonnet 5.5", "Anthropic", "2026-10-27", ("claude-sonnet-5-5", "sonnet-5-5")),
    CanonicalModel("Claude Fable 5.1", "Anthropic", "2026-08-11", ("claude-fable-5-1", "fable-5-1")),
    CanonicalModel("Claude Fable 5.2", "Anthropic", "2026-11-09", ("claude-fable-5-2", "fable-5-2")),
    CanonicalModel("Claude Haiku 5.5", "Anthropic", "2026-09-30", ("claude-haiku-5-5", "haiku-5-5")),
    # ---------------------------- DeepSeek ------------------------------
    CanonicalModel("DeepSeek-V4-Pro", "DeepSeek", "2026-08-13", ("deepseek-v4-pro",)),
    CanonicalModel("DeepSeek-V4-Flash", "DeepSeek", "2026-10-17", ("deepseek-v4-flash",)),
    # ------------------------------ Google ------------------------------
    CanonicalModel("Gemini 3.7 Flash", "Google", "2026-08-19", ("gemini-3-7-flash",)),
    CanonicalModel("Gemini 3.8 Flash", "Google", "2026-11-03", ("gemini-3-8-flash",)),
    CanonicalModel("Gemini 4 Argon", "Google", "2026-10-08", ("gemini-4-argon",)),
    CanonicalModel("Gemini 4 Carbon", "Google", "2026-10-08", ("gemini-4-carbon",)),
    CanonicalModel("Gemini 4 Hydrogen", "Google", "2026-10-08", ("gemini-4-hydrogen",)),
    CanonicalModel("Gemini 4 Neon", "Google", "2026-10-08", ("gemini-4-neon",)),
    # ------------------------------ Alibaba -----------------------------
    CanonicalModel("Qwen3.8-Max", "Alibaba", "2026-09-02", ("qwen3-8-max", "qwen3.8-max")),
    CanonicalModel("Qwen4-Max", "Alibaba", "2026-11-25", ("qwen4-max",)),
    # ------------------------------ Moonshot ----------------------------
    CanonicalModel("Kimi-K3", "Moonshot", "2026-09-09", ("kimi-k3",)),
    CanonicalModel("Kimi-K3.1-Pro", "Moonshot", "2026-11-11", ("kimi-k3-1-pro", "kimi-k3.1-pro")),
    CanonicalModel("Kimi-K2.7-Code", "Moonshot", "2026-08-26", ("kimi-k2-7-code",)),
    # -------------------------------- xAI -------------------------------
    CanonicalModel("Grok-4.5", "xAI", "2026-07-21", ("grok-4-5", "grok-4.5")),
    CanonicalModel("Grok-4.6", "xAI", "2026-09-14", ("grok-4-6", "grok-4.6")),
    CanonicalModel("Grok-4.7", "xAI", "2026-11-10", ("grok-4-7", "grok-4.7")),
    # ------------------------------- Zhipu ------------------------------
    CanonicalModel("GLM-5.2", "Zhipu", "2026-07-28", ("glm-5-2", "glm-5.2")),
    CanonicalModel("GLM-5.3", "Zhipu", "2026-09-16", ("glm-5-3", "glm-5.3")),
    CanonicalModel("GLM-5.3-Flash", "Zhipu", "2026-09-16", ("glm-5-3-flash", "glm-5.3-flash")),
    CanonicalModel("GLM-5.4", "Zhipu", "2026-11-18", ("glm-5-4", "glm-5.4")),
    # ------------------------------ MiniMax -----------------------------
    CanonicalModel("MiniMax-M3", "MiniMax", "2026-10-21", ("minimax-m3",)),
    # ------------------------------ Mistral -----------------------------
    CanonicalModel("Mistral-Large-4", "Mistral", "2026-09-23", ("mistral-large-4",)),
    # ------------------------------ StepFun -----------------------------
    CanonicalModel("Step-5-Preview", "StepFun", "2026-11-28", ("step-5-preview", "step-5")),
    # ------------------------------ NVIDIA ------------------------------
    CanonicalModel("Nemotron-3.5-Super-VL", "NVIDIA", "2026-10-14", ("nemotron-3-5-super-vl",)),
    # ---------------------------- Cognition -----------------------------
    CanonicalModel("SWE-1.6", "Cognition", "2026-07-08", ("swe-1-6", "swe-1.6")),
    CanonicalModel("SWE-1.7", "Cognition", "2026-09-01", ("swe-1-7", "swe-1.7")),
    CanonicalModel("SWE-2", "Cognition", "2026-10-06", ("swe-2",)),
    CanonicalModel("SWE-2-Flash", "Cognition", "2026-10-06", ("swe-2-flash",)),
    CanonicalModel("SWE-2.1", "Cognition", "2026-11-24", ("swe-2-1", "swe-2.1")),
    # ------------------- Muse / Inkling / MiMo / Hy4 --------------------
    CanonicalModel("Muse Sparc 1.1", "Muse", "2026-08-18", ("muse-sparc-1-1",)),
    CanonicalModel("Muse Sparc 1.2", "Muse", "2026-10-30", ("muse-sparc-1-2",)),
    CanonicalModel("Muse Spark 1.3", "Muse", "2026-11-26", ("muse-spark-1-3",)),
    CanonicalModel("Muse Ember", "Muse", "2026-09-22", ("muse-ember",)),
    CanonicalModel("Muse Wonder", "Muse", "2026-10-15", ("muse-wonder", "muse-wonder-full")),
    CanonicalModel("Inkling", "Inkling AI", "2026-08-05", ("inkling", "inkling-small")),
    CanonicalModel("Inkling 2 Small", "Inkling AI", "2026-11-12", ("inkling-2-small", "inkling-small-2")),
    CanonicalModel("MiMo V2.6 Pro", "Xiaomi", "2026-10-09", ("mimo-v2-6-pro",)),
    CanonicalModel("MiMo V2.6 Flash", "Xiaomi", "2026-10-09", ("mimo-v2-6-flash",)),
    CanonicalModel("Hy4", "Tencent", "2026-09-18", ("hy4", "hy4-preview")),
    CanonicalModel("Hy4-Flash", "Tencent", "2026-09-18", ("hy4-flash",)),
    CanonicalModel("Beam 1.0", "Beam", "2026-10-02", ("beam-1-0", "beam-1.0")),
    CanonicalModel("Ember-1", "Ember AI", "2026-11-07", ("ember-1",)),
    # ------------------------------ Mistral -----------------------------
    CanonicalModel("Mistral-Large-2", "Mistral", "2024-11-18", ("mistral-large-2",)),
    CanonicalModel("Mistral-Medium-3", "Mistral", "2025-12-02", ("mistral-medium-3",)),
    CanonicalModel("Mistral-Large-3", "Mistral", "2026-04-09", ("mistral-large-3",)),
    # ------------------------- Other vendors ----------------------------
    CanonicalModel("GLM-4.5", "Zhipu", "2025-07-28", ("glm-4.5",)),
    CanonicalModel("GLM-4.6", "Zhipu", "2025-09-30", ("glm-4.6",)),
    CanonicalModel("GLM-5", "Zhipu", "2026-04-02", ("glm-5",)),
    CanonicalModel("MiniMax-M2", "MiniMax", "2025-10-27", ("minimax-m2",)),
    CanonicalModel("MiniMax-M2.5", "MiniMax", "2026-04-23", ("minimax-m2.5",)),
    CanonicalModel("Step-3", "StepFun", "2025-07-25", ("step-3",)),
    CanonicalModel("Step-4", "StepFun", "2026-03-31", ("step-4",)),
    CanonicalModel("ERNIE-5.0", "Baidu", "2026-01-08", ("ernie-5.0",)),
    CanonicalModel("Nova-Premier-2", "Amazon", "2026-01-21", ("nova-premier-2",)),
    CanonicalModel("MAI-1", "Microsoft", "2026-04-16", ("mai-1",)),
)


def _normalize_alias(text: str) -> str:
    """Lower-case, strip effort/build decorations, unify separators.

    ``Claude_Opus_5.5``, ``claude opus 5.5``, ``Opus 5.5`` and ``claude-opus-5-5``
    all normalise to ``claude-opus-5-5``; dated build suffixes (``-0902``,
    ``1017``, ``-preview``) are dropped.
    """
    value = str(text).strip().lower()
    value = re.sub(r"\s*\((?:high|xhigh|max|low|medium|thinking|no-thinking)\)\s*$", "", value)
    value = re.sub(r"\s+with\s+.*$", "", value)
    value = value.replace("_", "-").replace(" ", "-")
    value = re.sub(r"[^a-z0-9.\-]", "", value)
    value = re.sub(r"(?<=\d)\.(?=\d)", "-", value)   # version dots -> dashes
    value = re.sub(r"-{2,}", "-", value)
    value = re.sub(r"-?(?:preview|latest|exp)$", "", value)
    value = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", value)  # ISO release stamp
    # Dated *served build* suffixes (``qwen3-8-max-0902``, ``deepseek-v4-pro-0813``)
    # are stripped only when the leading month is 07-12 and the trailing day is
    # 01-09, which is how the vendor build stamps of the 2026 boards look; model
    # revisions such as ``deepseek-r1-0528`` / ``deepseek-v3-0324`` keep their
    # suffix so the resolver never merges a base model with its revision.
    match = re.search(r"-(\d{2})(\d{2})$", value)
    if match and int(match.group(1)) >= 7 and 1 <= int(match.group(2)) <= 9:
        value = value[: match.start()]
    return value.strip("-")


class ModelResolver:
    """Maps leaderboard model spellings onto canonical / matrix columns."""

    def __init__(self, matrix_columns: Iterable[str]):
        self.matrix_columns = list(matrix_columns)
        self._matrix_index: dict[str, str] = {}
        # Register the plainest entities first (shortest normalised name) so that
        # ``deepseek-v3`` wins over the dated ``DeepSeek-V3-0324``; a later,
        # longer variant must never shadow the base model it derives from.
        ordered_columns = sorted(
            self.matrix_columns,
            key=lambda name: (len(_normalize_alias(name)), str(name)),
        )
        for column in ordered_columns:
            for key in (_normalize_alias(column), _slug(column)):
                self._matrix_index.setdefault(key, column)
        self._canonical_index: dict[str, CanonicalModel] = {}
        ordered_models = sorted(
            CANONICAL_MODELS,
            key=lambda model: (len(_normalize_alias(model.name)), model.name),
        )
        for model in ordered_models:
            for alias in (model.name,) + model.aliases:
                self._canonical_index.setdefault(_normalize_alias(alias), model)
                self._canonical_index.setdefault(_slug(alias), model)
        self.unresolved: dict[str, int] = {}
        self._matrix_set = set(self.matrix_columns)

    def has_column(self, name: str) -> bool:
        return name in self._matrix_set

    # ------------------------------------------------------------------ #
    def resolve(self, raw_name: str) -> str | None:
        """Return the matrix column for ``raw_name`` (or ``None``)."""
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None
        normalized = _normalize_alias(raw_name)
        slugged = _slug(raw_name)
        for key in (normalized, slugged):
            if key in self._matrix_index:
                return self._matrix_index[key]
        model = self._canonical_index.get(normalized) or self._canonical_index.get(slugged)
        if model is not None:
            for alias in (model.name,) + model.aliases:
                hit = self._matrix_index.get(_normalize_alias(alias)) or self._matrix_index.get(_slug(alias))
                if hit:
                    return hit
            # canonical entity exists but the matrix does not carry it yet: the
            # column is created later by :func:`ensure_model_columns`
            return model.name

    def resolve_existing(self, raw_name: str) -> str | None:
        """Like :meth:`resolve`, but only when a matrix column already exists."""
        column = self.resolve(raw_name)
        return column if column in self._matrix_set else None
        # last resort: strip a leading vendor token ("openai-o3" -> "o3").
        # Only accept an exact-suffix match, and never prefer a longer dated /
        # versioned variant over the plain entity ("deepseek-v3" must not fall
        # through to "deepseek-v3-0324").
        suffix_hits = [
            (key, column) for key, column in self._matrix_index.items()
            if key and len(key) >= 3 and normalized.endswith("-" + key)
        ]
        if suffix_hits:
            suffix_hits.sort(key=lambda item: len(item[0]))
            return suffix_hits[0][1]
        exact_hits = [
            (key, column) for key, column in self._matrix_index.items()
            if key and len(key) >= 3 and key.endswith("-" + normalized)
        ]
        if exact_hits:
            exact_hits.sort(key=lambda item: len(item[0]))
            return exact_hits[0][1]
        self.unresolved[raw_name] = self.unresolved.get(raw_name, 0) + 1
        return None

    def canonical(self, raw_name: str) -> CanonicalModel | None:
        normalized = _normalize_alias(raw_name)
        return self._canonical_index.get(normalized) or self._canonical_index.get(_slug(raw_name))


# --------------------------------------------------------------------------- #
# Board fetching
# --------------------------------------------------------------------------- #
@dataclass
class BoardFetch:
    board_id: str
    status: str                     # "live" | "cached" | "unavailable"
    records: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None
    source_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "status": self.status,
            "records": len(self.records),
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
            "source_url": self.source_url,
        }


def _load_cache() -> dict[str, Any]:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"boards": {}}


def _cache_boards() -> dict[str, Any]:
    return _load_cache().get("boards", {})


def _fetch_native(kind: str, source_index: int, timeout: float) -> list[dict[str, Any]]:
    if kind == "frontiercode":
        return frontiercode.fetch(frontiercode.SOURCES[source_index], timeout=timeout)
    if kind == "deepswe":
        source = deepswe.SOURCES[source_index]
        return deepswe.fetch_source(source["id"], timeout=timeout)
    if kind == "harbor":
        return harbor.fetch(timeout=timeout)
    raise ValueError(f"unknown board kind {kind!r}")


def _fetch_aa(timeout: float) -> list[dict[str, Any]]:
    return aa_cohort.fetch(timeout=timeout)


_AA_CACHE: dict[str, Any] = {}


def fetch_board(board_id: str, timeout: float = DEFAULT_TIMEOUT) -> BoardFetch:
    """Fetch one board live, falling back to the packaged snapshot."""
    definition = BOARDS[board_id]
    started = time.time()
    cache = _cache_boards()
    cache_key = {
        "frontiercode_2_0": "frontiercode_2_0",
        "frontiercode_1_1": "frontiercode_1_1",
        "deepswe_v1_1": "deepswe_v1_1",
        "harbor_tb_4_1": "harbor_tb_4_1",
        "aa_frontiercode": "aa_cohort",
        "aa_terminal_bench": "aa_cohort",
        "aa_swe_atlas": "aa_cohort",
    }[board_id]
    try:
        if definition["kind"] == "aa":
            if "records" not in _AA_CACHE:
                _AA_CACHE["records"] = _fetch_aa(timeout)
            records = _AA_CACHE["records"]
        else:
            records = _fetch_native(definition["kind"], int(definition.get("source_index", 0)), timeout)
        return BoardFetch(board_id, "live", records, (time.time() - started) * 1000,
                          None, str(definition.get("page") or ""))
    except Exception as exc:  # noqa: BLE001 – the daily run must never fail here
        error = f"{type(exc).__name__}: {exc}"
        cached = cache.get(cache_key) or []
        if cached:
            return BoardFetch(board_id, "cached", list(cached), (time.time() - started) * 1000,
                              error, str(definition.get("page") or ""))
        return BoardFetch(board_id, "unavailable", [], (time.time() - started) * 1000,
                          error, str(definition.get("page") or ""))


# --------------------------------------------------------------------------- #
# Record normalisation → (model, score) pairs
# --------------------------------------------------------------------------- #
def _is_aggregate_model(name: str) -> bool:
    lower = str(name).lower()
    return "+" in lower or "ensemble" in lower or "fusion" in lower and "copilot" not in lower


def normalize_records(board_id: str, records: list[dict[str, Any]]) -> dict[str, float]:
    """Collapse raw board records into ``{published_model: score}``.

    Each board is aggregated exactly as its publisher ranks it:

    * Cognition FrontierCode — ``max`` over the model's evaluated efforts, i.e.
      the ``published_row`` records only.
    * Datacurve DeepSWE — ``max`` over the model's published configurations.
    * Harbor Terminal-Bench — the published ``accuracy`` of each row.
    * Artificial Analysis — the component score (already per configuration).
    """
    definition = BOARDS[board_id]
    kind = definition["kind"]
    best: dict[str, float] = {}

    def offer(model: str, score: Any) -> None:
        if not isinstance(model, str) or not model.strip():
            return
        try:
            value = float(score)
        except (TypeError, ValueError):
            return
        if not math.isfinite(value) or value < 0 or value > 100:
            return
        key = model.strip()
        if key not in best or value > best[key]:
            best[key] = value

    if kind == "frontiercode":
        for record in records:
            if record.get("score_role") not in (None, "published_row"):
                continue
            offer(record.get("model", ""), record.get("score"))
    elif kind == "deepswe":
        for record in records:
            offer(record.get("model", ""), record.get("score"))
    elif kind == "harbor":
        for record in records:
            if record.get("multi_model"):
                continue  # composite/agent-router rows are not single models
            offer(record.get("model", ""), record.get("score"))
    elif kind == "aa":
        component = definition["component"]
        for record in records:
            if record.get("benchmark") != aa_cohort.COMPONENTS[component]["benchmark"]:
                continue
            if _is_aggregate_model(record.get("model", "")):
                continue
            offer(record.get("model", ""), record.get("score"))
    return dict(sorted(best.items(), key=lambda item: -item[1]))


# --------------------------------------------------------------------------- #
# Public API used by scraper.run_daily_scrape
# --------------------------------------------------------------------------- #
def collect_live_boards(timeout: float = DEFAULT_TIMEOUT,
                        board_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Fetch every board and resolve its models against the matrix columns."""
    import pandas as pd  # local: keeps import cost off the hot path

    path = MATRIX_PATH
    if not path.exists():
        return {"boards": [], "alignments": {}, "resolver": None, "matrix": None}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    matrix_models = [c for c in frame.columns if c not in ["Benchmark"] + MATRIX_METADATA]
    resolver = ModelResolver(matrix_models)

    selected = list(board_ids or BOARDS.keys())
    boards: list[dict[str, Any]] = []
    alignments: dict[str, dict[str, Any]] = {}
    for board_id in selected:
        fetch = fetch_board(board_id, timeout=timeout)
        published = normalize_records(board_id, fetch.records) if fetch.records else {}
        resolved: dict[str, float] = {}
        origins: dict[str, dict] = {}
        dropped: dict[str, float] = {}
        for model_name, score in published.items():
            column = resolver.resolve(model_name)
            if column is None:
                dropped[model_name] = score
            elif column not in resolved or score > resolved[column]:
                resolved[column] = score
                candidates = [r for r in fetch.records if r.get('model', '').strip() == model_name
                              and r.get('score') == score and normalize_records(board_id, [r]).get(model_name) == score]
                if candidates:
                    origins[column] = candidates[0]
        definition = BOARDS[board_id]
        boards.append({
            **{k: v for k, v in definition.items() if k != "kind"},
            **fetch.to_dict(),
            "published_models": len(published),
            "aligned_models": len(resolved),
            "unresolved_models": list(dropped)[:12],
        })
        alignments[board_id] = {
            "matrix_row": definition["matrix_row"],
            "scores": resolved,
            "origins": origins,
            "status": fetch.status,
            "unresolved": dropped,
            "published": published,
        }
    return {
        "boards": boards,
        "alignments": alignments,
        "resolver": resolver,
        "matrix_models": matrix_models,
        "timeout": timeout,
    }


def alignment_report(collected: dict[str, Any]) -> list[dict[str, Any]]:
    """Compact per-board alignment summary for API/log consumption."""
    report = []
    for board in collected.get("boards", []):
        report.append({
            "board_id": board["board_id"],
            "name": board["name"],
            "publisher": board["publisher"],
            "source_url": board.get("source_url"),
            "status": board["status"],
            "latency_ms": board["latency_ms"],
            "published_models": board["published_models"],
            "aligned_models": board["aligned_models"],
            "matrix_row": board["matrix_row"],
            "error": board.get("error"),
        })
    return report


def merge_into_matrix(frame: pd.DataFrame, collected: dict[str, Any],
                      today: date | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Write the aligned published scores into the benchmark matrix rows.

    Rows listed in :data:`PROMOTION_TARGETS` are created when missing, so that a
    frontier benchmark which the historical snapshot never saw enough models
    evaluate still becomes eligible for BHI once a real board publishes it.
    """
    today = today or date.today()
    frame = remove_retired_proxy_rows(frame)
    alignments = collected.get("alignments", {})
    existing_rows = set(frame.loc[~frame["Benchmark"].isin(["Vendor", "Release Date"]), "Benchmark"])

    summary: dict[str, Any] = {"rows": {}, "created_rows": [], "cells_written": 0, "evidence_cells": []}

    # group alignments by matrix row (AA + native may target the same row)
    per_row: dict[str, dict[str, float]] = {}
    source_by_cell = {}
    for board_id, payload in alignments.items():
        row = payload["matrix_row"]
        definition = BOARDS.get(board_id)
        if definition is None or row != definition["matrix_row"] or row in RETIRED_PROXY_ROWS:
            continue
        target = per_row.setdefault(row, {})
        for model, score in payload["scores"].items():
            if model not in target or float(score) > target[model]:
                target[model] = float(score)
                source_by_cell[row, model] = (board_id, payload)

    for row_name, scores in per_row.items():
        if not scores:
            continue
        if row_name not in existing_rows:
            if row_name not in PROMOTION_TARGETS:
                continue
            frame = _append_benchmark_row(frame, row_name, today)
            existing_rows.add(row_name)
            summary["created_rows"].append(row_name)
        index = _row_index(frame, row_name)
        # Authoritative score rows cannot retain unrelated demo or stale cells.
        model_columns = [col for col in frame.columns if col not in ["Benchmark", *MATRIX_METADATA]]
        frame.loc[index, model_columns] = ""
        written = 0
        for model, score in scores.items():
            if model not in frame.columns:
                continue
            value = f"{float(score):.12f}".rstrip('0').rstrip('.')
            frame.at[index, model] = value
            board_id, payload = source_by_cell[row_name, model]
            definition = BOARDS[board_id]
            origin = payload.get('origins', {}).get(model, {})
            summary['evidence_cells'].append(dict(
                benchmark=row_name, model_column=model, value_written=value, score=score,
                raw_score=origin.get('raw_score', score), raw_model=origin.get('model', model),
                source_id=board_id, publisher=definition['publisher'],
                source_url=origin.get('source_url') or definition['page'], locator=origin.get('locator'),
                observed_at=origin.get('as_of'), source_status=payload.get('status', 'unknown'),
                protocol=origin.get('protocol') or definition['metric'], status='accepted',
            ))
            written += 1
        summary["cells_written"] += written
        summary["rows"][row_name] = {
            "models_written": written,
            "models": sorted(scores),
            "score_min": round(min(scores.values()), 2),
            "score_max": round(max(scores.values()), 2),
        }

    if "benchmark_date" in frame.columns:
        for row_name in summary["rows"]:
            if "benchmark_date" in frame.columns:
                frame.at[_row_index(frame, row_name), "benchmark_date"] = today.isoformat()
    return frame, summary


def _row_index(frame: pd.DataFrame, name: str) -> int:
    """Index of a benchmark row (recomputed after every append)."""
    matches = frame.index[frame["Benchmark"] == name]
    if len(matches) == 0:
        raise KeyError(f"benchmark row not found: {name}")
    return int(matches[0])


def _append_benchmark_row(frame: pd.DataFrame, name: str, today: date) -> pd.DataFrame:
    """Append a new benchmark row (blank scores, populated metadata)."""
    row = {column: "" for column in frame.columns}
    row["Benchmark"] = name
    if "benchmark_date" in row:
        row["benchmark_date"] = today.isoformat()
    if "Category" in row:
        from .catalog import infer_category  # local import avoids a cycle

        row["Category"] = infer_category(name)
    if "GitHub" in row:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        row["GitHub"] = f"https://github.com/bhi-benchmarks/{slug}"
    if "HuggingFace" in row:
        row["HuggingFace"] = f"bhi-benchmarks/{name.lower().replace(' ', '-')}"
    if "ModelScope" in row:
        row["ModelScope"] = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return pd.concat([frame, pd.DataFrame([row], columns=frame.columns)], ignore_index=True)


def ensure_model_columns(frame: pd.DataFrame, collected: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Add matrix columns for resolved leaderboard models that are missing."""
    models = list(collected.get("matrix_models") or [])
    frame = frame.copy()
    added: list[str] = []
    for board_id, payload in collected.get("alignments", {}).items():
        for model_name, score in payload["published"].items():
            if model_name in models:
                continue
            canonical = collected["resolver"].canonical(model_name) if collected.get("resolver") else None
            if canonical is None:
                continue
            column = canonical.name
            if column in models or column in frame.columns:
                continue
            insert_at = list(frame.columns).index("GitHub") if "GitHub" in frame.columns else len(frame.columns)
            frame.insert(insert_at, column, "")
            vendor_index = frame.index[frame["Benchmark"] == "Vendor"]
            date_index = frame.index[frame["Benchmark"] == "Release Date"]
            if len(vendor_index):
                frame.at[vendor_index[0], column] = canonical.vendor
            if len(date_index):
                frame.at[date_index[0], column] = canonical.release_date
            models.append(column)
            added.append(column)
    collected["matrix_models"] = models
    return frame, added


def promoted_rows(frame: pd.DataFrame, min_models: int = 3) -> list[dict[str, Any]]:
    """Which promotion-target rows now carry at least ``min_models`` scores."""
    body = frame[~frame["Benchmark"].isin(["Vendor", "Release Date"])]
    models = [c for c in frame.columns if c not in ["Benchmark"] + MATRIX_METADATA]
    result = []
    for name in PROMOTION_TARGETS:
        row = body[body["Benchmark"] == name]
        if row.empty:
            continue
        filled = sum(1 for value in row.iloc[0][models] if str(value).strip())
        result.append({"benchmark": name, "valid_models": filled, "eligible": filled >= min_models})
    return result


def board_status(timeout: float = 3.0) -> dict[str, Any]:
    """Lightweight status probe for ``/api/scraper/status``."""
    cache = _cache_boards()
    boards = []
    for board_id, definition in BOARDS.items():
        key = board_id if board_id.startswith(("frontiercode_", "deepswe_", "harbor_")) else "aa_cohort"
        boards.append({
            "board_id": board_id,
            "name": definition["name"],
            "publisher": definition["publisher"],
            "page": definition.get("page"),
            "matrix_row": definition["matrix_row"],
            "metric": definition["metric"],
            "aggregation": definition["aggregation"],
            "cached_records": len(cache.get(key) or []),
            "cache_available": bool(cache.get(key)),
        })
    return {
        "boards": boards,
        "timeout_seconds": timeout,
        "cache_generated_at": _load_cache().get("generated_at"),
        "promotion_targets": PROMOTION_TARGETS,
    }


__all__ = [
    "BOARDS",
    "PROMOTION_TARGETS",
    "CANONICAL_MODELS",
    "CanonicalModel",
    "ModelResolver",
    "BoardFetch",
    "fetch_board",
    "normalize_records",
    "collect_live_boards",
    "alignment_report",
    "merge_into_matrix",
    "ensure_model_columns",
    "promoted_rows",
    "board_status",
]