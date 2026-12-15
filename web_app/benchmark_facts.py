"""Verified benchmark metadata registry and resolver.

The BHI leaderboard ranks *rows*, while a benchmark's own facts (how many tasks
a release contains, how many tokens a published run consumed) belong to a
specific *version* and are often published only in prose.  This module keeps a
small, auditable registry of facts that were verified against the benchmark's
own first-party publication, and resolves a live matrix row name to exactly the
fact that applies to that row's version.

Design rules
------------
* **No guessed values.**  A fact exists only when a first-party source states
  it.  ``get_benchmark_facts`` never derives a count from other facts, never
  copies a value from a neighbouring version, and returns ``None`` for the
  fact (with a ``reason``) when nothing applies.
* **Never apply the wrong version.**  A fact is bound to one canonical
  benchmark release.  ``SWE-bench Lite`` 300 is not ``SWE-bench Verified`` 500;
  ``Terminal-Bench 2.0`` 89 is not ``Terminal-Bench 4.1`` 66; a ``(Diamond)``
  row is not the full set; a qualifier row such as ``(Almost; mini-SWE-agent)``
  or ``(Pass@1)`` inherits the task count of its parent set (the count is
  identical by definition) but inherits *no* per-run usage number.
* **Token usage is per configuration.**  An average-token figure is scoped by
  model, agent/harness and reasoning effort, unit and aggregation method, and
  only ever applies to the exact model/configuration recorded.  Relative
  percentages ("24% fewer tokens") are not average-token facts and never pass
  through the average-token extraction gate.
* **Aggregate evaluation metadata only.**  Descriptions must not restate
  security or biology/chemistry task content.  Descriptors that would leak
  such content are masked by :data:`restrict_fact`.

The registry holds the *metadata*; the numeric facts (``task_count`` and
``average_tokens``) live in :data:`FACTS` and are deliberately few.

Resolution
----------
:func:`resolve_benchmark_name` maps a matrix row label ("SWE-bench Verified
[Vendor report: shared]", "Terminal-Bench 4.1", "ProgramBench (Almost;
mini-SWE-agent)", ...) onto the canonical benchmark key plus the row's
qualifiers and subset markers.  :func:`get_benchmark_facts` then attaches only
the facts that belong to that resolved target.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

# --------------------------------------------------------------------------
# Live snapshot (read-only).  Tests import a synthetic matrix through this
# hook so the resolver's evidence gate can be replayed without the real file.
# --------------------------------------------------------------------------
SNAPSHOT_MODULE = "web_app.snapshot_publication"
SNAPSHOT_ROOT = "data/output/snapshots"
INPUT_NAME = "ranking_input.csv"

#: Score a fact's ``verified_at`` against this as "not from the future".
SNAPSHOT_DATE_POINTER = "published_latest.json"

# Vendor evidence rows arrive as "<label> [Vendor report: shared]".
ROW_MARKER = "[Vendor report:"

SCHEMA_VERSION = 1


class UnsourcedTokenClaim(ValueError):
    """Raised when a prose sentence has no or several task scopes / no model."""


# --------------------------------------------------------------------------
# Canonical benchmark metadata
# --------------------------------------------------------------------------
# id           -> key used by get_benchmark_facts()["benchmark"]["id"]
# matrix_name  -> the canonical matrix row label (and the returned "name")
# aliases      -> extra spellings resolved by name (never by fuzzy guessing)
# family       -> coarse evaluation family; the UI maps it to a display label
# source_url   -> first-party page that documents the benchmark
# methodology_url -> page that documents how the benchmark is run/scored
# description  -> one line, aggregate metadata only (no task content)
# qualifiers   -> the row-style qualifier strings this benchmark owns, so a
#                 resolver never has to guess whether "(Pass@1)" is a subset
# subset_markers -> canonical subset name -> row qualifier strings
# subsets      -> canonical subset name -> own metadata override (optional);
#                 a subset INHERITS the parent's task count only when its
#                 entry is absent (a sub-split of the same instance set) and
#                 NEVER inherits per-run usage numbers.
_BENCHMARKS: dict[str, dict[str, Any]] = {
    "swe_bench": {
        "matrix_name": "SWE-bench",
        "aliases": ("SWE-Bench", "SWE-bench (Original)", "SWE-bench Full", "SWE Bench"),
        "family": "coding",
        "source_url": "https://www.swebench.com/original.html",
        "methodology_url": "https://github.com/SWE-bench/SWE-bench",
        "description": '用真实 Python 仓库的 GitHub 问题考查软件维护能力；提交的补丁需要修复问题，并通过回归测试。',
    },
    "swe_bench_verified": {
        "matrix_name": "SWE-bench Verified",
        "aliases": ("SWE-Bench Verified",),
        # "(Single attempt)" is a scoring-condition row over the whole Verified
        # set; the "official harness submission" row is the same 500 instances on
        # the official leaderboard. Both inherit the count, never a usage figure.
        "qualifiers": ("(Single attempt)",),
        "trailing_qualifiers": (r"official harness submission \(percent resolved, report-best run per model\)",),
        "family": "coding",
        "source_url": "https://www.swebench.com/verified.html",
        "methodology_url": "https://www.swebench.com/verified.html",
        "description": 'SWE-bench 的人工核验子集；专家复查问题描述、测试补丁和题目可解性。',
        "row_qualifier": "500-instance human-validated SWE-bench subset; official harness "
                         "resolution rate.",
    },
    "swe_bench_lite": {
        "matrix_name": "SWE-bench Lite",
        "aliases": ("SWE-Bench Lite",),
        "family": "coding",
        "source_url": "https://www.swebench.com/lite.html",
        "methodology_url": "https://www.swebench.com/lite.html",
        "description": 'SWE-bench 的精简子集，以较小规模的真实仓库修复任务便于快速评测。',
    },
    "swe_bench_multilingual": {
        "matrix_name": "SWE-bench Multilingual",
        "aliases": ("SWE-Bench Multilingual",),
        "family": "coding",
        "source_url": "https://www.swebench.com/multilingual.html",
        "methodology_url": "https://www.swebench.com/multilingual.html",
        "description": '在多种编程语言的真实仓库中修复问题，沿用由测试验证补丁的评分流程。',
    },
    "swe_bench_pro": {
        "matrix_name": "SWE-bench Pro",
        "aliases": ("SWE-Bench Pro",),
        "subsets": {
            "public": {
                "matrix_name": "SWE-bench Pro (Public)",
                "qualifiers": ("(Public)",),
            },
        },
        "family": "coding",
        "source_url": None,
        "methodology_url": None,
        "description": '用复杂、耗时较长的真实代码库问题评估软件工程能力；公开集和私有集分别记录。',
    },
    "terminal_bench_2_0": {
        "matrix_name": "Terminal-Bench 2.0",
        "aliases": (
            "Terminal-Bench-V2", "Terminal Bench 2.0", "TB 2.0", "Terminal-Bench-2.0",
            "Terminal-Bench-2", "Terminal-Bench 2", "Terminal Bench 2",
        ),
        "qualifiers": ("(Terminus-2)",),
        "family": "agentic_terminal",
        "source_url": "https://www.tbench.ai/news/announcement-2-0",
        "methodology_url": "https://arxiv.org/abs/2601.11868",
        "description": '在独立容器中完成实际终端任务，通过测试检验最终结果是否达标。',
        "row_qualifier": "89-task terminal-agent suite; outcome-based task resolution rate "
                         "(Terminus 2 neutral harness).",
    },
    "terminal_bench_2_1": {
        "matrix_name": "Terminal-Bench 2.1",
        "aliases": ("Terminal Bench 2.1", "Terminal-Bench-V2.1", "TB 2.1"),
        "family": "agentic_terminal",
        "source_url": "https://www.tbench.ai/news/terminal-bench-2-1",
        "methodology_url": "https://www.tbench.ai/news/terminal-bench-2-1",
        "description": '在 Terminal-Bench 2.0 基础上修订部分任务；仍按终端任务解决率计分，版本分开记录。',
        "row_qualifier": "Task resolution rate on the 2.1 revision of the 89-task suite.",
    },
    "terminal_bench_3_0": {
        "matrix_name": "Terminal-Bench 3.0",
        "aliases": ("Terminal Bench 3.0", "Terminal-Bench-V3", "Terminal-Bench V3", "TB 3.0"),
        "family": "agentic_terminal",
        "source_url": "https://www.tbench.ai/news/terminal-bench-3-0",
        "methodology_url": "https://www.tbench.ai/news/terminal-bench-3-0",
        "description": '由重新设计的终端任务考查多步骤执行能力；依据任务结果判断成功。',
        "row_qualifier": "Task resolution rate on the 74-task 3.0 suite.",
    },
    "terminal_bench_4_0": {
        "matrix_name": "Terminal-Bench 4.0",
        "aliases": ("Terminal Bench 4.0", "Terminal-Bench-4.0", "TB 4.0"),
        # "(AA)" is the Artificial Analysis re-run of the same task set.
        "qualifiers": ("(AA)",),
        "family": "agentic_terminal",
        "source_url": "https://www.tbench.ai/news/terminal-bench-4-0",
        "methodology_url": "https://www.tbench.ai/news/terminal-bench-4-0",
        "description": '让代理在独立容器里完成终端任务；测试检查结束时的环境状态。',
        "row_qualifier": "Outcome-based task resolution rate on the 66-task 4.0 suite.",
    },
    "terminal_bench_4_1": {
        "matrix_name": "Terminal-Bench 4.1",
        "aliases": (
            "Terminal Bench 4.1", "Terminal-Bench-4.1", "TerminalBench 4.1",
            "Terminal-Bench 4.1 (AA)", "Terminal-Bench-AA 4.1", "Terminal Bench 4.1 (AA)",
        ),
        # Vendor rows sometimes restate a published score with an adjustment
        # condition; the task set is unchanged, so the count still applies.
        "qualifiers": ("(Cheating-adjusted)", "(Cheating-adjusted accuracy)",
                       "(Cheating adjusted accuracy)"),
        "family": "agentic_terminal",
        "source_url": "https://www.tbench.ai/news/terminal-bench-4-1",
        "methodology_url": "https://www.tbench.ai/news/terminal-bench-4-1",
        "description": '在 4.0 任务集上加固结果验证，考查能否通过多步终端操作解决实际任务。',
        "row_qualifier": "Outcome-based task resolution rate on the 66-task 4.1 suite.",
    },
    "terminal_bench_science_0_1": {
        "matrix_name": "Terminal-Bench-Science 0.1",
        "aliases": ("Terminal-Bench-Science-0.1", "Terminal Bench Science 0.1",
                    "Terminal-Bench-Science 0.1 (AA)"),
        "qualifiers": ("(AA)",),
        "family": "agentic_terminal",
        "source_url": "https://www.terminal-bench-science.ai/",
        "methodology_url": "https://www.tbench.ai/news/terminal-bench-science-0-1",
        "description": '面向科研工作流的终端评测，要求代理完成研究任务并交付可验证的结果。',
        "row_qualifier": "Task resolution rate on the 70-task science suite.",
    },
    "programbench": {
        "matrix_name": "ProgramBench",
        "aliases": ("Program Bench",),
        "qualifiers": (
            # ProgramBench's two official aggregates are different metrics over the
            # same 200 instances; keep both spellings the board and reports use.
            "(Resolved; mini-SWE-agent)", "(Almost; mini-SWE-agent)",
            "(Resolved)", "(Almost)", "(Almost Solved)", "(Almost@1)",
            "Almost · mini-SWE-agent", "Resolved · mini-SWE-agent",
        ),
        "family": "coding",
        "source_url": "https://programbench.com/",
        "methodology_url": "https://arxiv.org/abs/2605.03546",
        "description": '根据程序的可观测行为和相关说明重建程序，再以行为测试验证实现。完全解决与几乎解决分别统计。',
        "row_qualifier": "Fraction of the 200 programs fully rebuilt and passing their hidden "
                         "behavioural tests (mini-SWE-agent runs).",
    },
    "deepswe": {
        "matrix_name": "DeepSWE",
        "aliases": (),
        "subsets": {
            "1_1": {
                "matrix_name": "DeepSWE 1.1",
                "aliases": ("DeepSWE v1.1", "DeepSWE-V1.1", "DeepSWE V1.1", "DeepSWE 1.1"),
                "qualifiers": ("(Resolved)",),
            },
            # v1 shares the same 113-task set; it has no separate fact entry and
            # falls back to the family template only.
            "1": {"matrix_name": "DeepSWE v1", "aliases": ("DeepSWE v1", "DeepSWE-V1")},
        },
        "family": "coding",
        "source_url": "https://deepswe.datacurve.ai/",
        "methodology_url": "https://deepswe.datacurve.ai/",
        "description": '从真实软件仓库选取较长的开发和维护任务，检查模型给出的代码能否满足要求。',
    },
    "frontiercode": {
        "matrix_name": "FrontierCode",
        "aliases": ("Frontier Code",),
        # "(Diamond)" is a harder split with its own task set: it must never
        # inherit the main set's count, so it is an unregistered subset.
        "unknown_subset_markers": {"(Diamond)": "FrontierCode (Diamond)"},
        "qualifiers": ("(Main)",),
        "subsets": {
            "1_1_main": {"matrix_name": "FrontierCode 1.1",
                         "aliases": ("FrontierCode v1.1", "FrontierCode 1.1 (Main)")},
        },
        "family": "coding",
        "source_url": "https://cognition.com/frontiercode",
        "methodology_url": "https://cognition.com/frontiercode",
        "description": '考查模型能否在真实代码仓库完成开发工作，按评分细则加权汇总，不等同于简单通过率。',
    },
    "frontierswe": {
        "matrix_name": "FrontierSWE",
        "aliases": ("Frontier-SWE",),
        "unknown_subset_markers": {"(Diamond)": "FrontierSWE (Diamond)"},
        "subsets": {
            "2": {"matrix_name": "FrontierSWE 2", "aliases": ("FrontierSWE v2", "FrontierSWE-2")},
        },
        "family": "coding",
        "source_url": "https://www.frontierswe.com/blog/v2",
        "methodology_url": "https://www.frontierswe.com/blog/v2",
        "description": '衡量智能体在长程工程与研究任务中持续执行并交付结果的能力；逐任务以 0–1 评分再汇总。',
    },
    "swe_atlas_qna": {
        "matrix_name": "SWE-Atlas-QnA",
        "aliases": ("SWE-Atlas-QnA-AA", "SWE-Atlas QnA", "SWE-Atlas (QnA)", "SWE-Atlas",
                    "SWE-Atlas-QnA (AA)"),
        "qualifiers": ("(AA)",),
        "family": "coding",
        "source_url": None,
        "methodology_url": "https://artificialanalysis.ai/methodology/coding-agents-benchmarking",
        "description": 'Scale AI 的仓库问答评测，要求理解代码库的结构和行为，并给出可验证的回答。',
    },
    "osworld": {
        "matrix_name": "OSWorld",
        "aliases": ("OS-World", "OS World"),
        # Lite/offline splits and partial-scored offline runs have their own
        # task sets or scoring rules: never inherit the 369-task original set.
        "unknown_subset_markers": {"(Offline)": "optional", "(Partial)": "optional",
                                   "(Lite)": "optional"},
        # Registered by name so rows resolve to the right set, but NO COUNT:
        # only the original 369-task OSWorld release is verified. Verified splits
        # the original instances (reported as 369 in its own paper/site) but
        # this registry does not restate a count for it either.
        "subsets": {
            "verified": {"matrix_name": "OSWorld-Verified", "aliases": ("OSWorld Verified",)},
            "2_0": {"matrix_name": "OSWorld 2.0", "aliases": ("OSWorld-V2", "OSWorld v2.0",
                                                             "OSWorld 2.0 (v2026.08.08)")},
            "2_1": {"matrix_name": "OSWorld 2.1", "aliases": ("OSWorld v2.1",)},
            "2_0_lite": {"matrix_name": "OSWorld-V2 Lite", "aliases": ("OSWorld 2.0 Lite",)},
        },
        "family": "computer_use",
        "source_url": "https://osworld-v1.xlang.ai/",
        "methodology_url": "https://arxiv.org/abs/2404.07972",
        "description": '在桌面与网页应用环境中考查电脑操作能力，以执行后的环境状态或交付物判断任务是否成功。',
    },
    "webarena": {
        "matrix_name": "WebArena",
        "aliases": ("Web-Arena",),
        "family": "computer_use",
        "source_url": "https://webarena.dev/",
        "methodology_url": "https://arxiv.org/abs/2307.13854",
        "description": '在本地部署的真实风格网站上评估网页智能体；检验操作后的网站状态是否符合任务要求。',
    },
    "hle": {
        "matrix_name": "Humanity's Last Exam",
        "aliases": ("HLE", "Humanitys Last Exam", "Humanity's Last Exam (HLE)",
                    "HLE-Full", "HLE Verified", "HLE-Verified"),
        "qualifiers": ("(with tools)", "(no tools)", "(w/o tools)", "(tools)"),
        "unknown_subset_markers": {"(Diamond)": "HLE-Diamond", "-Diamond": "HLE-Diamond"},
        "family": "reasoning",
        "source_url": "https://lastexam.ai/",
        "methodology_url": "https://lastexam.ai/",
        "description": '专家编写的跨学科高难度问题，考查专业知识和多步推理。不同题集及工具许可分开记录。',
    },
    "aime": {
        "matrix_name": "AIME",
        "aliases": ("AIME 2024", "AIME 2025", "AIME 2026", "AIME 2027", "AIME25", "AIME26"),
        "trailing_qualifiers": (r"AIME[\s-]*\d{4}",),
        "qualifiers": ("(no tools)", "(with tools)", "(tools)", "(no-tools)", "(w/o tools)"),
        "family": "reasoning",
        "source_url": "https://maa.org/",
        "methodology_url": "https://maa.org/",
        "description": '美国数学邀请赛的竞赛解题评测，要求给出可核验的简短最终答案；按年份和工具配置区分。',
    },
    "gpqa_diamond": {
        "matrix_name": "GPQA Diamond",
        "aliases": ("GPQA-Diamond",),
        "qualifiers": ("(Pass@1)", "(no tools)", "(with tools)", "(0-shot, CoT)", "(5-shot CoT)"),
        "family": "reasoning",
        "source_url": "https://github.com/Idavidrein/gpqa",
        "methodology_url": "https://arxiv.org/abs/2311.12022",
        "description": 'GPQA 中经筛选和复核的高难度子集，考查研究生层次的科学知识与推理，以准确率衡量。',
    },
    "gpqa": {
        "matrix_name": "GPQA",
        "aliases": ("GPQA-Main", "GPQA Main"),
        "qualifiers": ("(Pass@1)", "(no tools)", "(with tools)", "(0-shot, CoT)", "(5-shot CoT)"),
        # GPQA-Extended / -Hard / -Super are different question sets.
        "unknown_subset_markers": {"Extended": "GPQA-Extended", "Hard": "GPQA-Extended Hard",
                                   "Super": "GPQA-Super"},
        # "GPQA-Extended Hard" carries a second marker token.
        "trailing_qualifiers": (r"[\s_-]Hard",),
        "family": "reasoning",
        "source_url": "https://github.com/Idavidrein/gpqa",
        "methodology_url": "https://arxiv.org/abs/2311.12022",
        "description": '研究生层次的科学知识和推理选择题，强调不能只靠简单检索作答，按答题正确率衡量。',
    },
    "humaneval": {
        "matrix_name": "HumanEval",
        "aliases": ("Human-Eval",),
        "qualifiers": ("(Pass@1)", "(0-shot)", "(0-shot, Pass@1)"),
        "family": "coding",
        "source_url": "https://github.com/openai/human-eval",
        "methodology_url": "https://arxiv.org/abs/2107.03374",
        "description": '根据 Python 函数的文档描述生成实现，以保留的单元测试验证正确性。',
    },
    "humaneval_plus": {
        "matrix_name": "HumanEval+",
        "aliases": ("HumanEval-Plus", "HumanEval Plus"),
        "family": "coding",
        "source_url": "https://evalplus.github.io/leaderboard.html",
        "methodology_url": "https://arxiv.org/abs/2403.07953",
        "description": '在 HumanEval 的同一批任务上扩充单元测试，更严格地检验生成代码的行为和边界情况。',
    },
    "bigcodebench": {
        "matrix_name": "BigCodeBench",
        "aliases": ("Big-Code-Bench",),
        "qualifiers": ("(Pass@1)", "(3-shot)", "(Pass@1) (3-shot)", "(3-shot, Pass@1)"),
        "family": "coding",
        "source_url": "https://bigcode-bench.github.io/",
        "methodology_url": "https://arxiv.org/abs/2406.15877",
        "description": '要求模型使用常用软件库完成实际编程需求，用自动测试判定代码是否正确。',
    },
    "mle_bench_lite": {
        "matrix_name": "MLE-Bench Lite",
        "aliases": ("MLE Bench Lite", "MLEBench Lite"),
        "family": "machine_learning_engineering",
        "source_url": "https://github.com/openai/mle-bench",
        "methodology_url": "https://arxiv.org/abs/2410.07095",
        "description": '用精简的机器学习竞赛任务考查智能体建模、训练和提交结果的能力，官方口径按奖牌门槛分级。',
    },
    "arc_agi_2": {
        "matrix_name": "ARC-AGI-2",
        "aliases": ("ARC AGI 2", "ARC-AGI2"),
        "qualifiers": ("(ARC Prize Verified)",),
        "family": "abstract_reasoning",
        "source_url": "https://arcprize.org/arc-agi/2",
        "methodology_url": "https://arcprize.org/arc-agi/2",
        "description": '通过抽象网格变换考查归纳推理：从少量输入输出示例推断规则，再把规则应用到新例子。',
    },
    "arc_agi_3": {
        "matrix_name": "ARC-AGI-3",
        "aliases": ("ARC AGI 3", "ARC-AGI3", "ARC-AGI-3 (Standard)",
                    "ARC-AGI-3 (Provider adapter)"),
        "qualifiers": ("(Standard)", "(Provider adapter)"),
        "family": "abstract_reasoning",
        "source_url": "https://arcprize.org/arc-agi/3",
        "methodology_url": "https://docs.arcprize.org/",
        "description": '在没有事先说明规则的交互游戏里，考查智能体能否通过观察和尝试理解环境、学会操作并完成目标。评估既看能否通关，也将动作效率与人类基准比较。',
    },
    "bfcl": {
        "matrix_name": "BFCL",
        "aliases": ("BFCL V4", "BFCL-v4", "BFCL v4", "BFCL-v3", "BFCL V3", "BFCL (Overall)"),
        "qualifiers": ("(Overall; FC)", "(Overall; Prompt)", "FC", "Prompt"),
        "family": "tool_use",
        "source_url": "https://gorilla.cs.berkeley.edu/leaderboard.html",
        "methodology_url": "https://gorilla.cs.berkeley.edu/leaderboard.html",
        "description": '伯克利函数调用评测，检查模型是否选对工具、填对参数并正确执行调用；原生函数调用与提示词模式分别报告。',
    },
    "livecodebench": {
        "matrix_name": "LiveCodeBench",
        "aliases": ("Live-Code-Bench",),
        "qualifiers": ("(Pass@1)",),
        # Date-window rows evaluate the same all-problems set over that window.
        "trailing_qualifiers": (r"official;[\s\d./-]{10,40}\s+to\s+[\s\d./-]{10,40}",),
        "family": "coding",
        "source_url": "https://livecodebench.github.io/leaderboard.html",
        "methodology_url": "https://livecodebench.github.io/",
        "description": '按发布时间组织竞赛编程题，评估模型生成可通过在线评测测试的程序的能力；不同时间窗口分别记录。',
    },
    "mmmu": {
        "matrix_name": "MMMU",
        "aliases": ("MMMU (Val)",),
        "family": "multimodal",
        "source_url": "https://mmmu-benchmark.github.io/",
        "methodology_url": "https://arxiv.org/abs/2311.16502",
        "description": '通过大学水平的多学科图文题考查多模态理解与推理，需要结合图表、示意图等视觉信息作答。',
    },
    "mmmu_pro": {
        "matrix_name": "MMMU-Pro",
        "aliases": ("MMMU Pro",),
        "qualifiers": ("(no tools)", "(with tools)", "(with python)", "(EM)", "(4-shot)"),
        "family": "multimodal",
        "source_url": "https://mmmu-benchmark.github.io/",
        "methodology_url": "https://arxiv.org/abs/2409.02813",
        "description": 'MMMU 的高难度扩展，强调视觉信息理解和推理；视觉、标准或带工具的设置分别记录。',
    },
    "zerobench_main": {
        "matrix_name": "ZeroBench",
        # Only the plain canonical name and the explicit main wording; a bare
        # "ZeroBench (sub)" row must never fall back to the main split.
        "aliases": ("ZeroBench (main questions)", "ZeroBench-main", "ZeroBench main",
                    "ZeroBench (main)", "ZeroBench_main", "ZeroBench (both)",
                    "ZeroBench_main (with python) (pass@5)",
                    "ZeroBench_main (with python)", "ZeroBench_main (with tools)"),
        "subsets": {
            # The subquestions are a different split: own metadata, no inherited count.
            "sub": {"matrix_name": "ZeroBench subquestions",
                    "aliases": ("ZeroBench (subquestions)", "ZeroBench-sub",
                                "ZeroBench sub", "ZeroBench (sub)", "ZeroBench(sub)",
                                "ZeroBench (Sub)", "ZeroBench-Sub"),
                    "qualifiers": ("(sub)", "(Sub)")},
        },
        # Spelling variants of the split name ("ZeroBench(sub)", "-Sub").
        "subset_markers": {"(sub)": "sub", "(Sub)": "sub", "-Sub": "sub",
                           "subquestions": "sub", "(subquestions)": "sub",
                           "-subquestions": "sub", "Subquestions": "sub"},
        # ZeroBench main questions are answered without tools; only a row that
        # says so (or says nothing) may display the paper's no-tool reference.
        "allowed_qualifiers": ("(no tools)", "(without tools)", "(no-tools)", "(main)"),
        # "(with tools) (Pass@5)" style rows stay on the registered base.
        "qualifiers": ("(with tools) (Pass@5)", "(Pass@5)", "(with tools)", "(no tools)",
                       "(main)", "(main questions)"),
        "family": "multimodal",
        "source_url": "https://zerobench.github.io/",
        "methodology_url": "https://arxiv.org/abs/2502.09696",
        "description": '用难度较高的视觉问题衡量细节识别和多步推理能力；主问题和子问题分别统计。',
    },
    "toolathlon_verified": {
        "matrix_name": "Toolathlon Verified",
        "aliases": ("Toolathlon-Verified",),
        # Registered by name only: no verified task count, no usage figure.
        "family": "tool_use",
        "source_url": None,
        "methodology_url": None,
        "description": '长程工具使用基准的 Verified 版本，考查跨工具完成端到端任务的能力，不沿用基础版题量。',
    },
    "toolathlon": {
        "matrix_name": "Toolathlon",
        "aliases": ("Toolathlon (base)", "Toolathlon baseline", "Toolathlon (Pass@1)"),
        # Toolathlon Verified is a different task set: no count, no usage.
        "unknown_subset_markers": {"Verified": "Toolathlon Verified"},
        "family": "tool_use",
        "source_url": "https://huggingface.co/datasets/hkust-nlp/Toolathlon-Trajectories",
        "methodology_url": "https://toolathlon.github.io/",
        "description": '使用实际软件和 MCP 工具构造长程任务，检验智能体能否跨多个工具连续操作并完成目标。',
    },
    "work360": {
        "matrix_name": "Work360",
        "aliases": ("Work 360",),
        # The vendor report names the protocol inline on the matrix row.
        "qualifiers": ("(Work360 overall aggregate (publisher report))",
                       "(Work360 overall aggregate)"),
        "family": "workplace",
        "source_url": "https://qwen.ai/blog?id=qwen4-max",
        "methodology_url": "https://qwen.ai/blog?id=qwen4-max",
        "description": '面向实际专业工作，评估能否处理行业任务并交付成果；此行是发布方公布的累计总体分。',
        "row_qualifier": "Work360 overall aggregate score (%) as published by the model vendor; "
                         "scores come from vendor reports.",
    },
}

#: First-party owner shown in ``benchmark["source"]["publisher"]``.
_PUBLISHERS = {
    "swe_bench": "SWE-bench Team", "swe_bench_verified": "SWE-bench Team",
    "swe_bench_lite": "SWE-bench Team", "swe_bench_multilingual": "SWE-bench Team",
    "swe_bench_pro": "SWE-bench Team", "terminal_bench_2_0": "Terminal-Bench Team",
    "terminal_bench_2_1": "Terminal-Bench Team", "terminal_bench_3_0": "Terminal-Bench Team",
    "terminal_bench_4_0": "Terminal-Bench Team", "terminal_bench_4_1": "Terminal-Bench Team",
    "terminal_bench_science_0_1": "Terminal-Bench Team", "programbench": "Meta Superintelligence Labs",
    "deepswe": "Datacurve", "frontiercode": "Cognition", "frontierswe": "Proximal Labs",
    "swe_atlas_qna": "Scale AI", "osworld": "OSWorld Team", "webarena": "CMU NLP",
    "hle": "CAIS & Scale AI", "aime": "MAA", "gpqa": "GPQA authors",
    "gpqa_diamond": "GPQA authors", "humaneval": "OpenAI", "humaneval_plus": "EvalPlus team",
    "bigcodebench": "BigCodeBench team", "mle_bench_lite": "OpenAI", "arc_agi_2": "ARC Prize Foundation",
    "arc_agi_3": "ARC Prize Foundation", "bfcl": "Gorilla / UC Berkeley", "livecodebench": "LiveCodeBench team",
    "mmmu": "MMMU team", "mmmu_pro": "MMMU team", "work360": "Alibaba Qwen team",
    "zerobench_main": "ZeroBench authors", "toolathlon": "HKUST NLP Group",
    "toolathlon_verified": "HKUST NLP Group",
}

#: Release notes binding each canonical version to the release it describes.
_RELEASED = {
    "terminal_bench_2_0": {"version": "2.0", "released": "2025-11-07"},
    "terminal_bench_2_1": {"version": "2.1", "released": "2026-05-06"},
    "terminal_bench_3_0": {"version": "3.0", "released": "2026-07-30"},
    "terminal_bench_4_0": {"version": "4.0", "released": "2026-08-28"},
    "terminal_bench_4_1": {"version": "4.1", "released": "2026-11-09"},
    "terminal_bench_science_0_1": {"version": "0.1", "released": "2026-08-27"},
    "deepswe": {"version": "1.1", "released": "2026-06-14"},
    "frontierswe": {"version": "2", "released": "2026-09-02"},
    "programbench": {"version": "2026-10-22", "released": "2026-05-05"},
}

#: Public id used in ``benchmark["source"]["id"]`` (stable, lower-case).
SOURCE_IDS = {
    "swe_bench": "swe_bench_web", "swe_bench_verified": "swe_bench_web",
    "swe_bench_lite": "swe_bench_web", "swe_bench_multilingual": "swe_bench_web",
    "swe_bench_pro": "swe_bench_web", "terminal_bench_2_0": "terminal_bench_web",
    "terminal_bench_2_1": "terminal_bench_web", "terminal_bench_3_0": "terminal_bench_web",
    "terminal_bench_4_0": "terminal_bench_web", "terminal_bench_4_1": "terminal_bench_web",
    "terminal_bench_science_0_1": "terminal_bench_web", "programbench": "programbench_web",
    "deepswe": "deepswe_web", "frontiercode": "frontiercode_web",
    "frontierswe": "frontierswe_web", "swe_atlas_qna": "scale_ai_swatlas",
    "osworld": "osworld_web", "webarena": "webarena_web", "hle": "lastexam_web",
    "aime": "maa_aime", "gpqa": "gpqa_github", "gpqa_diamond": "gpqa_github",
    "humaneval": "humaneval_github", "humaneval_plus": "evalplus_web",
    "bigcodebench": "bigcodebench_web", "mle_bench_lite": "mle_bench_github",
    "arc_agi_2": "arcprize_web", "arc_agi_3": "arcprize_web",
    "bfcl": "bfcl_web", "livecodebench": "livecodebench_web",
    "mmmu": "mmmu_web", "mmmu_pro": "mmmu_web", "work360": "qwen_blog",
    "zerobench_main": "zerobench_web", "toolathlon": "toolathlon_trajectories",
    "toolathlon_verified": "toolathlon_trajectories",
}

#: Optional source URLs only published by the *entry* (subset) record.
_SUBSET_SOURCE_URLS = {
    ("work360", None): "https://qwen.ai/blog?id=qwen4-max",
}

# Descriptions must stay aggregate-only.  Anything that would restate task
# content in these areas is masked before it can reach the UI.
_SENSITIVE_DESCRIPTION = re.compile(
    r"\b(?:cyber\w*|exploit\w*|vulnerab\w*|malware|phishing|biolog\w*|bio-\w+|"
    r"chemistr\w*|chemical|proteins?|pathogen\w*|genetic\w*|genomic\w*|DNA|RNA|viruses?|"
    r"disease\w*|toxicity|toxicants?|weapons?)\b", re.I)

# --------------------------------------------------------------------------
# Verified numeric facts
# --------------------------------------------------------------------------
# Every entry carries value + unit + scope + source_url (+ verified_at).
# `scope` says exactly which version/subset the value describes.
FACTS: dict[str, dict[str, Any]] = {
    "swe_bench": {
        "task_count": {
            "value": 2294, "unit": "tasks",
            "scope": "SWE-bench full test split (12 Python repositories, 2,294 task instances)",
            "source_url": "https://www.swebench.com/original.html",
            "verified_at": "2026-12-08",
        },
    },
    "swe_bench_verified": {
        "task_count": {
            "value": 500, "unit": "tasks",
            "scope": "SWE-bench Verified (human-validated subset of the 2,294-instance SWE-bench test split)",
            "source_url": "https://www.swebench.com/verified.html",
            "verified_at": "2026-12-08",
        },
    },
    "swe_bench_lite": {
        "task_count": {
            "value": 300, "unit": "tasks",
            "scope": "SWE-bench Lite test split (plus 23 dev instances, excluded here)",
            "source_url": "https://www.swebench.com/lite.html",
            "verified_at": "2026-12-08",
        },
    },
    "swe_bench_multilingual": {
        "task_count": {
            "value": 300, "unit": "tasks",
            "scope": "SWE-bench Multilingual (42 repositories, 9 programming languages)",
            "source_url": "https://www.swebench.com/multilingual.html",
            "verified_at": "2026-12-08",
        },
    },
    "terminal_bench_2_0": {
        "task_count": {
            "value": 89, "unit": "tasks",
            "scope": "Terminal-Bench 2.0 (each task has its own container environment, reference "
                     "solution and outcome-based tests)",
            "source_url": "https://arxiv.org/abs/2601.11868",
            "verified_at": "2026-12-08",
        },
    },
    "terminal_bench_2_1": {
        "task_count": {
            "value": 89, "unit": "tasks",
            "scope": "Terminal-Bench 2.1 = same 89 tasks as 2.0 with 28 of them revised",
            "source_url": "https://www.tbench.ai/news/terminal-bench-2-1",
            "verified_at": "2026-12-08",
        },
    },
    "terminal_bench_3_0": {
        "task_count": {
            "value": 74, "unit": "tasks",
            "scope": "Terminal-Bench 3.0 first release (74 tasks; NOT the 66-task 4.x set)",
            "source_url": "https://www.tbench.ai/news/terminal-bench-3-0",
            "verified_at": "2026-12-08",
        },
        "released": {
            "value": "2026-07-30", "unit": "date",
            "scope": "Terminal-Bench 3.0 announcement date",
            "source_url": "https://www.tbench.ai/benchmarks",
            "verified_at": "2026-12-08",
        },
    },
    "terminal_bench_4_0": {
        "task_count": {
            "value": 66, "unit": "tasks",
            "scope": "Terminal-Bench 4.0 task set (8 tasks removed from 3.0 for saturation, "
                     "refusals, public solutions and platform compatibility)",
            "source_url": "https://www.tbench.ai/news/terminal-bench-4-0",
            "verified_at": "2026-12-08",
        },
    },
    "terminal_bench_4_1": {
        "task_count": {
            "value": 66, "unit": "tasks",
            "scope": "Terminal-Bench 4.1 full dataset (tasks added or removed: none vs 4.0)",
            "source_url": "https://huggingface.co/datasets/harborframework/terminal-bench",
            "verified_at": "2026-12-08",
        },
        "released": {
            "value": "2026-11-09", "unit": "date",
            "scope": "Terminal-Bench 4.1 release date",
            "source_url": "https://www.tbench.ai/news/terminal-bench-4-1",
            "verified_at": "2026-12-08",
        },
    },
    "terminal_bench_science_0_1": {
        "task_count": {
            "value": 70, "unit": "tasks",
            "scope": "Terminal-Bench-Science 0.1 research-workflow set",
            "source_url": "https://www.tbench.ai/news/terminal-bench-science-0-1",
            "verified_at": "2026-12-08",
        },
    },
    "programbench": {
        "task_count": {
            "value": 200, "unit": "tasks",
            "scope": "ProgramBench full set (Resolved and Almost are two aggregate metrics over "
                     "the same 200 instances)",
            "source_url": "https://programbench.com/",
            "verified_at": "2026-12-08",
        },
    },
    "deepswe": {
        "subsets": {
            "1_1": {
                "task_count": {
                    "value": 113, "unit": "tasks",
                    "scope": "DeepSWE v1.1 full set",
                    "source_url": "https://deepswe.datacurve.ai/",
                    "verified_at": "2026-12-08",
                },
            },
        },
    },
    "frontiercode": {
        "subsets": {
            "1_1_main": {
                "task_count": {
                    "value": 100, "unit": "tasks",
                    "scope": "FrontierCode 1.1 Main split",
                    "source_url": "https://cognition.com/frontiercode",
                    "verified_at": "2026-12-07",
                    "evidence": "live_boards_cache.write_json",
                },
            },
        },
    },
    "frontierswe": {
        "subsets": {
            "2": {
                "task_count": {
                    "value": 34, "unit": "tasks",
                    "scope": "FrontierSWE v2 (21 new tasks added to the v1 set)",
                    "source_url": "https://www.frontierswe.com/blog/v2",
                    "verified_at": "2026-12-08",
                },
            },
        },
    },
    "swe_atlas_qna": {
        "task_count": {
            "value": 124, "unit": "tasks",
            "scope": "SWE-Atlas QnA (AA) leaderboard row",
            "source_url": "https://artificialanalysis.ai/methodology/coding-agents-benchmarking",
            "verified_at": "2026-12-07",
            "evidence": "live_boards_cache.write_json",
        },
    },
    "osworld": {
        "task_count": {
            "value": 369, "unit": "tasks",
            "scope": "OSWorld original 369-task set (8 of them are excluded from a 361-task "
                     "run; OSWorld 2.x sets are NOT covered)",
            "source_url": "https://osworld-v1.xlang.ai/",
            "verified_at": "2026-12-08",
            "evidence": "osworld_370",
        },
    },
    "webarena": {
        "task_count": {
            "value": 812, "unit": "tasks",
            "scope": "WebArena standard task set",
            "source_url": "https://arxiv.org/abs/2307.13854",
            "verified_at": "2026-12-08",
        },
    },
    "humaneval": {
        "task_count": {
            "value": 164, "unit": "problems",
            "scope": "HumanEval hand-written Python problems",
            "source_url": "https://arxiv.org/abs/2107.03374",
            "verified_at": "2026-12-08",
        },
    },
    "gpqa_diamond": {
        "task_count": {
            "value": 198, "unit": "questions",
            "scope": "GPQA Diamond (hardest QC-verified subset; the GPQA main split has 448)",
            "source_url": "https://github.com/Idavidrein/gpqa",
            "verified_at": "2026-12-08",
        },
    },
    "bigcodebench": {
        "task_count": {
            "value": 1140, "unit": "tasks",
            "scope": "BigCodeBench full set",
            "source_url": "https://bigcode-bench.github.io/",
            "verified_at": "2026-12-08",
        },
    },
    "zerobench_main": {
        "task_count": {
            "value": 100, "unit": "questions",
            "scope": "ZeroBench main questions (the subquestions split is registered separately)",
            "source_url": "https://arxiv.org/html/2502.09696v2",
            "verified_at": "2026-12-08",
        },
        "subsets": {
            "sub": {
                "task_count": {
                    "value": 334, "unit": "subquestions",
                    "scope": "ZeroBench subquestions split (separate from the 100 main questions)",
                    "source_url": "https://arxiv.org/html/2502.09696v2",
                    "verified_at": "2026-12-08",
                },
            },
        },
    },
    "toolathlon": {
        "task_count": {
            "value": 108, "unit": "tasks",
            "scope": "Toolathlon baseline task set (Toolathlon Verified is a different, "
                     "unregistered set)",
            "source_url": "https://huggingface.co/datasets/hkust-nlp/Toolathlon-Trajectories",
            "verified_at": "2026-12-08",
        },
    },
    "arc_agi_3": {
        "task_count": {
            "value": 24, "unit": "games",
            "scope": "ARC-AGI-3 public game set (run counts use games, not one-off tasks)",
            "source_url": "https://arcprize.org/arc-agi/3",
            "verified_at": "2026-12-08",
        },
    },
}

#: Reference average-token records live OUTSIDE ``FACTS`` on purpose.
#:
#: ``average_tokens`` (a fact for the benchmark row itself) stays empty: a row
#: is a benchmark, not a model, so no publisher figure may be attributed to it.
#: ``USAGE_RECORDS`` holds *report-published reference* figures that are
#: explicitly NOT attributed to the row.  Admission rule for every record:
#:
#: * the first-party source states the exact number (a per-item average, or an
#:   exact total plus the published task count), with no rounding markers;
#: * the value is scoped to the benchmark release named in ``scope`` - it never
#:   crosses splits or versions (Toolathlon baseline is not "Verified");
#: * relative statements ("~24% fewer tokens") and derived-from-secondary-summary
#:   numbers are rejected outright;
#: * ``derived: True`` records are marked as derived (value = total / task_count).
USAGE_RECORDS: dict[str, list[dict[str, Any]]] = {
    "zerobench_main": [
        {
            "model": "o1",
            "subset": None,
            # Table 3 publishes the per-question average directly, so the value
            # is reported rather than derived and equals the paper's own cell.
            "value": 7496, "unit": "output (completion) tokens per question",
            "scope": "ZeroBench main questions (100 questions), o1 greedy decoding",
            "source_url": "https://arxiv.org/html/2502.09696v2",
            "verified_at": "2026-12-08",
            "verified_against": "Table 3, o1 row, Main questions: #tkns = 7496",
            "config": {"model": "o1", "model_slug": "o1-2024-12-17",
                       "decoding": "greedy", "split": "main questions"},
            "aggregation": "mean completion (output) tokens per question",
            "derived": False,
            "split": "main",
            "note": "Completion tokens only; prompt/image input tokens are not included. "
                    "The paper's own numbers are estimates, but they are the published "
                    "cell, not a figure this registry computed.",
        },
        {
            "model": "o1",
            "subset": "sub",
            "value": 3891, "unit": "output (completion) tokens per subquestion",
            "scope": "ZeroBench subquestions (334 subquestions), o1 greedy decoding",
            "source_url": "https://arxiv.org/html/2502.09696v2",
            "verified_at": "2026-12-08",
            "verified_against": "Table 3, o1 row, Subquestions: #tkns = 3891",
            "config": {"model": "o1", "model_slug": "o1-2024-12-17",
                       "decoding": "greedy", "split": "subquestions"},
            "aggregation": "mean completion (output) tokens per subquestion",
            "derived": False,
            "split": "sub",
            "note": "Completion tokens only; prompt/image input tokens are not included. "
                    "Main questions and subquestions are separate splits and are never "
                    "substituted for each other.",
        },
    ],
    "toolathlon": [
        {
            "model": "Gemini 3 Pro Preview",
            "value": 69376002 / 108, "unit": "total (input + output) tokens per task",
            "scope": "Toolathlon baseline (108 tasks), Gemini 3 Pro Preview run 1 - "
                     "NOT Toolathlon Verified",
            "source_url": "https://huggingface.co/datasets/hkust-nlp/Toolathlon-Trajectories",
            "verified_at": "2026-12-08",
            "verified_against": "published total_tokens 69,376,002 (input 68,397,190 + output "
                                "978,812) over the published 108 task rows",
            "config": {"model": "Gemini 3 Pro Preview", "model_slug": "gemini-3-pro-preview",
                       "run": "gemini-3-pro-preview_1.jsonl", "split": "baseline 108 tasks"},
            "aggregation": "published input+output total tokens / published task count",
            "derived": True,
            # Serialised with full precision; derive on the server so a client
            # never re-implements the division (and its rounding).
            "value_repr": "69376002/108",
            "derived_from": {"total_tokens": 69376002, "input_tokens": 68397190,
                             "output_tokens": 978812, "task_count": 108},
            "note": "Input + output tokens divided by the published task count. Baseline "
                    "Toolathlon only: do not reuse for Toolathlon Verified.",
        },
    ],
}

#: A row qualifier that explicitly adds or forbids tools (never a bare
#: "Pass@1"/"shot" wording, which does not state a tool configuration).
TOOL_QUALIFIER = re.compile(r"\b(?:with\s+tools?|with\s+python|without\s+tools?|no[-\s]tools?)\b",
                            re.I)

#: Units that describe per-run usage.  Only these may flow through usage fields.
AVERAGE_TOKEN_UNITS = frozenset({
    "output tokens per task",
    "output tokens per attempt",
    "total tokens per task",
    "tokens per task",
    "output (completion) tokens per question",
    "output (completion) tokens per subquestion",
    "total (input + output) tokens per task",
})

#: Relative-change wording: never a source of an absolute figure.
_TOKEN_RELATIVE = re.compile(
    r"drops by|drop by|reductions are|fewer tokens|more tokens|its? token usage|"
    r"token usage drops|approximately \d+(?:\.\d+)?%|on a like-for-like", re.I)
#: Absolute per-run usage wording (a number followed by a per-task unit).
_TOKEN_ABSOLUTE = re.compile(
    r"\b(?:average[sd]?|mean|an average of)\b[^.;]{0,80}?\b\d[\d,.]*\s*(?:million|M|k|K)?\s*tokens?\b"
    r"|\b\d[\d,.]*\s*(?:million|M|k|K)\s*(?:input |output |total )?tokens? (?:per|a) (?:task|attempt|run)\b",
    re.I)
_TOKEN_CLAIM = re.compile(
    r"(?P<subject>[A-Z][\w .()'\-]{0,60}?)\s+"
    r"(?:consumed|used|averages?|averaged|required)\s+an?\s+"
    r"(?:average\s+of\s+)?(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<scale>million|M|m|k|K)?\s*(?:input\s+|output\s+|total\s+)?tokens?\s+"
    r"(?:per|a)\s+(?P<unit>task|attempt|run)")
_TOKEN_SCOPE = re.compile(
    r"(?:\b[wW]hen\s+running\s+|\b[oO]n\s+)(?P<scope>[A-Za-z][\w +\-().]{0,44}?)(?=,|;|:)")
_TOKEN_COMPARATIVE = re.compile(
    r"\b(?:while|compared (?:with|to)|versus|vs\.?|\bbut\b|whereas|times fewer)\b", re.I)
_TOKEN_SCOPE_STOP = re.compile(r"(?:always tracks|latest published version)", re.I)
_MODEL_TOKEN = re.compile(r"^(?:[A-Za-z][\w.\-+]*|\d[\w.\-+]*)")
_STOPWORDS = frozenset("""a an the and or but of for to in on at by with from its it this that these
those which were was is are be been has have had not no than then when where how as if also
while compared versus""".split())


def _single_model_subject(subject: str) -> str | None:
    """Return one model name from a clause subject, or None when ambiguous.

    The whole subject must look like a model name: at most three words, each
    word-like, none a stopword or a bare version fragment, and at least one
    carrying a version digit or an all-caps tag ("Opus 5", "Claude Opus 4.5",
    "GPT-5.6 Sol", "Xhigh", "MiniMax-M2.5").  A pronoun subject, two models or
    a fragment such as "4" left from a benchmark name are rejected.
    """
    tokens = [token.strip("()") for token in re.split(r"\s+", subject.strip()) if token.strip("()")]
    if not tokens or len(tokens) > 3:
        return None
    for index, token in enumerate(tokens):
        # A leading bare version fragment ("4.0" left over from a benchmark
        # name) is not a model; a trailing one is ("Opus 5").
        if index == 0 and _only_version(token):
            return None
        if token.casefold() in _STOPWORDS or not _MODEL_TOKEN.match(token) or re.search(r"[,;:]", token):
            return None
    if not any(re.search(r"\d", token) or token.isupper() for token in tokens):
        return None
    return " ".join(tokens)


def _sentence_scopes(sentence: str) -> list[str]:
    """Task-set names a sentence pins the measurement to (deduplicated)."""
    found: list[str] = []
    for match in _TOKEN_SCOPE.finditer(sentence):
        scope = re.sub(r"^(?:the|our|its|this|that)\s+", "", match["scope"].strip(" ,;:"), flags=re.I)
        if not scope or _TOKEN_SCOPE_STOP.search(scope):
            continue
        if _norm(scope) not in {_norm(item) for item in found}:
            found.append(scope)
    return found


def extract_average_token_claims(prose: str) -> list[dict[str, Any]]:
    """Return absolute average-token claims from prose, or [] when unsupported.

    A claim is accepted only when a clause states ``<Model> consumed / used /
    required an average of N tokens per task`` and its sentence names exactly
    one task set ("When running <Benchmark>, ..." or "On <Benchmark>, ...").
    The clause must not carry a comparative, because then the figure belongs
    to a comparison rather than being a usable absolute.

    Everything else is dropped instead of guessed:

    * relative statements (``token usage drops by ~24%``) never yield a number;
    * a sentence whose task set cannot be pinned to one version is dropped
      (``... always tracks the latest published version, X used ...``);
    * a sentence naming several task sets, or a clause naming no model, a
      pronoun, or several models, is dropped as ambiguous scope.

    The task set must also resolve to one canonical benchmark in the registry
    (``resolve_benchmark_name``), so a claim about an aggregate whose version
    is not pinned is not attributed to any comparable row.
    """
    text = re.sub(r'\s+', ' ', prose or '')
    claims: list[dict[str, Any]] = []
    for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z])', text):
        # A clause is judged by its own wording: a relative number in a
        # *different* clause of the same sentence must not suppress an exact
        # absolute (and the reverse: a relative clause never yields a figure).
        if not _TOKEN_ABSOLUTE.search(sentence) or _TOKEN_COMPARATIVE.search(sentence):
            continue
        scopes = [scope for scope in _sentence_scopes(sentence)
                  if resolve_benchmark_name(scope).get("matched")]
        if len(scopes) != 1:
            continue
        for clause in re.split(r";|,(?=\s*(?:and\s+)?[A-Z])", sentence):
            if _TOKEN_COMPARATIVE.search(clause) or _TOKEN_RELATIVE.search(clause):
                continue
            if len(_TOKEN_CLAIM.findall(f" {clause}")) != 1:
                continue  # two figures in one clause: ambiguous scope
            match = _TOKEN_CLAIM.search(f" {clause}")
            if not match:
                continue
            subject = match["subject"]
            if re.search(r"[,;]|\band\b|\bor\b", subject, re.I):
                continue
            model = _single_model_subject(subject)
            if model is None:
                continue
            number = float(match["num"].replace(',', ''))
            scale = (match["scale"] or '').lower()
            if scale in ('million', 'm'):
                number *= 1_000_000
            elif scale == 'k':
                number *= 1_000
            claims.append({
                "benchmark": scopes[0],
                "model": model,
                "value": number,
                "unit": f"output tokens per {match['unit'].lower()}",
                "locator": f"prose:'{scopes[0]}'",
            })
    return claims


# --------------------------------------------------------------------------
# Row-name resolution
# --------------------------------------------------------------------------
_ROW_SUFFIX_MARKER = re.compile(r"\s*\[Vendor report:[^\]]*\]\s*$")
_TRAILING_PARENS = re.compile(r"^(?P<base>.*?)\s*\((?P<inner>[^()]*(?:\([^()]*\)[^()]*)*)\)\s*$")
_VERSION_SPLIT = re.compile(r"^(?P<stem>.*?)[\s_-]+v?(?P<version>\d+(?:\.\d+)*)$")

#: Qualifiers that are scoring conditions, not subsets: the row still describes
#: the whole benchmark set for a "how big / how it is scored" panel.
_INHERITS_TASK_COUNT = re.compile(
    r"^(?:pass@\d+|resolved|almost(?:@1)?|single attempt|em|f1|item[ -]f1|\d+[- ]shot|"
    r"0-shot|3-shot|4-shot|5-shot|no tools|with tools|w/o tools|tools|no-tools|"
    r"with python|0-shot, cot|5-shot cot|pass rate|score|standard|provider adapter|"
    r"offline set|partial|offline subset|offline subset partial score|main|public|aa|"
    r"fc|prompt|overall; fc|overall; prompt|arc prize verified)$", re.I)


def _norm(text: str) -> str:
    """Fold a label to a comparison key without losing version digits."""
    text = text.replace("’", "'")
    text = re.sub(r"\bVendor report:[^\]]*\]", " ", text)
    text = text.replace("[Vendor report: shared]", " ")
    return re.sub(r"[^a-z0-9.\-\s]", "", re.sub(r"[\s_\-]+", " ", text.casefold())).strip()


def _clean_row(name: str) -> str:
    return _ROW_SUFFIX_MARKER.sub("", name or "").strip()


def _qualifier_index(entry: dict[str, Any]) -> tuple[set[str], tuple[str, ...]]:
    """Normalised qualifiers the benchmark declares for itself and its subsets.

    Returns ``(parenthesised, trailing_patterns)``.  ``parenthesised`` covers
    whole trailing parenthetical groups; ``trailing_patterns`` covers
    qualitative row suffixes a benchmark explicitly owns (for example the
    official-harness submission suffix or an official date window), which are
    likewise not subsets.
    """
    found = {_norm(q) for q in entry.get("qualifiers") or ()}
    for spec in (entry.get("subsets") or {}).values():
        found.update(_norm(q) for q in spec.get("qualifiers") or ())
    patterns = tuple(entry.get("trailing_qualifiers") or ())
    return found, patterns


def _strip_trailing(qualifiers: set[str], patterns: tuple[str, ...],
                    label: str) -> tuple[str, list[str]]:
    """Peel the row suffix and owned trailing qualifiers, never a subset.

    A row may carry the vendor marker after its own qualifier, or the label
    itself may carry the marker; the vendor marker is therefore stripped at
    the boundary and again at the end of the label.
    """
    base = _ROW_SUFFIX_MARKER.sub("", label or "").strip()
    taken: list[str] = []
    changed = True
    while changed:
        changed = False
        stripped = _ROW_SUFFIX_MARKER.sub("", base).strip()
        if stripped != base:
            base = stripped
            changed = True
            continue
        if match := _TRAILING_PARENS.match(base):
            qualifier = f"({match['inner'].strip()})"
            if _norm(qualifier) in qualifiers:
                taken.append(qualifier)
                base = match["base"].strip()
                changed = True
                continue
        for pattern in patterns:
            found = re.search(rf"(?:{pattern})\s*$", base, re.I)
            if found:
                remainder = base[:found.start()].strip()
                suffix = found.group(0).strip()
                # Take the pattern only when a name/alias/version is left over:
                # otherwise "AIME 2026" would lose the version it is bound to.
                if remainder and not _only_version(remainder):
                    taken.append(suffix)
                    base = remainder
                    changed = True
                    break
    return base, taken


def _only_version(text: str) -> bool:
    """True when text is only a version/tag number ('', 'v1.1', '2026')."""
    return bool(re.fullmatch(r"[vV]?\d+(?:\.\d+)*", text.strip()))


def _subset_alias_index(entry: dict[str, Any]) -> dict[str, str]:
    """Map normalised subset aliases -> canonical subset key."""
    found: dict[str, str] = {}
    for key, spec in (entry.get("subsets") or {}).items():
        for spelling in (spec.get("matrix_name"), *(spec.get("aliases") or ())):
            if spelling:
                found[_norm(spelling)] = key
    return found


def _split_version(base: str) -> tuple[str, str | None, str]:
    """Return (stem, version, matched_suffix) for 'DeepSWE v1.1' style labels."""
    match = _VERSION_SPLIT.match(base)
    if not match:
        return base, None, ""
    return match["stem"].strip(), match["version"], base[match.start("version"):].strip()


def _declared_names(entry: dict[str, Any]) -> set[str]:
    """Normalised matrix name + aliases for one registry entry."""
    return {_norm(entry["matrix_name"]), *(_norm(a) for a in entry.get("aliases", ()))}


def _match_entry_for(entry: dict[str, Any], clean: str) -> tuple[str | None, list[str], str, list[str]] | None:
    """Match one label against one registry entry.

    Returns ``(subset, qualifiers, base_label, conditions)`` or ``None``.  Only
    a declared version suffix and the benchmark's own declared qualifiers are
    stripped, never an arbitrary parenthetical, so "GPQA Diamond" is never
    "GPQA", and "GPQA-Super" is never the main GPQA set.
    """
    names = _declared_names(entry)
    subset_aliases = _subset_alias_index(entry)
    qualifiers_declared, patterns = _qualifier_index(entry)
    stripped, qualifiers = _strip_trailing(qualifiers_declared, patterns, clean)
    folded = _norm(stripped)
    # A split marker peeled off the trailing group ("ZeroBench (sub)") or
    # appended to / wrapped around the name ("ZeroBench(sub)", "-sub").
    for marker, subset in (entry.get("subset_markers") or {}).items():
        if qualifiers and _norm(qualifiers[-1]) == _norm(f"({marker.strip('()')})"):
            return subset, qualifiers, stripped, []
        pattern = rf"^\s*{re.escape(entry['matrix_name'])}\s*(?:\(\s*)?{re.escape(marker.strip('()'))}\s*\)?\s*$"
        if re.fullmatch(pattern, stripped, re.I):
            return subset, qualifiers, stripped, []
    if folded in names:
        return None, qualifiers, stripped, []
    if folded in subset_aliases:
        return subset_aliases[folded], qualifiers, stripped, []
    # an unregistered named split of a *declared* benchmark (GPQA-Super,
    # FrontierCode (Diamond), ZeroBench subquestions alias, ...) outranks the
    # version-split spelling: "GPQA-Extended Hard" names a different set.
    marker = _unknown_marker(entry, clean)
    if marker is not None:
        base = _strip_split_word(entry, stripped) or stripped
        return marker[0], qualifiers, base, []
    # "<name> <version>" spelling of a subset (DeepSWE v1.1, FrontierSWE v2)
    stem, version, suffix = _split_version(stripped)
    if version is not None and _norm(stem) in names:
        subset = _subset_key_for_version(entry, version)
        if subset is not None:
            return subset, qualifiers, stem, []
        return None
    return None


def _strip_split_word(entry: dict[str, Any], label: str) -> str | None:
    """Drop a registered split's version word ("OSWorld 2.1" -> "OSWorld").

    Used only for labels that then resolve to an unregistered variant of the
    base benchmark ("OSWorld 2.1 (Offline subset)"); the variant keeps no facts.
    """
    for spec in (entry.get("subsets") or {}).values():
        spellings = [spec.get("matrix_name"), *(spec.get("aliases") or ())]
        for spelling in spellings:
            if not spelling:
                continue
            if label.casefold().startswith(f"{spelling.casefold()} "):
                return label[len(spelling):].strip()
    return None


def _subset_key_for_version(entry: dict[str, Any], version: str) -> str | None:
    wanted = _norm(version)
    for key, spec in (entry.get("subsets") or {}).items():
        for spelling in (spec.get("matrix_name"), *(spec.get("aliases") or ())):
            if not spelling:
                continue
            stem, found, _ = _split_version(_norm(spelling))
            if found is not None and found == wanted:
                return key
    return None


_MARKER_SPLIT = re.compile(r"[\s\-_./()]+")


def _marker_tokens(text: str) -> set[str]:
    return {token for token in _MARKER_SPLIT.split(text.casefold()) if token}


def _unknown_marker(entry: dict[str, Any], label: str) -> tuple[str, str | None] | None:
    """Match a label that names an unregistered split of this benchmark.

    Returns ``(subset_marker, display_name)``.  A ``display_name`` of
    ``"optional"`` means the marker only qualifies a registered split (e.g.
    "OSWorld 2.1 (Offline subset)"): the split's own metadata still applies but
    the task count is suppressed.

    Every word of the marker must appear in the label (so "SWE-bench
    Verified-V2" never borrows the Verified count), and the longest matching
    marker wins (so "GPQA-Extended Hard" is not reduced to "Extended").
    """
    base = _norm(_clean_row(label))
    if not any(_norm(name) in base for name in _declared_names(entry)):
        return None  # a marker never decides *which* benchmark a label is
    matches = []
    for marker, display in (entry.get("unknown_subset_markers") or {}).items():
        words = _marker_tokens(marker)
        if words and words <= _marker_tokens(label):
            matches.append((len(marker), marker, display))
    if not matches:
        return None
    _, marker, display = max(matches)
    return ("optional", None) if display == "optional" else (marker, display)


def _pointing(entry: dict[str, Any], folded: str) -> bool:
    """True when a label's leftover text is (or is prefixed by) this entry's name.

    This is the only way a marker may decide *which* registered version a label
    points at (``FrontierCode (Diamond)`` belongs to FrontierCode, not to any
    other benchmark that also lists a Diamond split).
    """
    return any(folded == name or folded.startswith(f"{name} ")
               for name in _declared_names(entry))


def _resolve_clean(clean: str) -> tuple[str, str | None, list[str], str, list[str]] | None:
    """Matcher plus ambiguity guard: a label must point at exactly one entry."""
    hits = []
    for key, entry in _BENCHMARKS.items():
        found = _match_entry_for(entry, clean)
        if found is not None:
            hits.append((key, found, _pointing(entry, _norm(found[2]))))
    if not hits:
        return None
    # An exact registered name/alias (no subset, no qualifier, label == name)
    # outranks a marked variant; only then does the pointing rule apply.
    exact = [hit for hit in hits if hit[1][0] is None and not hit[1][1]
             and _norm(hit[1][2]) in _declared_names(_BENCHMARKS[hit[0]])]
    exact_pointing = [hit for hit in exact if hit[2]]
    if len(exact_pointing) == 1:
        candidates = exact_pointing
    else:
        pointing = [hit for hit in hits if hit[2]]
        candidates = pointing or hits
    if len(candidates) != 1:
        return None  # ambiguous label: resolve to nothing rather than guess
    key, found, _ = candidates[0]
    subset, qualifiers, base, conditions = found
    return key, subset, qualifiers, base, conditions


def _unresolved(name: str, family: str | None, reason: str) -> dict[str, Any]:
    return {"input": name, "matched": False, "benchmark_id": None, "benchmark_name": None,
            "subset": None, "subset_unknown": None, "marker_split": None,
            "qualifier_only": False, "qualifiers": [], "conditions": [],
            "family": family, "reason": reason}


def resolve_benchmark_name(name: str, family: str | None = None) -> dict[str, Any]:
    """Resolve a live row label to a canonical benchmark target.

    The returned dict always has ``matched``; ``benchmark_id``/``benchmark_name``
    are ``None`` for labels no canonical benchmark owns (an internal benchmark
    or a variant with its own unregistered set, e.g. ``SWE-Bench Verified-V2``),
    which is what stops a fact from being borrowed by a similar-looking row.
    A registered benchmark's *named split* (``GPQA-Super``,
    ``FrontierCode (Diamond)``) resolves with ``subset_unknown`` set, and the
    fact resolver then emits no task count for it.
    """
    clean = _clean_row(name) if isinstance(name, str) else ""
    if not clean:
        return _unresolved(name, family, "empty label")
    matched = _resolve_clean(clean)
    if matched is None:
        return _unresolved(name, family, "no canonical benchmark match")
    key, subset, qualifiers, base, conditions = matched
    entry = _BENCHMARKS[key]
    # Tool configuration is read from the untouched label: an alias such as
    # "ZeroBench_main (with python) (pass@5)" must keep saying it used python.
    stated = [value for value in re.findall(
        r"\(([^()]*)\)", clean) if TOOL_QUALIFIER.search(value)]
    for phrase in TOOL_QUALIFIER.findall(clean):
        stated.append(phrase)
    qualifiers = list(qualifiers) + [q for q in dict.fromkeys(stated)
                                     if _norm(q) not in {_norm(x) for x in qualifiers}]
    declared = bool(subset) and subset in (entry.get("subsets") or {})
    subset_spec = (entry.get("subsets") or {}).get(subset, {}) if declared else {}
    marker_display = ((entry.get("unknown_subset_markers") or {}).get(subset)
                      if subset and not declared else None)
    marker_split = _subset_key_by_name(entry, marker_display) if marker_display else None
    display = subset_spec.get("matrix_name") or marker_display or entry["matrix_name"]
    return {
        "input": name,
        "matched": True,
        "benchmark_id": key,
        "benchmark_name": display,
        "subset": subset if declared else marker_split,
        "subset_unknown": (subset if subset is not None and not declared and marker_split is None
                           else None),
        "qualifier_only": subset == "optional",
        "qualifiers": qualifiers,
        "conditions": conditions,
        "family": family or entry.get("family"),
        "base_label": base,
    }


def _subset_key_by_name(entry: dict[str, Any], display: str | None) -> str | None:
    """Registered subset key whose matrix name/alias is exactly ``display``."""
    if not display:
        return None
    for key, spelling in _subset_alias_index(entry).items():
        if spelling == _norm(display):
            return key
    return None


# --------------------------------------------------------------------------
# Fact extraction
# --------------------------------------------------------------------------
_OVERRIDE_INHERIT_DENY = ("average_tokens",)


def _copy_fact(fact: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe shallow copy of a fact record."""
    copied: dict[str, Any] = {}
    for key, value in fact.items():
        copied[key] = dict(value) if isinstance(value, dict) else value
    copied.setdefault("evidence", "first_party_page")
    return copied


def _fact_scope_note(resolved: dict[str, Any], fact: dict[str, Any]) -> str:
    qualifiers = resolved.get("qualifiers") or []
    if not qualifiers:
        return fact["scope"]
    return f"{fact['scope']}; row qualifiers: {', '.join(qualifiers)}"


def _apply_overrides(resolved: dict[str, Any], fact: dict[str, Any]) -> dict[str, Any]:
    """Bind a fact to one subset when a subset report discloses its own value."""
    key = resolved.get("benchmark_id")
    subset = resolved.get("subset")
    overrides = ((FACTS.get(key) or {}).get("subsets") or {}) if key else {}
    spec = overrides.get(subset)
    if not spec:
        return fact
    own = spec.get(fact["_kind"])
    if not own:
        return fact
    return _copy_fact({"value": own["value"], "unit": own["unit"],
                       "scope": _fact_scope_note(resolved, own), "source_url": own["source_url"],
                       "_kind": fact["_kind"], "evidence": own.get("evidence", "first_party_page"),
                       "verified_at": own.get("verified_at")})


def _subset_fact(resolved: dict[str, Any], kind: str) -> dict[str, Any] | None:
    """A declared split's own record; a declared split never borrows the parent's."""
    key = resolved.get("benchmark_id")
    subset = resolved.get("subset")
    if key is None or subset is None:
        return None
    spec = ((FACTS.get(key) or {}).get("subsets") or {}).get(subset) or {}
    return spec.get(kind)


def _marker_qualified(resolved: dict[str, Any]) -> bool:
    """True for a row whose label names a split marker (e.g. "Verified (Pass@1)")."""
    key = resolved.get("benchmark_id")
    entry = _BENCHMARKS.get(key) if key else None
    if not entry or not entry.get("unknown_subset_markers"):
        return False
    tokens = _marker_tokens(resolved.get("input") or "")
    markers = set(entry["unknown_subset_markers"])
    markers.update(entry.get("subset_markers") or {})
    return any(_marker_tokens(marker) <= tokens for marker in markers)


def _declared_split(resolved: dict[str, Any]) -> bool:
    """True when the row resolved to a registered split of a registered benchmark."""
    key = resolved.get("benchmark_id")
    subset = resolved.get("subset")
    return bool(key and subset and subset in ((_BENCHMARKS.get(key) or {}).get("subsets") or {}))


def _parent_fact(resolved: dict[str, Any], kind: str) -> dict[str, Any] | None:
    key = resolved.get("benchmark_id")
    if key is None:
        return None
    spec = FACTS.get(key) or {}
    if kind == "task_count" and isinstance(spec.get("task_count"), dict):
        return spec["task_count"]
    return None


def _reason_for_task_count(resolved: dict[str, Any]) -> str:
    key = resolved.get("benchmark_id")
    if not key:
        return "unresolved_benchmark"
    if resolved.get("subset_unknown"):
        return "unregistered_subset"
    if resolved.get("qualifier_only"):
        return "unregistered_subset"
    if key in FACTS and not (FACTS[key].get("task_count") if isinstance(FACTS[key].get("task_count"), dict) else _subset_fact(resolved, "task_count")):
        return "no_verified_task_count"
    return "no_verified_task_count"


def _model_scope(resolved: dict[str, Any]) -> dict[str, Any] | None:
    """The model/config a row's usage number would describe, when it is one config.

    A row is a benchmark, not a model: unless a caller passes an explicit
    model/configuration, average-token usage cannot be attributed, so it is
    withheld rather than attached to whichever model happens to be ranked.
    """
    return None


def _configuration_ok(resolved: dict[str, Any]) -> bool:
    """Whether a row's stated configuration matches the reference run's config."""
    stated = {q for q in resolved.get("qualifiers") or () if TOOL_QUALIFIER.search(q.casefold())}
    if not stated:
        return True
    entry = _BENCHMARKS.get(resolved.get("benchmark_id") or "") or {}
    allowed = {_norm(q) for q in entry.get("allowed_qualifiers") or ()}
    # An explicit "with tools"/"with python" row never shows a no-tool reference;
    # a merely restated "no tools" row matches the reference configuration.
    if any(re.search(r"\b(?:with|python)", q, re.I) for q in stated):
        return False
    return all(any(_norm(q) in allowed for allowed_q in allowed) for q in stated)


USAGE_DISCLAIMER = ("Report-published reference figure for the listed model and configuration "
                    "in that report's own evaluation. It is not a BHI measurement, does not "
                    "describe the leaderboard row or other models, and is not comparable across "
                    "benchmark versions.")


def _usage_records(resolved: dict[str, Any], model: str | None,
                   configuration: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the publisher's own reference usage figures for this row target.

    Each record is scoped by benchmark, split and model/configuration.  A row
    is not a model, so when the caller passes no model every record for the
    resolved split is returned with ``as_reference: True`` and a disclaimer;
    the UI must render them as scoped references, never as a row attribute.
    Unknown variants inherit nothing, and a record never crosses splits.
    """
    key = resolved.get("benchmark_id")
    if key is None or resolved.get("subset_unknown"):
        return []
    if not _configuration_ok(resolved):
        # A row that states a different tool/scoring configuration must not
        # display a reference measured under another one.
        return []
    subset = resolved.get("subset")
    found = []
    for record in USAGE_RECORDS.get(key, ()):
        if record.get("subset") != subset:
            continue  # a main-split figure never appears on another split
        if model is not None and _norm(record.get("model", "")) != _norm(model):
            continue
        if configuration:
            record_config = record.get("config") or {}
            if any(record_config.get(name) is not None
                   and _norm(str(record_config.get(name))) != _norm(str(value))
                   for name, value in configuration.items()):
                continue  # explicit configuration that the record does not match
        copied = _copy_fact(record)
        copied["as_reference"] = True
        copied["disclaimer"] = USAGE_DISCLAIMER
        found.append(copied)
    return found


def _average_tokens_entry(resolved: dict[str, Any], model: str | None,
                          configuration: dict | None) -> tuple[dict | None, str | None]:
    """Per-row usage fact: only a verified, model-scoped absolute figure passes."""
    key = resolved.get("benchmark_id")
    if key is None:
        return None, "unresolved_benchmark"
    if resolved.get("subset_unknown"):
        return None, "unregistered_subset"
    if not _configuration_ok(resolved):
        return None, "configuration_mismatch"
    if model is None:
        return None, "no_model_scope"
    fact = (FACTS.get(key) or {}).get("average_tokens")
    if not isinstance(fact, dict):
        return None, "no_verified_average_tokens"
    if _norm(fact.get("model", "")) != _norm(model):
        return None, "no_verified_average_tokens_for_model"
    if fact.get("unit") not in AVERAGE_TOKEN_UNITS:
        return None, "no_verified_average_tokens"
    return _copy_fact(fact), None


def _source_block(key: str, resolved: dict[str, Any]) -> dict[str, Any]:
    entry = _BENCHMARKS.get(key) or {}
    subset_spec = (entry.get("subsets") or {}).get(resolved.get("subset") or "", {})
    url = _SUBSET_SOURCE_URLS.get((key, resolved.get("subset"))) or entry.get("source_url")
    return {
        "id": SOURCE_IDS.get(key),
        "publisher": _PUBLISHERS.get(key),
        "url": url,
        "methodology_url": entry.get("methodology_url"),
        "release": dict(_RELEASED.get(key) or {}) or None,
    }


def _safe_description(text: str | None) -> str | None:
    """Mask descriptions that would restate security or life-science content."""
    if not text:
        return None
    sentences = re.split(r'(?<=[.;])\s+', text)
    kept = [s for s in sentences if not _SENSITIVE_DESCRIPTION.search(s)]
    return " ".join(kept).strip() or None


def restrict_fact(fact: dict[str, Any] | None) -> dict[str, Any] | None:
    """Apply the aggregate-only rule to one metadata record in place."""
    if isinstance(fact, dict) and "description" in fact:
        fact["description"] = _safe_description(fact.get("description"))
    return fact


def _blank_schema(name: str, family: str | None = None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "name": _clean_row(name),
        "family": family,
        "benchmark": None,
        "task_count": None,
        "task_count_reason": None,
        "average_tokens": None,
        "average_tokens_reason": None,
        "reference_average_tokens": [],
        "verified": [],
        "unresolved": [],
    }


def get_benchmark_facts(name: str, family: str | None = None,
                        *, model: str | None = None,
                        configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return verified metadata for one benchmark row, or explicit nulls.

    Parameters
    ----------
    name:
        A live matrix row label, e.g. ``"SWE-bench Verified [Vendor report:
        shared]"`` or ``"Terminal-Bench 4.1"``.  Display markers are ignored.
    family:
        Optional caller-supplied family label; it is echoed but never used to
        look a benchmark up (families group several rows).
    model / configuration:
        Optional model and harness/effort scope.  ``average_tokens`` is only
        returned when a verified per-run figure exists for that exact
        model/configuration.

    Returns
    -------
    dict with ``benchmark`` (id/name/family/description/source/release),
    ``task_count`` (value/unit/scope/source_url/verified_at/evidence),
    ``average_tokens`` (value/unit/scope/model/config/source_url/...) or
    ``None`` plus an explicit ``*_reason``; ``reference_average_tokens`` holds
    report-published reference figures that are explicitly NOT attributed to
    the row; and ``verified``/``unresolved`` listings for a provenance panel.
    """
    from .benchmark_facts_catalog import apply_catalog, apply_count_review

    result = _blank_schema(name, family)
    resolved = resolve_benchmark_name(name, family)
    if not resolved.get("matched"):
        result["unresolved"].append({"field": "benchmark", "reason": resolved.get("reason")})
        result["task_count_reason"] = result["average_tokens_reason"] = "unresolved_benchmark"
        return apply_count_review(apply_catalog(result, name), name)
    key = resolved["benchmark_id"]
    entry = _BENCHMARKS[key]
    subset_spec = (entry.get("subsets") or {}).get(resolved.get("subset") or "", {})
    result["name"] = resolved["benchmark_name"]
    result["family"] = family or entry.get("family")
    result["benchmark"] = {
        "id": key,
        "name": resolved["benchmark_name"],
        "family": entry.get("family"),
        "subset": resolved.get("subset"),
        "qualifiers": list(resolved.get("qualifiers") or []),
        "description": _safe_description(entry.get("description")),
        "row_qualifier": _safe_description(subset_spec.get("row_qualifier") or entry.get("row_qualifier")),
        "source": _source_block(key, resolved),
    }
    result["benchmark"] = restrict_fact(result["benchmark"])
    result["verified"].append({"field": "benchmark", "source_url": (result["benchmark"]["source"] or {}).get("url")})

    # --- task_count -----------------------------------------------------
    # A registered split only ever uses its own record; a bare qualifier row
    # (e.g. "(Single attempt)" or "(Resolved)") inherits the parent's set size.
    fact = _subset_fact(resolved, "task_count")
    if (fact is None and not _declared_split(resolved) and not resolved.get("qualifier_only")
            and not _marker_qualified(resolved)):
        # Only a bare scoring-condition row inherits its parent's set size; a
        # split variant (OSWorld 2.1 offline, a marker suffix) reports nothing.
        fact = _parent_fact(resolved, "task_count")
    if fact is None:
        result["task_count_reason"] = _reason_for_task_count(resolved)
        result["unresolved"].append({"field": "task_count", "reason": result["task_count_reason"]})
    else:
        bound = _copy_fact({"value": fact["value"], "unit": fact["unit"],
                            "scope": _fact_scope_note(resolved, fact),
                            "source_url": fact["source_url"],
                            "verified_at": fact.get("verified_at"),
                            "evidence": fact.get("evidence", "first_party_page"),
                            "_kind": "task_count"})
        bound = _apply_overrides(resolved, bound)
        bound.pop("_kind", None)
        result["task_count"] = bound
        result["verified"].append({"field": "task_count", "source_url": bound["source_url"]})

    # --- reference usage (never a row attribute) ------------------------
    result["reference_average_tokens"].extend(_usage_records(resolved, model, configuration))

    # --- average_tokens -------------------------------------------------
    usage, reason = _average_tokens_entry(resolved, model, configuration)
    if usage is None:
        result["average_tokens_reason"] = reason
        result["unresolved"].append({"field": "average_tokens", "reason": reason})
    else:
        usage["config"] = dict(usage.get("config") or {})
        if configuration:
            usage["config"].update(configuration)
        usage["scope"] = _fact_scope_note(resolved, usage)
        if usage.get("unit") not in AVERAGE_TOKEN_UNITS:  # pragma: no cover - registry invariant
            raise ValueError(f"average_tokens unit {usage.get('unit')!r} is not a per-run usage unit")
        result["average_tokens"] = usage
        result["verified"].append({"field": "average_tokens", "source_url": usage["source_url"]})
    return apply_count_review(apply_catalog(result, name), name)


# --------------------------------------------------------------------------
# Live-snapshot evidence (read-only)
# --------------------------------------------------------------------------
def load_snapshot_names(root: str | None = None) -> dict[str, Any] | None:
    """Read the current published snapshot's benchmark labels, if available.

    Returns ``{"generation", "snapshot_date", "names"}`` or ``None``.  This is
    read-only: the module never writes, publishes or refreshes a snapshot.
    """
    import csv
    import json
    from importlib import import_module
    from pathlib import Path

    try:
        pointer = import_module(SNAPSHOT_MODULE)
        published = pointer.current(Path(root or SNAPSHOT_ROOT))
    except Exception:  # pragma: no cover - import/environment dependent
        return None
    if published is None:
        return None
    names: list[str] = []
    try:
        with (published / INPUT_NAME).open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            column = header.index("Benchmark") if "Benchmark" in header else 0
            for row in reader:
                if row and row[column].strip():
                    names.append(row[column].strip())
    except (OSError, ValueError, StopIteration):
        return None
    snapshot_date = None
    try:
        snapshot_date = json.loads((published / "run_metadata.json").read_text(encoding="utf-8")).get(
            "snapshot_date")
    except (OSError, ValueError, AttributeError):
        pass
    return {"generation": published.name, "snapshot_date": snapshot_date, "names": names}


def in_snapshot(name: str, names: Iterable[str]) -> bool:
    """True when the (display-stripped) label appears in the snapshot labels."""
    target = _norm(_clean_row(name))
    return any(_norm(_clean_row(candidate)) == target for candidate in names)


def iter_resolved(names: Iterable[str]) -> Iterable[dict[str, Any]]:
    """Yield (label, resolution) pairs for a snapshot name list."""
    for label in names:
        yield label, resolve_benchmark_name(label)


def audit_snapshot(names: Iterable[str]) -> dict[str, Any]:
    """Summarise how a snapshot's labels resolve; used by tests and the UI badge."""
    matched: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for label in names:
        resolved = resolve_benchmark_name(label)
        if resolved["matched"]:
            matched.append({"label": label, "benchmark_id": resolved["benchmark_id"],
                            "benchmark_name": resolved["benchmark_name"],
                            "subset": resolved["subset"]})
        else:
            unresolved.append(label)
    return {"matched": matched, "unresolved": unresolved,
            "matched_count": len(matched), "unresolved_count": len(unresolved)}


__all__ = [
    "AVERAGE_TOKEN_UNITS", "FACTS", "SCHEMA_VERSION", "SOURCE_IDS",
    "audit_snapshot", "extract_average_token_claims", "get_benchmark_facts",
    "in_snapshot", "iter_resolved", "load_snapshot_names", "resolve_benchmark_name",
    "restrict_fact",
]