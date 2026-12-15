"""Display group definitions. Families do not change the BHI calculation rows."""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from .vendor_reports import ROW_MARKER, _benchmark_identity
from .verified_report_protocols import is_verified_row

PROGRAMBENCH_URL = "https://programbench.com/"
_PROGRAM = {
    "(resolved; mini-swe-agent)": ("official_resolved", "Resolved / 完全解决（官方 mini-SWE-agent）", "统计通过全部行为测试的任务比例。", -2),
    "(almost; mini-swe-agent)": ("official_almost", "Almost / 几乎解决（官方 mini-SWE-agent）", "统计通过至少 95% 行为测试的任务比例。", -1),
    "(almost solved)": ("almost", "Almost / 几乎解决", "单个任务通过至少 95% 的行为测试才计为几乎解决；总分是达到该门槛的任务比例。", 1),
    "(almost@1)": ("almost_at_1", "Almost@1 / 单次尝试几乎解决", "按报告标注的单次尝试统计几乎解决率；不能默认与未说明尝试次数的 Almost 成绩合并计分。", 2),
    "(resolved)": ("resolved", "Resolved / 完全解决", "统计通过全部行为测试的任务比例。", 0),
    "(fully resolved)": ("resolved", "Resolved / 完全解决", "统计通过全部行为测试的任务比例。", 0),
    "": ("unspecified", "报告未明确评分口径", "原表仅标注 ProgramBench，不能仅凭名称或分数推断为完全解决率或几乎解决率。", 3),
}
# Explicit families retain existing product-specific grouping and priorities.
# New benchmarks normally use the qualifier grammar below rather than this list.
_KNOWN = re.compile(
    r"^(Humanity's Last Exam|HLE-Full|HLE-Diamond|GPQA Diamond|SWE-bench Pro(?: \(Public\))?|"
    r"SWE-bench Verified|SWE-bench Multilingual|Terminal-Bench(?:-Science)? \d+(?:\.\d+)+|"
    r"FrontierCode \d+(?:\.\d+)*|DeepSWE \d+(?:\.\d+)*|OSWorld[- ]v?\d+(?:\.\d+)*|"
    r"MMMU-Pro|MMLU[- ]Pro|BrowseComp|AutomationBench(?: \d+(?:\.\d+)*)?|DeepSearchQA|SciCode|BFCL v4|ARC-AGI-3|"
    r"LiveCodeBench|LiveBench|Work360|Mistral Multilingual Evals)"
    r"(?=\s*\(|$)(.*)$", re.I,
)


_QUALIFIER = re.compile(
    r"(?:pass\s*[@^]\s*\d+|recall@\d+|acc(?:uracy)?(?:@\d+(?:\.\d+)?)?|"
    r"pass rate|success rate|score|resolved|exact match|em|f1(?:[- ]score)?|item[- ]f1|"
    r"\d+(?:\s*[-–]\s*\d+)?[- ]shot|cot|chain of thought|llm[- ]judge|"
    r"(?:with|without|no) (?:tools|python|search|subtitles)|w/\s*(?:tools|python|search)|"
    r"worst case|best case|overall|average(?: over \d+)?|single attempt|"
    r"cheating[- ]adjusted(?: accuracy)?|relaxed score|similarity score|"
    r"python tool|prompt|[\w -]+ harness)", re.I,
)
_HELM = re.compile(r"^HELM Capabilities \((helm-v[^;]+);\s*[^|]+\|\s*(.+?)\s+-\s+(.+)\)$", re.I)
_FAMILY_ALIASES = {
    'aime25': 'AIME 2025',
    'simple qa verified': 'SimpleQA-Verified',
    'simpleqa verified': 'SimpleQA-Verified',
    'tau2': 'Tau2-bench',
    'taubench v2': 'Tau2-bench',
    'τ2 bench': 'Tau2-bench',
    'osworld v2.1': 'OSWorld 2.1',
    'mcp mark': 'MCPMark',
    'agi eval': 'AGIEval',
    'math vision': 'MathVision',
}


def _qualifier(value: str) -> bool:
    return all(_QUALIFIER.fullmatch(part.strip()) for part in re.split(r'[,;]', value))


def _fallback(label: str) -> tuple[str, str]:
    """Strip recognized trailing conditions only, not unknown subsets or versions."""
    label = re.sub(r'^LiveCodeBench\s*\(v(\d+(?:\.\d+)*)\)', r'LiveCodeBench v\1', label, flags=re.I)
    label = re.sub(r'^HMMT\s+(\d{4})\s+\((Feb|Nov)\)$', r'HMMT \2 \1', label, flags=re.I)
    label = re.sub(r'^(HMMT\s+(?:Feb|Nov))\.\s+', r'\1 ', label, flags=re.I)
    label = re.sub(r'^(?:TauBench v2|τ2-bench)\s*\((Airline|Retail|Telecom)\)',
                   r'Tau2-bench-\1', label, flags=re.I)
    conditions = []
    while True:
        if match := re.search(r'\s*\(([^()]*)\)\s*$', label):
            if not _qualifier(match[1]):
                break
        elif match := re.search(r'\s+((?:with|without|no) (?:tools|python|search|subtitles)|pass[@^]\d+|\d+[- ]shot)$', label, re.I):
            if not _qualifier(match[1]):
                break
        else:
            break
        conditions.append(match[1])
        label = label[:match.start()].rstrip()
    label = re.sub(r'^HMMT\s+(\d{4})\s+(Feb|Nov)$', r'HMMT \2 \1', label, flags=re.I)
    label = re.sub(r'(?<=\w)[-_]v(?=\d+\b)', ' v', label, flags=re.I)
    return label, ' · '.join(reversed(conditions))


_AA_IMPLEMENTATIONS = {
    'terminal bench aa 4.1': ('terminal bench 4.1', 'Terminal-Bench 4.1', 'AA 复测 · Pass@1',
        '同一 4.1 题集，AA 的运行配置和成绩单独保留。',
        'https://artificialanalysis.ai/methodology/coding-agents-benchmarking#index-components'),
    'automationbench aa': ('automationbench', 'AutomationBench', 'AA 复测 · 目标完成比例',
        'AA 使用 Zapier 的 657 项私有任务；AA 按目标完成比例评分，Zapier 榜单按完整任务通过率评分。',
        'https://artificialanalysis.ai/evaluations/automationbench-aa'),
    'swe atlas qna aa': ('swe atlas', 'SWE-Atlas · Codebase Q&A', 'AA 复测 · Codebase Q&A',
        '使用 Scale AI 的同一套 124 道 Codebase Q&A 题，保留 AA 调整后的评分细则和裁判配置。',
        'https://artificialanalysis.ai/methodology/coding-agents-benchmarking#index-components'),
}


def descriptor(name: str) -> dict | None:
    """Display-group descriptor for a ranking row name (cached; returns a copy)."""
    spec = _descriptor_cached(str(name))
    return dict(spec) if spec is not None else None


@lru_cache(maxsize=65536)
def _descriptor_cached(name: str) -> dict | None:
    key, label = _benchmark_identity(name)
    if key == 'swe atlas qna':
        return {'id': 'swe atlas', 'label': 'SWE-Atlas · Codebase Q&A', 'metric': 'qna', 'title': '原始 Codebase Q&A',
                'description': '只归并问答题集；Test Writing 和 Refactoring 不属于这组。', 'priority': 0,
                'methodology_url': 'https://labs.scale.com/leaderboard/sweatlas-qna',
                'merge_rule': 'aa_same_tasks', 'normalized_label': label}
    if key in _AA_IMPLEMENTATIONS or name == 'SWE-Atlas':
        family, title, implementation, description, url = _AA_IMPLEMENTATIONS['swe atlas qna aa' if name == 'SWE-Atlas' else key]
        return {'id': family, 'label': title, 'metric': 'aa_implementation', 'title': implementation,
                'description': description, 'priority': 1, 'methodology_url': url,
                'merge_rule': 'aa_same_tasks', 'normalized_label': label}
    frontier_official = name == 'FrontierCode (Diamond)'
    if frontier_official or key == 'frontiercode aa 2.0':
        return {'id': 'frontiercode 2.0', 'label': 'FrontierCode 2.0',
                'metric': 'cognition_main' if frontier_official else 'aa_rerun',
                'title': 'Cognition 官方榜 · 2.0 主评测集' if frontier_official else 'Artificial Analysis 复测 · FrontierCode-AA 2.0',
                'description': ('此独立数据入口实际读取 Cognition 的 FrontierCode 2.0 主评测集，Diamond 是后台旧行名。' if frontier_official else
                                'Artificial Analysis 明确使用 Cognition 的同一套 132 个任务、测试和评分规范，但单列其裁判模型和三次尝试设置。原始成绩分开算。'),
                'priority': -2 if frontier_official else 1,
                'methodology_url': ('https://cognition.com/frontiercode' if frontier_official else
                                    'https://artificialanalysis.ai/methodology/coding-agents-benchmarking#evaluated-tasks'),
                'merge_rule': 'frontiercode_same_tasks', 'normalized_label': label}
    if label.casefold() == 'vals index v2.3' and ROW_MARKER not in name:
        return {'id': _benchmark_identity(label)[0], 'label': 'Vals Index v2.3',
                'metric': 'vals_ai_official_index', 'title': 'Vals AI 官方榜 · v2.3 综合准确率',
                'description': '使用 Vals AI 发表的同版综合分；厂商报告另列，不混合成绩。',
                'priority': -1, 'methodology_url': 'https://www.vals.ai/benchmarks/vals_index',
                'merge_rule': 'registered_family', 'normalized_label': label}
    if match := re.fullmatch(r"agents?'?s? last exam(?:\s+v?(\d+(?:\.\d+)*))?(?:\s*\(([^)]+)\))?", label, re.I):
        version, condition = match.groups()
        version_label = f"v{version}" if version else "版本未标注"
        condition_label = condition or "指标未标注"
        return {"id": "agents-last-exam", "label": "Agents' Last Exam",
                "metric": f"{version or 'unspecified'}:{(condition or 'unspecified').casefold()}",
                "title": f"{version_label} · {condition_label}",
                "description": "保留原报告标注的版本和口径；CLI、ALL、Pass@1、Pass rate 和 Score 分别展示，不混算。",
                "priority": (0 if version else 10) + (0 if condition and condition.casefold() == 'score' else 1 if not condition else 2),
                "methodology_url": None, "merge_rule": "agents_last_exam", "normalized_label": label}
    if match := re.fullmatch(r"program\s*-?\s*bench\s*(.*)", label, re.I):
        suffix = match[1].strip()
        metric, title, description, priority = _PROGRAM.get(suffix.casefold(), (suffix.casefold(), suffix, "以原始报告标签为准。", 4))
        return {"id": "programbench", "label": "ProgramBench", "metric": metric, "title": title,
                "description": description, "priority": priority, "methodology_url": PROGRAMBENCH_URL,
                "merge_rule": "programbench", "normalized_label": label}
    if match := re.fullmatch(r"(SWE-bench (?:Verified|Multilingual)) (official harness submission .+)", label, re.I):
        base, protocol = match.groups()
        return {"id": _benchmark_identity(base)[0], "label": base, "metric": "official_harness",
                "title": "官方榜单 · % Resolved", "description": protocol, "priority": -1,
                "methodology_url": "https://www.swebench.com/", "merge_rule": "swe_official", "normalized_label": label}
    if match := _HELM.fullmatch(label):
        version, scenario, condition = match.groups()
        family = f"HELM {scenario} ({version.removeprefix('helm-')})"
        merge_rule = 'helm_scenario'
    elif (match := _KNOWN.fullmatch(label)) and not re.match(r'^LiveCodeBench\s*\(v\d', label, re.I):
        family, condition = match.groups()
        merge_rule = 'registered_family'
    else:
        family, condition = _fallback(label)
        merge_rule = 'known_qualifiers' if condition else 'same_name'
    # These adapters carry version-specific scoring labels. Group the
    # published recipe with the benchmark, keeping the recipe as its own row.
    if suffix := re.search(r'\s*(\((?:Epoch AI|CompassAcademic|SkyEval); [^()]*\))$', label):
        family = label[:suffix.start()].strip()
        condition = suffix[1]
        merge_rule = 'registered_family'
    family_alias = _FAMILY_ALIASES.get(_benchmark_identity(family)[0])
    family = family_alias or family
    family_key = _benchmark_identity(family)[0]
    if not family_key:
        return None
    condition = condition.strip()
    priority = int(bool(condition))
    if family_key == 'livebench' and condition.casefold().startswith('(livebench-'):
        priority = -2 if condition.casefold().startswith('(livebench-2.') else -1
    elif family_key == 'livecodebench' and condition.casefold().startswith('(official;'):
        priority = -1
    elif family_key == 'arc agi 3':
        priority = {'(standard)': -2, '(provider adapter)': -1}.get(condition.casefold(), priority)
    elif family_key == 'bfcl v4':
        priority = {'(overall; fc)': -2, '(overall; prompt)': -1}.get(condition.casefold(), priority)
    return {"id": family_key, "label": family, "metric": condition.casefold() or "unspecified",
            "title": condition or "未附加评分条件", "description": "按原始来源的评分条件单独计算，不与其他口径混算。",
            "priority": priority, "methodology_url": None, "normalized_label": label,
            "merge_rule": 'registered_alias' if family_alias else merge_rule}


# --------------------------------------------------------------------------- #
# Score source kind: used to pick the representative ("primary") strategy.
# See docs/METHODOLOGY.md. Static rules only, so every view (main ranking,
# sandbox, history, comparison) orders strategies identically.
# --------------------------------------------------------------------------- #
OFFICIAL = "official"          # benchmark publisher's own leaderboard / harness
THIRD_PARTY = "third_party"    # independent re-evaluation (Artificial Analysis, HELM)
VENDOR_REPORT = "vendor_report"  # model vendor technical report / model card
OTHER = "other"                # legacy rows without a recorded publisher
SOURCE_KIND_ORDER = {OFFICIAL: 0, THIRD_PARTY: 1, VENDOR_REPORT: 2, OTHER: 3}
SOURCE_KIND_LABELS = {
    OFFICIAL: "官方榜单",
    THIRD_PARTY: "独立第三方复测",
    VENDOR_REPORT: "模型厂商报告",
    OTHER: "历史数据（未记录发布方）",
}
_THIRD_PARTY_PUBLISHERS = {"artificial analysis"}
_OFFICIAL_NAME = re.compile(r"\bofficial\b|^(?:LMArena|(?:Code|Vision|Search|Agent) Arena\b)", re.I)


def _live_board_kinds() -> dict[str, str]:
    global _LIVE_KINDS
    if _LIVE_KINDS is None:
        try:
            from .live_boards import BOARDS
        except Exception:  # pragma: no cover - optional adapters unavailable
            BOARDS = {}
        _LIVE_KINDS = {board["matrix_row"]: (THIRD_PARTY if str(board.get("publisher", "")).casefold()
                                             in _THIRD_PARTY_PUBLISHERS else OFFICIAL)
                       for board in BOARDS.values() if board.get("matrix_row")}
    return _LIVE_KINDS


_LIVE_KINDS: dict[str, str] | None = None


def source_kind(name: str, item: dict | None = None) -> str:
    """Classify where a ranking row's scores come from (row name only)."""
    if ROW_MARKER in name and name.endswith("]"):
        return VENDOR_REPORT
    if kind := _live_board_kinds().get(name):
        return kind
    if name.startswith('HELM ') or any(mark in name for mark in ('(Epoch AI;', '(CompassAcademic;', '(SkyEval;')):
        return THIRD_PARTY
    item = item if item is not None else descriptor(name)
    if _OFFICIAL_NAME.search(name) or (item and item.get("priority", 0) < 0):
        return OFFICIAL
    return OTHER


def strategy_title(name: str, item: dict) -> str:
    if item.get('metric') != 'unspecified' or name not in _live_board_kinds():
        return item['title']
    from .live_boards import BOARDS

    board = next((b for b in BOARDS.values() if b.get('matrix_row') == name), {})
    return f'{board["publisher"]} · {board["metric"]}' if board.get('metric') and board.get('publisher') else item['title']


def strategy_order(name: str, item: dict | None = None) -> tuple:
    """Primary-strategy sort key: source kind, verified join, priority, name.

    The BHI value never takes part, so the representative row cannot be chosen
    because it scores well.
    """
    item = item if item is not None else (descriptor(name) or {"priority": 0})
    return (SOURCE_KIND_ORDER[source_kind(name, item)], not is_verified_row(name), item["priority"], name.casefold(), name)


def primary_reason(name: str, group: dict[str, dict]) -> str:
    """Human-readable reason why ``name`` is first under ``strategy_order``."""
    others = [other for other in group if other != name]
    if not others:
        return '当前快照只有这一种口径满足入榜条件。'
    other = min(others, key=lambda candidate: strategy_order(candidate, group[candidate]))
    item, alternative = group[name], group[other]
    kind, alternative_kind = source_kind(name, item), source_kind(other, alternative)
    if kind != alternative_kind:
        return f'来源优先：{SOURCE_KIND_LABELS[kind]}排在{SOURCE_KIND_LABELS[alternative_kind]}之前。'
    if is_verified_row(name) and not is_verified_row(other):
        return '来源同级；优先展示按已核实的同一评分设置对齐的报告成绩。'
    if item['priority'] != alternative['priority']:
        if item['priority'] < 0:
            return f'来源同级；优先使用登记的配置「{item["title"]}」。'
        if item['metric'] == 'unspecified' and item['priority'] == 0:
            return '来源同级；未附加评分条件的口径优先于带附加条件的口径。'
        return f'来源同级；按此 Benchmark 登记的口径优先级，先选「{item["title"]}」。'
    if display_name(name).casefold() != display_name(other).casefold():
        return '来源与口径优先级相同；按评分行名称的字母序选定。'
    return '来源等级、口径优先级及显示名称相同；按后台行标识的固定字母序选定。'


def merge_notes(group: dict[str, dict]) -> list[str]:
    family = next(iter(group.values()))['label']
    rules = {entry['merge_rule'] for entry in group.values()}
    notes = [f'忽略来源后缀并规范化名称后，这些评分行归到同一展示家族「{family}」。']
    if any(is_verified_row(name) for name in group):
        notes.append('已经核实为同一设置的报告先拼成一条评分行；其他口径仍是独立评分行。')
    if 'aa_same_tasks' in rules:
        notes.append('AA 是同一评测的独立实现，同版题集放在同一个条目下，但复测框架和分数仍分别保留。')
    if 'frontiercode_same_tasks' in rules:
        notes.append('两套公开实现使用同一套 132 道题；主榜只显示 FrontierCode 2.0 一项，Cognition 和 Artificial Analysis 的分数分别保留。')
    if 'registered_alias' in rules:
        notes.append('本组用到了已登记的别名映射；不是根据名称相似度猜测。')
    if 'helm_scenario' in rules:
        notes.append('HELM 按相同版本和评测场景分组，场景下的指标分别计算。')
    if 'agents_last_exam' in rules:
        notes.append('Agents’ Last Exam 是显式登记的家族：不同版本和报告指标可以一起展示，但仍保留各自版本。')
    if 'programbench' in rules:
        notes.append('ProgramBench 的完全解决率、几乎解决率及未注明条件的报告是同一项目的不同评分口径。')
    if rules & {'registered_family', 'swe_official'}:
        if re.search(r'\d+\.\d+', family):
            notes.append('本家族保留名称里的版本号；版本号相同，再把登记的附加评分条件作为独立口径展示。')
        else:
            notes.append('本组命中已登记的家族规则；评分、框架或条件仍分别保留。')
    if 'known_qualifiers' in rules:
        notes.append('可识别的末尾条件（如工具使用或 Pass@k）用于区分口径，不作为家族名称。')
    if rules == {'same_name'}:
        notes.append('家族名称相同，但来源或披露条件不同，并不认为成绩可以直接混算。')
    return notes


def index(names):
    groups = defaultdict(dict)
    for name in names:
        item = descriptor(name)
        if item:
            groups[item["id"]][name] = item
    return groups


def display_name(name: str) -> str:
    return name.rsplit(ROW_MARKER, 1)[0]


def family_key(name: str) -> str:
    spec = descriptor(name)
    return spec['id'] if spec else _benchmark_identity(name)[0]


def archived_scoring_family(name: str) -> str:
    """Existing score versions keep the family identities used at publication."""
    key = _benchmark_identity(name)[0]
    if name == 'FrontierCode (Diamond)' or key == 'frontiercode aa 2.0' or key in _AA_IMPLEMENTATIONS or key == 'swe atlas qna':
        return key
    return family_key(name)


def family_label(name: str) -> str:
    spec = descriptor(name)
    return spec['label'] if spec else display_name(name)