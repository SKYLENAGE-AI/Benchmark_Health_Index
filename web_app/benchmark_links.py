"""Resolve a benchmark's own public project, leaderboard or paper link."""
import re
from urllib.parse import urlsplit

from . import catalog
from .vendor_reports import _benchmark_identity

_PROJECTS = {
    'ProgramBench': 'https://programbench.com/',
    'GeneBench Pro': 'https://openai.com/index/introducing-genebench-pro/',
    "Harvey's Legal Agent Benchmark": 'https://www.harvey.ai/blog/introducing-harveys-legal-agent-benchmark',
    'Harvey-LAB-AA': 'https://artificialanalysis.ai/evaluations/harvey-lab-aa',
    "Agents' Last Exam": 'https://agents-last-exam.org/',
    'Terminal-Bench 3.0': 'https://www.tbench.ai/benchmarks/terminal-bench-3',
    'Terminal-Bench 4.0': 'https://www.tbench.ai/benchmarks/terminal-bench-4',
    'MiniF2F': 'https://github.com/openai/miniF2F',
    'GPQA Main': 'https://github.com/Idavidrein/gpqa',
    'MRCR v2': 'https://github.com/google-deepmind/eval_hub/tree/master/eval_hub/mrcr_v2',
    'OpenAI MRCR v2': 'https://huggingface.co/datasets/openai/mrcr',
    'NL2Repo-Bench': 'https://github.com/multimodal-art-projection/NL2RepoBench',
    'MathArena Apex': 'https://matharena.ai/apex',
    'Beyond AIME': 'https://huggingface.co/datasets/ByteDance-Seed/BeyondAIME',
    'EMMA': 'https://github.com/EMMA-Bench/EMMA',
    'FinSearchComp-T3': 'https://arxiv.org/abs/2509.13160',
    'OCRBench_v2_EN': 'https://arxiv.org/abs/2501.00321',
    'AIME 2024 I': 'https://huggingface.co/datasets/MathArena/aime_2024_I',
    'AIME 2024 II': 'https://huggingface.co/datasets/MathArena/aime_2024_II',
    'Terminal-Bench 4.1': 'https://www.tbench.ai/benchmarks',
    'Terminal-Bench-Science 0.1': 'https://www.terminal-bench-science.ai/',
    'Scale AI MultiChallenge': 'https://labs.scale.com/leaderboard/multichallenge',
    'Scale AI Multi Challenge': 'https://labs.scale.com/leaderboard/multichallenge',
    'MultiChallenge': 'https://labs.scale.com/leaderboard/multichallenge',
    'SpreadsheetBench 2': 'https://spreadsheetbench.github.io/',
    'PostTrainBench': 'https://posttrainbench.com/',
    'PostTrainBench Lite': 'https://posttrainbench.com/',
    'HLE-Diamond': 'https://labs.scale.com/leaderboard/hle-diamond',
    'HLE-Full': 'https://lastexam.ai/',
    'MedXpertQA': 'https://medxpertqa.github.io/',
    'MedXpertQA MM': 'https://medxpertqa.github.io/',
    'MLS-Bench-Lite': 'https://arxiv.org/abs/2605.08678',
    'BBEH': 'https://aclanthology.org/2025.acl-long.1285/',
    'BigBench Extra Hard': 'https://aclanthology.org/2025.acl-long.1285/',
    'FACTS Parametric': 'https://deepmind.google/blog/facts-benchmark-suite-systematically-evaluating-the-factuality-of-large-language-models/',
    'Legal Research Bench': 'https://www.vals.ai/benchmarks/legal_research',
    'WorldVQA': 'https://www.kimi.ai/blog/worldvqa',
    'WorldVQA ForceAnswer': 'https://www.kimi.ai/blog/worldvqa',
    'MultiLoKo': 'https://direct.mit.edu/coli/article/doi/10.1162/COLI.a.643/139040/',
    'JobBench': 'https://arxiv.org/abs/2605.26329',
    'BenchCAD': 'https://benchcad.com/',
    'BenchCAD 2.1 Core': 'https://benchcad.com/',
    'Big Finance Bench': 'https://bigfinancebench.com/',
    'SWE-sweep': 'https://swesweep.com/',
    'AutomationBench': 'https://zapier.com/blog/introducing-automationbench/',
    'CritPt': 'https://critpt.com/',
    'GDP.pdf': 'https://surgehq.ai/benchmarks/gdp-pdf',
    'SWE-Marathon': 'https://www.swe-marathon.org/',
    'Remote Labor Index (RLI)': 'https://labs.scale.com/leaderboard/rli',
    'Code Arena (WebDev)': 'https://arena.ai/leaderboard/code',
    'LMArena': 'https://arena.ai/leaderboard/text',
    'Vision Arena': 'https://arena.ai/leaderboard/vision',
    'Search Arena': 'https://arena.ai/leaderboard/search',
    'SWE-bench Verified': 'https://www.swebench.com/verified.html',
    'SWE-rebench': 'https://swe-rebench.com/',
    'ARC-AGI-3': 'https://arcprize.org/leaderboard',
    'LiveCodeBench': 'https://livecodebench.github.io/leaderboard.html',
    'OSWorld-Verified': 'https://osworld-v1.xlang.ai/',
    'WebArena': 'https://webarena.dev/leaderboard',
    'HELM Capabilities': 'https://crfm.stanford.edu/helm/capabilities/latest/',
    'EvalPlus': 'https://evalplus.github.io/leaderboard.html',
    'HumanEval+': 'https://evalplus.github.io/leaderboard.html',
    'MATH': 'https://github.com/hendrycks/math',
    'BigCodeBench': 'https://bigcode-bench.github.io/',
    'OmniDocBench': 'https://github.com/opendatalab/OmniDocBench',
    'FrontierCode': 'https://cognition.com/frontiercode',
    'DeepSWE': 'https://deepswe.datacurve.ai/',
    'GPQA': 'https://arxiv.org/abs/2311.12022',
    'GPQA Diamond': 'https://arxiv.org/abs/2311.12022',
    'MMLU': 'https://arxiv.org/abs/2009.03300',
    'MMLU-Pro': 'https://arxiv.org/abs/2406.01574',
    'IFEval': 'https://arxiv.org/abs/2311.07911',
    'HumanEval': 'https://arxiv.org/abs/2107.03374',
    'GSM8K': 'https://arxiv.org/abs/2110.14168',
    'SWE-bench': 'https://arxiv.org/abs/2310.06770',
    'LiveBench': 'https://arxiv.org/abs/2406.19314',
    'LongBench v2': 'https://longbench2.github.io/',
    'MathVista': 'https://mathvista.github.io/',
    'MMMU': 'https://mmmu-benchmark.github.io/',
    'MMMU-Pro': 'https://mmmu-benchmark.github.io/',
    'Humanity\'s Last Exam': 'https://lastexam.ai/',
    'SimpleQA': 'https://arxiv.org/abs/2411.04368',
    'OSWorld': 'https://arxiv.org/abs/2404.07972',
    'BBH': 'https://arxiv.org/abs/2210.09261',
    'HellaSwag': 'https://arxiv.org/abs/1905.07830',
    'WinoGrande': 'https://arxiv.org/abs/1907.10641',
    'TriviaQA': 'https://arxiv.org/abs/1705.03551',
    'DROP': 'https://arxiv.org/abs/1903.00161',
    'Seal-0': 'https://huggingface.co/datasets/vtllms/sealqa',
    'SkillsBench': 'https://www.skillsbench.ai/',
    'ResearchRubrics': 'https://labs.scale.com/papers/researchrubrics',
    'MCPMark': 'https://mcpmark.ai/',
    'MCP-Mark': 'https://mcpmark.ai/',
    'MATH-Vision': 'https://github.com/mathllm/MATH-V',
    'MathVision': 'https://github.com/mathllm/MATH-V',
    'C-SimpleQA': 'https://huggingface.co/datasets/OpenStellarTeam/Chinese-SimpleQA',
    'Chinese-SimpleQA': 'https://huggingface.co/datasets/OpenStellarTeam/Chinese-SimpleQA',
    'ERQA': 'https://github.com/embodiedreasoning/ERQA',
    'ScreenSpot-Pro': 'https://dl.acm.org/doi/10.1145/3746027.3755688',
    'FACTS Grounding': 'https://deepmind.google/blog/facts-grounding-a-new-benchmark-for-evaluating-the-factuality-of-large-language-models/',
    'SimpleVQA': 'https://ieeexplore.ieee.org/abstract/document/11445806',
    'VideoSimpleQA': 'https://doi.org/10.1609/aaai.v40i4.37249',
    'LogicVista': 'https://arxiv.org/abs/2407.04973',
    'WritingBench': 'https://arxiv.org/abs/2503.05244',
    'VLMsAreBlind': 'https://vlmsareblind.github.io/',
    'Global PIQA': 'https://zenodo.org/records/17476996',
    'MaXIFE': 'https://arxiv.org/abs/2506.01776',
    'MathVerse': 'https://mathverse-cuhk.github.io/',
    'MMStar': 'https://mmstar-benchmark.github.io/',
    'MUIRBench': 'https://muirbench.github.io/',
    'MMVU': 'https://mmvu-benchmark.github.io/',
    'OVOBench': 'https://github.com/JoeLeelyf/OVO-Bench',
    'AGIEval': 'https://github.com/ruixiangcui/AGIEval',
    'MGSM': 'https://arxiv.org/abs/2210.03057',
    'Video-MME': 'https://video-mme.github.io/',
    'TOMATO': 'https://github.com/yale-nlp/TOMATO',
    'FRAMES': 'https://huggingface.co/datasets/google/frames-benchmark',
    'PIQA': 'https://arxiv.org/abs/1911.11641',
    'MBPP': 'https://arxiv.org/abs/2108.07732',
    'MBPP+': 'https://evalplus.github.io/leaderboard.html',
    'MMLU-Redux': 'https://github.com/aryopg/mmlu-redux',
    'CMMLU': 'https://github.com/haonan-li/CMMLU',
    'ChartQA': 'https://github.com/vis-nlp/ChartQA',
    'EgoSchema': 'https://egoschema.github.io/',
    'MMBench-en v1.1': 'https://mmbench.opencompass.org.cn/',
    'MMLongBench-128K': 'https://arxiv.org/abs/2505.10610',
    'Hallusion Bench': 'https://github.com/tianyi-lab/HallusionBench',
    'MultiPL-E': 'https://github.com/nuprl/MultiPL-E',
    'BLINK': 'https://zeyofu.github.io/blink/',
    'MLVU': 'https://github.com/JUNJIE99/MLVU',
    'CRUX-I': 'https://crux-eval.github.io/',
    'CRUX-O': 'https://crux-eval.github.io/',
    'C-Eval': 'https://github.com/hkust-nlp/ceval',
    'ARC Challenge': 'https://arxiv.org/abs/1803.05457',
    'LOFT': 'https://github.com/google-deepmind/loft',
    'TVBench': 'https://arxiv.org/abs/2410.07752',
    'RealWorldQA': 'https://huggingface.co/datasets/xai-org/RealworldQA',
    'MMMLU': 'https://huggingface.co/datasets/openai/MMMLU',
    'GDPval-AA Elo(no limited)': 'https://artificialanalysis.ai/evaluations/gdpval-aa',
    'WideSearch': 'https://github.com/ByteDance-Seed/WideSearch',
    'MATH-500': 'https://huggingface.co/datasets/HuggingFaceH4/MATH-500',
    'RoboDojo Sim': 'https://robodojo-benchmark.com/',
    'τ³-Banking': 'https://github.com/sierra-research/tau2-bench',
    'CursorBench 4.0': 'https://cursor.com/cursorbench',
    'CursorBench 4.1': 'https://cursor.com/cursorbench',
    'Blueprint-Bench 2': 'https://andonlabs.com/evals/blueprint-bench-2',
    'Toolathlon Verified': 'https://github.com/hkust-nlp/toolathlon',
    'Real-world tool use Toolathlon Verified': 'https://github.com/hkust-nlp/toolathlon',
    'SaaS-Bench': 'https://github.com/UniPat-AI/SaaS-Bench',
    'FrontierSWE 2': 'https://www.frontierswe.com/blog/v2',
    'FrontierSWE': 'https://www.frontierswe.com/blog/v1',
    'AutomationBench-AA': 'https://artificialanalysis.ai/evaluations/automationbench-aa',
    'QwenClawBench': 'https://github.com/SKYLENAGE-AI/QwenClawBench',
    'AndroidBench': 'https://developer.android.com/bench',
    'SysBench': 'https://arxiv.org/abs/2408.10943',
    'PaperBench': 'https://github.com/openai/frontier-evals/tree/main/project/paperbench',
    'ScreenQA': 'https://aclanthology.org/2025.naacl-long.477/',
    'Vibe Code Bench': 'https://doi.org/10.1145/3786335.3813180',
    'RSI Index': 'https://vals-ai.com/content/recursive-self-improvement-ai',
    'Terminal-Bench 2.0': 'https://www.tbench.ai/news/announcement-2-0',
    'DeepSWE 1.1': 'https://deepswe.datacurve.ai/',
    'FrontierCode 1.1': 'https://cognition.com/blog/frontier-code-1.1',
    'FrontierCode 2.0': 'https://cognition.com/frontiercode',
    'MMVP': 'https://tsb0601.github.io/mmvp_blog/',
    'InfoVQA': 'https://www.docvqa.org/datasets/infographicvqa',
    'MVBench': 'https://github.com/OpenGVLab/Ask-Anything/tree/main/video_chat2',
    'FSC-147': 'https://github.com/cvlab-stonybrook/LearningToCountEverything',
    'DA-2K': 'https://github.com/DepthAnything/Depth-Anything-V2',
    'SVAMP': 'https://github.com/arkilpatel/SVAMP',
    'ASDiv': 'https://github.com/chaochun/nlu-asdiv-dataset',
    'MATHQA': 'https://math-qa.github.io/math-QA/',
    'ARC-Easy': 'https://arxiv.org/abs/1803.05457',
    'FActScore': 'https://github.com/shmsw25/FActScore',
    'TempCompass': 'https://github.com/llyx97/TempCompass',
    'AndroidWorld': 'https://github.com/google-research/android_world',
    'PHYBench': 'https://www.phybench.cn/',
    'WebLINX': 'https://mcgill-nlp.github.io/weblinx/',
    'SWE-smith': 'https://swesmith.com/',
    'LegalBench': 'https://github.com/HazyResearch/legalbench',
    'LingoQA': 'https://github.com/wayveai/LingoQA',
    'JudgeBench': 'https://github.com/ScalerLab/JudgeBench',
    'MCP-Universe': 'https://github.com/SalesforceAIResearch/MCP-Universe',
    'DSBench': 'https://github.com/LiqiangJing/DSBench',
    'RepoBench': 'https://github.com/Leolty/repobench',
    'AlpacaEval': 'https://tatsu-lab.github.io/alpaca_eval/',
    'AlpacaEval2.0': 'https://tatsu-lab.github.io/alpaca_eval/',
    'C3': 'https://github.com/nlpdata/c3',
    'AlignmentBench': 'https://github.com/THUDM/AlignBench',
    'BixBench': 'https://www.futurehouse.org/research/bixbench',
    'CLUEWSC': 'https://github.com/CLUEbenchmark/CLUE',
    'BFCL-v3': 'https://gorilla.cs.berkeley.edu/leaderboard.html',
    'INCLUDE': 'https://arxiv.org/abs/2411.19799',
    'MMLU-ProX': 'https://mmluprox.github.io/',
    'WMT24++': 'https://arxiv.org/abs/2502.12404',
    'OCRBench': 'https://github.com/Yuliang-Liu/MultimodalOCR',
    'OCRBench_v2_CN': 'https://arxiv.org/abs/2501.00321',
    'IMO-AnswerBench': 'https://arxiv.org/abs/2511.01846',
    'Social IQA': 'https://arxiv.org/abs/1904.09728',
    'BoolQ': 'https://arxiv.org/abs/1905.10044',
    'OpenBookQA': 'https://github.com/allenai/OpenBookQA',
    'Apex': 'https://matharena.ai/apex',
    'Apex Shortlist': 'https://matharena.ai/apex',
    'ZeroBench-main': 'https://zerobench.github.io/',
    'ZeroBench': 'https://zerobench.github.io/',
    'TyDiQA': 'https://github.com/google-research-datasets/tydiqa',
    'WeMath': 'https://we-math.github.io/',
    'ZebraLogic': 'https://huggingface.co/spaces/allenai/ZebraLogic',
    'PerceptionBench': 'https://arxiv.org/abs/2607.24957',
    'BigBench Hard': 'https://github.com/suzgunmirac/BIG-Bench-Hard',
    'Chartography': 'https://surgehq.ai/benchmarks/chartography',
    'WANDR': 'https://arxiv.org/abs/2608.14747',
    'TruthfulQA': 'https://github.com/sylinrl/TruthfulQA',
    'Vibe-Eval': 'https://github.com/reka-ai/reka-vibe-eval',
    'ODInW13': 'https://arxiv.org/abs/2112.03857',
    'RiemannBench': 'https://arxiv.org/abs/2604.06802',
    'RefCOCO': 'https://github.com/lichengunc/refer',
    'CharXiv': 'https://charxiv.github.io/',
    'CountBench': 'https://arxiv.org/abs/2302.12066',
    'AI2D': 'https://arxiv.org/abs/1603.07396',
    'V*': 'https://arxiv.org/abs/2312.14135',
    'CMath': 'https://arxiv.org/abs/2306.16636',
    'RefSpatialBench': 'https://huggingface.co/datasets/BAAI/RefSpatial-Bench',
    'RefSpatial-Bench': 'https://huggingface.co/datasets/BAAI/RefSpatial-Bench',
    'MultiIF': 'https://arxiv.org/abs/2410.15553',
    'MRCR 128K': 'https://huggingface.co/datasets/openai/mrcr',
    'Multilingual MMLU': 'https://huggingface.co/datasets/openai/MMMLU',
    'OfficeQA Pro': 'https://github.com/databricks/officeqa',
    'CorpFin v2': 'https://www.vals.ai/benchmarks/corp_fin_v2',
    'Vals Finance Agent v2': 'https://www.vals.ai/benchmarks/fabv2',
    'Finance Agent v2': 'https://www.vals.ai/benchmarks/fabv2',
    'Vals Index v2.2': 'https://www.vals.ai/benchmarks/vals_index',
    'Vals Index v2.3': 'https://www.vals.ai/benchmarks/vals_index',
    'LifeVal': 'https://openai.com/index/lifeval/',
    'MMCU': 'https://github.com/Felixgithub2017/MMCU',
    'AceBench': 'https://arxiv.org/abs/2501.12851',
    'Minerva': 'https://arxiv.org/abs/2206.14858',
    'GraphWalks': 'https://huggingface.co/datasets/openai/graphwalks',
    'RULER': 'https://github.com/NVIDIA/RULER',
    'HMMT Nov. 2025': 'https://matharena.ai/',
    'HMMT Nov 2025': 'https://matharena.ai/',
    'HMMT Feb. 2026': 'https://matharena.ai/',
    'HMMT Feb 2026': 'https://matharena.ai/',
    'HMMT Feb 26': 'https://matharena.ai/',
    'MMBench': 'https://mmbench.opencompass.org.cn/',
    'OmniDocBench1.5': 'https://github.com/opendatalab/OmniDocBench',
    'OmniDocBench1.5 edit distance': 'https://github.com/opendatalab/OmniDocBench',
    'AIME 2024': 'https://matharena.ai/',
    'AIME 2026': 'https://matharena.ai/',
    'LifeSciBench': 'https://openai.com/index/introducing-life-sci-bench/',
    'LABBench 2': 'https://arxiv.org/abs/2604.09554',
    'MKA (Climb WSR)': 'https://artificialanalysis.ai/articles/google-deepmind-multimodal-knowledge-agent',
    'MKA (Climb WSR accuracy)': 'https://artificialanalysis.ai/articles/google-deepmind-multimodal-knowledge-agent',
    'Creative Writing v3': 'https://eqbench.com/creative_writing.html',
    'MMLU-Global': 'https://arxiv.org/abs/2412.03304',
    'NOVA-63': 'https://aclanthology.org/2025.emnlp-main.364/',
}


def _safe_https(value):
    if not isinstance(value, str) or any(c.isspace() for c in value):
        return None
    try:
        parsed = urlsplit(value)
        return value if parsed.scheme == 'https' and parsed.hostname and not parsed.username and not parsed.password else None
    except ValueError:
        return None


def _key(name):
    key, _ = _benchmark_identity(name)
    return re.sub(r'\(\s*(?:no limited|lower-better|0-1)\s*\)', '', key).strip()


_LINKS = {_key(name): url for name, (_, _, url) in catalog.BENCHMARK_REPOS.items()}
_LINKS.update({_key(name): url for name, url in _PROJECTS.items()})
_VERSION_SUFFIX = re.compile(r"\s+(?:v\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)*)$")
_VERSIONED_PROJECTS = {_key(name) for name in ('Harvey-LAB-AA', 'SWE-Marathon', 'AutomationBench', 'OSWorld')}
_VERIFIED_PREFIXES = ('MRCR v2', 'OpenAI MRCR v2', 'BenchCAD', 'FinSearchComp-T3',
                      'GraphWalks', 'FrontierMath', 'RULER', 'WMT24++')


def _link(url):
    host = urlsplit(url).hostname
    kind = 'paper' if host in {'arxiv.org', 'aclanthology.org', 'direct.mit.edu', 'dl.acm.org', 'doi.org', 'ieeexplore.ieee.org'} else 'benchmark'
    return {'url': url, 'kind': kind}


def benchmark_visibility(name):
    """Explicit publisher-internal labels; missing URLs alone prove nothing."""
    label = _key(name)
    if label in {'harvey lab aa', 'harvey lab aa v1.1', 'corpfin v2', 'mka(climb wsr)', 'mka(climb wsr accuracy)',
                 'thu researchmath'}:
        return 'private'
    if label in {'nanogpt', 'kernelgen 1p', 'qwenswebench', 'qwenqoderbench', 'coworkbench',
                 'kimi code bench 2.0', 'qwenreactbench', 'qwenwebbench', 'lifeval'} or re.search(r'(?:^internal\b|\(internal\))', label):
        return 'internal'
    return None


def project_link(name, family=None, board_url=None):
    """Never substitute an invented GitHub slug for a missing source."""
    if family is None:
        from .benchmark_groups import descriptor
        family = descriptor(name)
    family_key = _key((family or {}).get('label') or name)
    key = _key(name)
    direct = _safe_https(_LINKS.get(key) or _LINKS.get(family_key))
    primary = _safe_https((family or {}).get('methodology_url'))
    if url := direct or primary:
        return _link(url)
    unversioned = _VERSION_SUFFIX.sub('', family_key)
    if unversioned in _VERSIONED_PROJECTS and (url := _safe_https(_LINKS.get(unversioned))):
        return _link(url)
    # Parenthetical conditions and suffixes on rolling families still point to
    # the benchmark's homepage; prefer the most specific registered name.
    for candidate in sorted(_LINKS, key=len, reverse=True):
        if family_key.startswith((candidate + '(', candidate + ' v')) or family_key == candidate:
            if url := _safe_https(_LINKS[candidate]):
                return _link(url)
    for label in sorted(_VERIFIED_PREFIXES, key=len, reverse=True):
        prefix = _key(label)
        if family_key.startswith(prefix + ' ') and (url := _safe_https(_LINKS.get(prefix))):
            return _link(url)
    if url := _safe_https(board_url):
        return {'url': url, 'kind': 'benchmark'}
    return None
