"""Public specialist aggregate results from SkyEval and CompassAcademic."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import re
from urllib.parse import urlencode

from .official_independent_orgs import board, score
from .vendor_reports import _fetch_text

SKY_API = 'https://skyeval.com/api/v1/sla/nlr/leaderboard'
SKY_PAGE = 'https://skyeval.com/sla/leaderboard?'
SKY_SPECS = {
    'BeyondHLEExpert': ('BeyondHLE-Expert', '20260803', 100, '闭卷无工具正确率', '跨学科专家题，衡量无工具情况下的专业知识与推理能力。', 1024, 'questions'),
    'CCOCRV2': ('CC-OCR V2', '20260508', 100, '总体得分', '多语言文字识别、信息定位和抽取、视觉问答与文档解析。', 7093, 'items'),
    'Complex_Instruction': ('复杂指令遵循', '20260417', 100, '总体得分', '考查模型能否同时遵守多项要求，涉及文本处理、生成、逻辑推理及问答。', 202, 'questions'),
    'Plaw': ('法律实务', '20260423', 100, '总体得分', '评估法律实务中的用户意图理解、案例分析和文书生成。', 850, 'questions'),
    'HalluFact': ('HalluFact', '20260417', 100, '总体得分', '评估模型在通用和行业问答等任务中的事实准确性。', 400, 'items'),
    'Gaokao2026': ('2026 年新高考 I 卷', '20260616', 450, '语文、数学和英语总分', '用新高考 I 卷的语文、数学和英语评估模型答题，2026 年版原榜单分数按公开的 450 分上限换算。', None, None),
    'CurlingArena': ('CurlingArena', '20260905', 100, '总体得分', '以冰壶残局评估模型的物理推理和行动规划。', 30, 'scenarios'),
}
SKY_INDEX_DATA = SKY_API + '/LLM_BOARD_V2'
SKY_INDEX_COMPOSITION = SKY_API + '/LLM_BOARD/index-composition'
SKY_INDEX_PAGE = 'https://skyeval.com/sla/leaderboardNew'
# Approved independent score fields in the publisher's V2 record schema.
SKY_COMPONENTS = {
    'SPEC2REPO': ('Spec2Repo', 'BENCHMARK', 'CODING', 50, '任务通过率', '根据规格说明从零实现完整软件库。'),
    'TERMINAL': ('Terminal Bench S', 'BENCHMARK', 'CODING', 50, '官方单项得分', '中文终端中的任务执行和工程交付。'),
    'VLM': ('VLMBench', 'BENCHMARK', 'REASONING', 200, '官方单项得分', '视觉认知、图文推理与应用。'),
    'BEYOND_HLE': ('BeyondHLE', 'BENCHMARK', 'GENERAL', 200, '官方单项得分', '前沿专业知识推理；不是 BeyondHLE-Expert。'),
    'WORK_EVAL_HARD': ('WorkEval', 'HARD', 'AGENTIC', 58, 'Hard 子集得分', '在真实职业场景中完成和交付任务；不同运行框架分别计分。'),
}
SKY_WORK_HARNESSES = ('ClaudeCode', 'Codex', 'Gemini', 'DSH', 'Qoder')
COMPASS_PAGE = 'https://rank.opencompass.org.cn/home'
COMPASS_DATA = 'https://cdn.opencompass.org.cn/assets/research-rank/research-data.REALTIME.20260309.json'
COMPASS_SPECS = {
    'HLE': ("Humanity's Last Exam", '学术榜 HLE 成绩'),
    'AIME2025': ('AIME 2025', '学术榜成绩；重复 32 次'),
    'MMLU-Pro': ('MMLU-Pro', '学术榜 MMLU-Pro 成绩'),
    'LiveCodeBenchV6': ('LiveCodeBench (v6)', '学术榜成绩；重复 6 次'),
    'GPQA-Diamond': ('GPQA Diamond', '学术榜成绩；重复 4 次'),
    'IFEval': ('IFEval', '学术榜 IFEval 成绩'),
}


def _sky_payload(text):
    data = json.loads(text)
    if not isinstance(data, dict) or data.get('success') is not True or 'data' not in data:
        raise ValueError('unexpected SkyEval public feed response')
    return data['data']


def sky_board(key, observations=(), error=None):
    name, release, maximum, metric, intro, count, unit = SKY_SPECS[key]
    url = SKY_API + '/' + key
    display = SKY_PAGE + urlencode({'name': key})
    result = board('skyeval_' + key.lower(), '晓天衡宇 SkyEval', f'{name} (SkyEval; {release})',
                   display, url, metric, list(observations))
    metadata = {'description': intro, 'source_url': url + '/base'}
    if count:
        metadata['task_count'] = dict(value=count, unit=unit, scope=f'SkyEval {release} 榜单定义的评测集', source_url=url + '/base')
    result.update(release=release, benchmark_metadata=metadata, error=error or result['error'])
    return result


def parse_sky(key, text):
    data = _sky_payload(text)
    if not isinstance(data, dict) or not isinstance(data.get('总体'), list):
        raise ValueError('SkyEval did not publish an overall score list')
    obs = []
    _, release, maximum, metric, *_ = SKY_SPECS[key]
    for item in data['总体']:
        if not isinstance(item, dict) or not isinstance(item.get('model'), str) or not item['model'].strip():
            continue
        value = score(item.get('score'), maximum)
        if value is None or score(item.get('maxScore'), maximum) != maximum or item.get('modelId') is None:
            continue
        name = item['model'].strip()
        # Mixed tool/provider/fallback modes are not competing standalone
        # model IDs. Only ordinary names and recognized effort labels enter.
        if '(' in name and not re.search(r'\((?:max|xhigh|high|medium|low|minimal|thinking)\)$', name, re.I):
            continue
        obs.append(dict(model=name, raw_model=name, vendor=item.get('corp'),
                        score=value / maximum * 100, published_value=item['score'],
                        locator=f'总体; modelId={item["modelId"]}; score (maxScore={maximum})',
                        protocol=f'SkyEval official {key}; release {release}; {metric}'))
    return sky_board(key, obs)


def parse_sky_index(text):
    payload = _sky_payload(text)
    if not isinstance(payload, dict) or not isinstance(payload.get('models'), list):
        raise ValueError('unexpected SkyEval Index V2 model schema')
    grouped = {}
    for i, model in enumerate(payload['models']):
        if not isinstance(model, dict) or not isinstance(model.get('modelName'), str) or not model['modelName'].strip():
            continue
        name = model['modelName'].strip()
        if '(' in name and not re.search(r'\((?:max|xhigh|high|medium|low|minimal|thinking)\)$', name, re.I):
            continue
        records = model.get('records')
        if not isinstance(records, list):
            continue
        for j, record in enumerate(records):
            if not isinstance(record, dict) or record.get('evalStatus') != '已完成':
                continue
            code = record.get('scopeCode')
            if code not in SKY_COMPONENTS:
                continue  # No composite scores or unverified scales.
            label, category, direction, count, metric, _ = SKY_COMPONENTS[code]
            if (record.get('benchmarkSet'), record.get('scopeCategory'), record.get('directionCode')) != (label, category, direction):
                continue
            harness = record.get('harness') or ''
            if harness not in (SKY_WORK_HARNESSES if code == 'WORK_EVAL_HARD' else ('',)):
                continue
            value = score(record.get('score'), 100)
            total, valid, passed = (record.get(k) for k in ('totalCaseCount', 'validCaseCount', 'passCaseCount'))
            if value is None or (total is not None and total != count):
                continue
            if code == 'SPEC2REPO' and ((valid is not None and valid != count) or
                                       (passed is not None and (type(passed) is not int or not 0 <= passed <= count or abs(passed * 100 / count - value) > .011))):
                continue
            grouped.setdefault((code, harness), []).append(dict(
                model=name, raw_model=name, vendor=model.get('corp'), score=value, published_value=record['score'],
                locator=f'/data/models/{i}/records/{j}/score; scopeCode={code}; modelName={name}',
                protocol=f'SkyEval Index 1.0 V2; {label}; {metric}' + (f'; {harness}' if harness else ''),
                source_metadata={'status': record['evalStatus'], 'total_cases': total, 'valid_cases': valid,
                                 'passed_cases': passed, 'harness': harness or None}))
    output = []
    for code, (label, _, _, count, metric, intro) in SKY_COMPONENTS.items():
        for harness in SKY_WORK_HARNESSES if code == 'WORK_EVAL_HARD' else ('',):
            suffix = f'; Hard; {harness}' if harness else ''
            result = board(f'skyeval_index_{code.lower()}' + (f'_{harness.lower()}' if harness else ''),
                           '晓天衡宇 SkyEval', f'{label} (SkyEval; Index 1.0{suffix})', SKY_INDEX_PAGE,
                           SKY_INDEX_DATA, metric, grouped.get((code, harness), []))
            result.update(release='Index 1.0', benchmark_metadata={'description': intro,
                          'source_url': SKY_INDEX_COMPOSITION, 'task_count': dict(value=count, unit='tasks',
                          scope='官方分项记录对应的完整评测集，不代表每个模型的有效题数。', source_url=SKY_INDEX_DATA)})
            if not result['scores']:
                result.update(status='no_scores', error='未找到口径一致的已完成模型成绩。')
            output.append(result)
    return output


def sky_discovery(catalog, composition, score_boards):
    """Make each unhandled item visible, without promoting unknown scores."""
    output = []
    for key, info in catalog.items():
        if key in SKY_SPECS:
            continue
        output.append(dict(id=f'skyeval_catalog_{info["id"]}', name='晓天衡宇 SkyEval · 榜单目录',
                           display_label=info.get('displayName') or key, status='metadata_only', scores=[],
                           url=SKY_PAGE + urlencode({'name': key}), release=info.get('latestDs'),
                           details='综合榜不直接参与 BHI。' if key == 'LLM_BOARD' else '已发现榜单；尚未核实适用的评分规则，未导入成绩。'))
    handled = {spec[0] for spec in SKY_COMPONENTS.values()}
    for item in composition.get('benchmarks', []) if isinstance(composition, dict) else []:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str) or item['name'] in handled:
            continue
        name = item['name']
        output.append(dict(id='skyeval_component_' + re.sub(r'[^a-z0-9]+', '_', name.casefold()).strip('_'),
                           name='晓天衡宇 SkyEval · 指数分项', display_label=name, status='metadata_only', scores=[],
                           url=SKY_INDEX_PAGE, data_url=SKY_INDEX_COMPOSITION,
                           details='源分数含负值，尚未核实可用于现有 BHI 的分数量纲。' if name == 'HalluBench' else
                                   '已在指数成分中发现；独立评分口径待核实，不导入成绩。'))
    output.append(dict(id='skyeval_catalog', name='晓天衡宇 SkyEval · 公开目录', status='metadata_only', scores=[],
                       url='https://skyeval.com/sla/home', data_url=SKY_API,
                       details=f'公开目录检查 {len(catalog)} 个榜单；V2 分项读取 {sum(bool(row["scores"]) for row in score_boards)} 个评分口径。'))
    return output


def parse_compass(text):
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get('OverallTable'), list):
        raise ValueError('unexpected CompassAcademic table schema')
    results = []
    for field, (label, recipe) in COMPASS_SPECS.items():
        observations = []
        for item in data['OverallTable']:
            if not isinstance(item, dict) or item.get('chat_or_base') != 'Chat':
                continue
            value = score(item.get(field), 100)
            name = item.get('model')
            if value is None or not isinstance(name, str) or not name.strip():
                continue
            if '(' in name and not re.search(r'\((?:max|xhigh|high|medium|low|minimal|thinking)\)$', name, re.I):
                continue
            try:
                release = date.fromisoformat('-'.join((part.zfill(2) for part in str(item.get('time', '')).split('/')))).isoformat()
            except ValueError:
                release = None
            observations.append(dict(model=name.strip(), score=value, published_value=item[field], vendor=item.get('org'), release_date=release,
                locator=f'OverallTable key={item.get("key")}; {field}',
                protocol=f'CompassAcademic release 2026-03-09; Chat only; {recipe}; published percent score'))
        key = 'opencompass_' + re.sub(r'[^a-z0-9]+', '_', field.lower())
        results.append(dict(board(key, '司南 OpenCompass', f'{label} (CompassAcademic; 2026-03-09)',
                                  COMPASS_PAGE, COMPASS_DATA, recipe, observations), release='2026-03-09',
                            details='固定公开研究快照，单列各数据集成绩，不采综合平均分。',
                            benchmark_metadata={'description': f'司南 OpenCompass 学术榜的 {label} 单项成绩。固定 2026-03-09 研究快照，保留其运行口径（{recipe}），不采用综合平均分。',
                                                'source_url': COMPASS_DATA}))
    return results


def fetch_china_eval(timeout=7):
    def compass():
        try:
            return parse_compass(_fetch_text(COMPASS_DATA, timeout))
        except (OSError, ValueError, TypeError) as exc:
            return [dict(b, error=str(exc)) for b in parse_compass('{"OverallTable":[]}')]

    def fetch_sky():
        try:
            catalog = _sky_payload(_fetch_text(SKY_API, timeout))
            if not isinstance(catalog, list):
                raise ValueError('unexpected SkyEval catalog')
            catalog = {d['name']: d for row in catalog if isinstance(row, dict)
                       and isinstance(d := row.get('leaderboardBaseVO'), dict)
                       and isinstance(d.get('name'), str) and type(d.get('id')) is int}
        except (OSError, ValueError, TypeError) as exc:
            catalog = {}
            catalog_error = str(exc)
        else:
            catalog_error = None

        def fetch_one(key):
            if catalog.get(key, {}).get('latestDs') != SKY_SPECS[key][1]:
                if catalog_error:
                    return sky_board(key, error=catalog_error)
                return sky_board(key, error='The public leaderboard release changed or disappeared; review before importing scores')
            try:
                return parse_sky(key, _fetch_text(SKY_API + '/' + key, timeout))
            except (OSError, ValueError, TypeError) as exc:
                return sky_board(key, error=str(exc))

        with ThreadPoolExecutor(max_workers=7) as pool:
            results = list(pool.map(fetch_one, SKY_SPECS))
        try:
            components = parse_sky_index(_fetch_text(SKY_INDEX_DATA, timeout))
        except (OSError, ValueError, TypeError) as exc:
            components = [dict(row, status='offline', error=str(exc)) for row in
                          parse_sky_index('{"success":true,"data":{"models":[]}}')]
        try:
            composition = _sky_payload(_fetch_text(SKY_INDEX_COMPOSITION, timeout))
        except (OSError, ValueError, TypeError):
            composition = {}
        discoveries = sky_discovery(catalog, composition, components)
        if catalog_error:
            discoveries[-1].update(status='offline', error=catalog_error, details='榜单目录读取失败。')
        return results + components + discoveries

    with ThreadPoolExecutor(max_workers=2) as pool:
        domestic = pool.submit(fetch_sky)
        compass_results = pool.submit(compass)
        return domestic.result() + compass_results.result()
