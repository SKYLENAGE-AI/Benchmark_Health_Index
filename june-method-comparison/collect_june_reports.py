"""Collect first-party historical report aggregates independently of BHI outputs.

Run from the project root: PYTHONPATH=. python june-method-comparison/collect_june_reports.py
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import csv
import json
import re
from urllib.parse import quote

import pandas as pd
from web_app.vendor_report_sources import REPORT_SOURCES, qwen_blog_source
from web_app.vendor_reports import _fetch_text, merge_into_matrix, parse_report

CUTOFF = '2026-06-30T23:59:59.999Z'
OUT = Path('june-method-comparison/recollected')
FIXED = {s['id']: s for s in REPORT_SOURCES}
# First-party model cards; fetch only the README at the latest revision before cutoff.
HF = {
    'deepseek_v4_model_card': 'deepseek-ai/DeepSeek-V4-Pro',
    'moonshot_kimi_k2_6_card': 'moonshotai/Kimi-K2.6',
    'minimax_m2_5_model_card': 'MiniMaxAI/MiniMax-M2.5',
    'mistral_small_3_1_model_card': 'mistralai/Mistral-Small-3.1-24B-Instruct-2503',
    'microsoft_phi_4_mini_card': 'microsoft/Phi-4-mini-instruct',
    'nvidia_nemotron_3_nano_card': 'nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16',
    'google_gemma_4_card': 'google/gemma-4-31B-it',
    'glm5': 'zai-org/GLM-5', 'glm51': 'zai-org/GLM-5.1',
    'qwen36_35b': 'Qwen/Qwen3.6-35B-A3B', 'kimi_k2': 'moonshotai/Kimi-K2-Instruct',
    'deepseek_r1': 'deepseek-ai/DeepSeek-R1', 'deepseek_v3_2': 'deepseek-ai/DeepSeek-V3.2',
    'qwen3_32b': 'Qwen/Qwen3-32B', 'qwen3_235b': 'Qwen/Qwen3-235B-A22B',
    'qwen35': 'Qwen/Qwen3.5-397B-A17B', 'minimax_m27': 'MiniMaxAI/MiniMax-M2.7',
}
PAGES = {
    'gpt55': ('OpenAI', 'https://openai.com/index/introducing-gpt-5-5/', '2026-04-23'),
    'gpt54': ('OpenAI', 'https://openai.com/index/introducing-gpt-5-4/', '2026-03-05'),
    'gpt52': ('OpenAI', 'https://openai.com/index/introducing-gpt-5-2/', '2025-12-11'),
    'gpt5': ('OpenAI', 'https://openai.com/index/introducing-gpt-5/', '2025-08-07'),
    'gemini35': ('Google', 'https://deepmind.google/models/model-cards/gemini-3-5-flash/', '2026-05-19'),
    'google_gemini_3_1_pro_card': ('Google', 'https://deepmind.google/models/model-cards/gemini-3-1-pro/', '2026-02-19'),
    'gemini3': ('Google', 'https://deepmind.google/models/model-cards/gemini-3-pro/', '2025-11-18'),
    'gemini25': ('Google', 'https://deepmind.google/models/model-cards/gemini-2-5-pro/', '2025-06-27'),
    'fable5': ('Anthropic', 'https://www.anthropic.com/news/claude-fable-5-mythos-5', '2026-06-09'),
    'opus47': ('Anthropic', 'https://www.anthropic.com/news/claude-opus-4-7', '2026-04-16'),
    'sonnet46': ('Anthropic', 'https://www.anthropic.com/news/claude-sonnet-4-6', '2026-02-17'),
    'opus46': ('Anthropic', 'https://www.anthropic.com/news/claude-opus-4-6', '2026-02-05'),
    'sonnet45': ('Anthropic', 'https://www.anthropic.com/news/claude-sonnet-4-5', '2025-09-29'),
    'meta_llama_4_instruct_card': ('Meta', FIXED['meta_llama_4_instruct_card']['url'], '2025-04-05'),
}
HF_ORGS = {'deepseek-ai':'DeepSeek','moonshotai':'Moonshot','MiniMaxAI':'MiniMax','mistralai':'Mistral',
           'microsoft':'Microsoft','nvidia':'NVIDIA','google':'Google','zai-org':'Zhipu','Qwen':'Alibaba'}
# Exclude operational risk-domain metrics; ordinary benchmark aggregate records only.
RISK = re.compile(r'cyber|cbrn|bioweap|biosecurity|exploit|cwe|capture.the.flag|secbEnch|gene.?bench|lab.?bench|terminal.bench.science|dangerous.capabilit', re.I)
COMPOSITE = re.compile(r'^average\b|^overall\b|^composite\b|^mean\b|^total\b|intelligence index|coding agent index|^\s*rank\s*$', re.I)


def historic_card(source, repo):
    history = 'https://huggingface.co/api/models/' + quote(repo, safe='/') + '/commits/main'
    commits = json.loads(_fetch_text(history, 12))
    eligible = [c for c in commits if isinstance(c, dict) and str(c.get('date', ''))[:10] <= CUTOFF[:10]
                and str(c.get('date', ''))[:10] >= '2025-01-01' and re.fullmatch(r'[0-9a-f]{40}', c.get('id', ''))]
    if not eligible:
        raise ValueError('No eligible immutable commit exposed by the repository history')
    rev = max(eligible, key=lambda c: c['date'])
    source.update(url='https://huggingface.co/' + quote(repo, safe='/') + '/raw/' + rev['id'] + '/README.md')
    return {'historical_revision': rev['id'], 'source_as_of': rev['date'], 'revision_history': history}


def collect(item):
    kind, key, spec = item
    manifest = {'id': key, 'kind': kind, 'status': 'unavailable'}
    obs = []
    try:
        if kind == 'immutable_card':
            org = spec.split('/')[0]
            source = dict(FIXED.get(key, {'dynamic': True, 'id': key, 'vendor': HF_ORGS[org], 'format': 'markdown'}))
            manifest.update(historic_card(source, spec))
        elif kind == 'dated_page':
            vendor, url, published = spec
            source = dict(FIXED.get(key, {'dynamic': True, 'id': key, 'vendor': vendor}), url=url)
            manifest['publication_date'] = published
        else:
            source = qwen_blog_source('qwen3.6', 'Qwen3.6-Plus', '2026-04-02')
            manifest['publication_date'] = '2026-04-02'
        manifest.update(url=source['url'], publisher=source['vendor'])
        payload = _fetch_text(source.get('fetch_url', source['url']), 12)
        manifest['payload_sha256'] = sha256(payload.encode()).hexdigest()
        cell_keys = set()
        for r in parse_report(payload, source):
            d = r.get('release_date') or ''
            if d and not '2025-01-01' <= d[:10] <= CUTOFF[:10]:
                continue
            if RISK.search(r['raw_benchmark']) or COMPOSITE.search(r['raw_benchmark']) or ' vs. ' in r['raw_model']:
                continue
            k = r['model'], r['raw_benchmark'], r['condition'], r['score'], r['locator']
            if k in cell_keys:
                continue
            cell_keys.add(k)
            # Existing parser dates are annotations, not a verified historical roster.
            obs.append(dict(r, release_date='', source_revision=manifest.get('historical_revision'),
                            historical_source=kind == 'immutable_card'))
        manifest.update(status='collected' if obs else 'no_supported_aggregate', observations=len(obs))
    except (ValueError, OSError, LookupError, EOFError) as e:
        manifest['error'] = f'{type(e).__name__}: {e}'
    return manifest, obs


def main():
    OUT.mkdir(exist_ok=True)
    todo = [('immutable_card', k, v) for k,v in HF.items()] + [('dated_page', k, v) for k,v in PAGES.items()] + [('dated_page_unpinned', 'qwen36_blog', None)]
    with ThreadPoolExecutor(max_workers=9) as pool:
        collected = list(pool.map(collect, todo))
    manifest = [m for m, _ in collected]
    (OUT/'sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    locked = [r for _, observations in collected for r in observations if r['historical_source']]
    everything = [r for _, observations in collected for r in observations]
    for label, obs in [('pinned-only', locked), ('dated-pages-added', everything)]:
        pd.DataFrame(obs).to_csv(OUT/f'{label}-observations.csv', index=False)
        base = pd.DataFrame({'Benchmark':['Vendor','Release Date'], 'GitHub':['','']})
        matrix, info = merge_into_matrix(base, obs, strict_protocols=True, protocol_index={})
        matrix.to_csv(OUT/f'{label}-matrix.csv', index=False)
        print(label, len(obs), info['observed_cells'], info['benchmark_rows'], matrix.columns.get_loc('GitHub')-1)
    print([(m['id'], m['status'],m.get('observations')) for m in manifest])


if __name__ == '__main__':
    main()
