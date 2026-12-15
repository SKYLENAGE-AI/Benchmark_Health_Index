"""Six-calendar-month primary-report adoption preview; never publishes live."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import json
import re
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from email.utils import parsedate_to_datetime

import pandas as pd
from bs4 import BeautifulSoup

from scripts.primary_report_impact_preview import run
from web_app.vendor_report_sources import qwen_blog_source
from web_app.vendor_reports import _fetch_text

RSS = 'https://openai.com/news/rss.xml'
MONTH_DATE = re.compile(r'(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, 20\d\d')


def iso(raw):
    try:
        return date.fromisoformat(str(raw)[:10]).isoformat()
    except ValueError:
        return None


def first_party_date(url, rss):
    parts = urlsplit(url)
    if parts.hostname == 'openai.com' and parts.path.rstrip('/') in rss:
        return rss[parts.path.rstrip('/')], RSS, '官方 RSS 中该文章的 pubDate'
    if parts.hostname == 'qwen.ai':
        endpoint = qwen_blog_source(parts.query.removeprefix('id='), '', '')['fetch_url']
        source = json.loads(_fetch_text(endpoint, 8))['data']['extra']['date']
        return iso(source), endpoint, '官方文章的发布日期字段'
    if parts.hostname == 'huggingface.co':
        repo = '/'.join(parts.path.strip('/').split('/')[:2])
        endpoint = 'https://huggingface.co/api/models/' + repo + '/commits/main'
        history = json.loads(_fetch_text(endpoint, 8))
        # Require a dated, public commit actually containing a model card;
        # repo creation is not the report's date. Validate at most eight nearby
        # revisions; unresolved histories are withheld rather than guessed.
        if not isinstance(history, list) or not history or len(history) >= 50:
            return None, endpoint, '无法确认完整卡片历史'
        oldest = sorted(history, key=lambda q: q['date'])
        for rev in oldest[:8]:
            if not re.fullmatch(r'[0-9a-f]{40}', rev.get('id','')):
                continue
            raw = f'https://huggingface.co/{repo}/raw/{rev["id"]}/README.md'
            try:
                body = _fetch_text(raw, 5)
            except (OSError, ValueError):
                continue
            if len(body.strip()) >= 200 and re.search(r'benchmark|performance|evaluation', body, re.I):
                return iso(rev['date']), raw, '可核对的最早含评测说明的版本；按卡片版本日期，非仓库创建日'
        return None, endpoint, '未能核实含评测说明的首批历史版本'
    if parts.hostname == 'raw.githubusercontent.com' and '/llama4/' in parts.path:
        raw = _fetch_text(url, 8)
        if re.search(r'Model Release Date.{0,50}April 5, 2025',raw,re.I):
            return '2025-04-05', url, '官方模型卡明示日期；用于排除窗口外来源'
        return None, url, '未核实历史日期'
    if parts.hostname not in {'openai.com','www.anthropic.com','deepmind.google'}:
        return None, url, '无可用日期提取规则'
    soup = BeautifulSoup(_fetch_text(url, 8),'html.parser')
    text = ' '.join(soup.stripped_strings)
    if parts.hostname == 'deepmind.google':
        match = re.search(r'Published (\d{1,2} [A-Za-z]+ 20\d\d)', text)
        return (datetime.strptime(match[1],'%d %B %Y').date().isoformat() if match else None),url,'模型卡 Published 标注'
    heading = soup.find('h1') or soup.find('title')
    label = heading.get_text(' ',strip=True) if heading else ''
    at = text.find(label)
    # Only the article banner, not related-article or footer dates.
    near = text[max(0,at-90):at+len(label)+170] if at>=0 and label else ''
    matches = set(MONTH_DATE.findall(near))
    if len(matches)==1:
        return datetime.strptime(matches.pop(),'%B %d, %Y').date().isoformat(),url,'发布页标题附近的日期'
    for node in soup.select('meta[property="article:published_time"],meta[property="og:article:published_time"]'):
        if value := iso(node.get('content')):
            return value,url,'官方文章发布时间元数据'
    return None,url,'未确认该正文的原始发布时间'


def recent(origins, snapshot_date):
    end = date.fromisoformat(snapshot_date)
    start = (pd.Timestamp(end)-pd.DateOffset(months=6)).date()
    sources = {r['source_id']:r['source_url'] for r in origins}
    counts = pd.Series([r['source_id'] for r in origins]).value_counts()
    try:
        rss = {urlsplit(n.findtext('link')).path.rstrip('/'):parsedate_to_datetime(n.findtext('pubDate')).date().isoformat()
               for n in ET.fromstring(_fetch_text(RSS,8)).iter('item') if n.findtext('pubDate') and n.findtext('link')}
    except (OSError, ValueError, ET.ParseError):
        rss = {}
    def check(entry):
        key,url = entry
        try:
            stamp,proof,note = first_party_date(url,rss)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            stamp,proof,note = None,url,type(exc).__name__+': '+str(exc)
        disposition = 'unverified' if stamp is None else 'in_window' if start.isoformat() <= stamp <= end.isoformat() else 'outside_window'
        return {'source_id':key,'report_url':url,'date':stamp,'date_evidence':proof,'date_basis':note,
                'status':disposition,'primary_records_available':int(counts[key])}
    with ThreadPoolExecutor(max_workers=12) as pool:
        report_rows = list(pool.map(check, sorted(sources.items())))
    included = {r['source_id']:r for r in report_rows if r['status']=='in_window'}
    selected = [dict(r, report_date=included[r['source_id']]['date'],
                     report_date_evidence=included[r['source_id']]['date_evidence']) for r in origins if r['source_id'] in included]
    return selected, {'window_start':start.isoformat(),'window_end':end.isoformat(),'reports':report_rows,
                      'window_reports':len(included),'unknown_date_reports':sum(r['status']=='unverified' for r in report_rows),
                      'outside_window_reports':sum(r['status']=='outside_window' for r in report_rows)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--snapshot',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.snapshot,a.output,report_window=recent)
