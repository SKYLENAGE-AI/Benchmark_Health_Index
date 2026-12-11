"""Find recent reports in first-party indexes, without pinning a model version."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from email.utils import parsedate_to_datetime
import json
import re
from urllib.parse import parse_qs, quote, urlsplit
from xml.etree import ElementTree as ET

HF_ORGS = {
    "Qwen": ("Alibaba", r"Qwen\d"),
    "moonshotai": ("Moonshot", r"Kimi-K\d"),
    "zai-org": ("Zhipu", r"GLM-\d"),
    "deepseek-ai": ("DeepSeek", r"DeepSeek-[VR]\d"),
    "MiniMaxAI": ("MiniMax", r"MiniMax-M\d"),
    "mistralai": ("Mistral", r"(?:Mistral-(?:Small|Medium|Large)|Devstral)-\d"),
    "google": ("Google", r"gemma-\d"),
    "meta-llama": ("Meta", r"Llama-\d"),
    "microsoft": ("Microsoft", r"Phi-\d"),
    "nvidia": ("NVIDIA", r"(?:NVIDIA-)?Nemotron-\d"),
}
INDEXES = (
    ("openai", "OpenAI", "https://openai.com/news/rss.xml"),
    ("anthropic", "Anthropic", "https://www.anthropic.com/sitemap.xml"),
    ("gemini", "Google", "https://deepmind.google/sitemap.xml"),
    ('qwen_blog', 'Alibaba', 'https://qwen.ai/api/v2/article/retrieval?type=qwen_ai&language=en-US'),
    *((f"hf_{org.lower()}", vendor, f"https://huggingface.co/api/models?author={org}&sort=createdAt&direction=-1&limit=60")
      for org, (vendor, _) in HF_ORGS.items()),
)
_VARIANT = re.compile(r"(?:^|-)(?:(?:mx|nv|[bm])?fp\d+[a-z]*|w\d+a\d+|bf\d+|awq|gptq|gguf|int[48]|mlx|qat|onnx|dspark|eagle\d*|exp|base|assistant|original|embedding|embed|rerank(?:er)?|safeguard|ocr|asr|tts|audio|image|live)(?:-|$)", re.I)
_RELEASE = re.compile(r"(?:introducing-)?gpt-(?P<major>\d+)(?:-(?P<minor>\d+))?-(?:astra(?:-sol)?|sol(?:-and-luna)?|luna|terra|mini|nano|pro)(?:-system-card)?$", re.I)
_CLAUDE = re.compile(r"claude-(?:(opus|sonnet|haiku|fable|mythos)(?:-and-mythos)?-(\d+)(?:-(\d+))?|(\d+)-(\d+)-(opus|sonnet|haiku))$", re.I)
_GEMINI = re.compile(r"gemini-(\d+)(?:-(\d+))?-(pro|flash(?:-lite)?|carbon|neon|hydrogen|argon)$", re.I)
_SAFE_REPO = re.compile(r"[\w.-]+/[A-Za-z0-9][A-Za-z0-9_.-]*$", re.ASCII)


def _iso(value: str) -> str:
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except (TypeError, ValueError):
        return ""


def _key_for_url(url: str) -> str:
    parts = urlsplit(url)
    path = re.sub(r"/(?:raw|resolve)/main/README\.md$", "/raw/main/README.md", parts.path)
    if parts.hostname == 'qwen.ai' and path.rstrip('/') == '/blog':
        return f"qwen.ai/blog?id={parse_qs(parts.query).get('id', [''])[0]}".casefold()
    return f"{parts.hostname}{path.rstrip('/')}".casefold()


def _from_hf(text: str, org: str) -> list[dict]:
    vendor, pattern = HF_ORGS[org]
    models = json.loads(text)
    if not isinstance(models, list):
        raise ValueError("unexpected model catalog shape")
    candidates = []
    seen = set()
    for item in models:
        repo = item.get("id", "") if isinstance(item, dict) else ""
        if not _SAFE_REPO.fullmatch(repo) or repo.split("/")[0].casefold() != org.casefold():
            continue
        slug = repo.split("/")[1]
        if (repo.casefold() in seen or not re.match(pattern, slug, re.I) or _VARIANT.search(slug)
                or item.get("private") or item.get("gated")):
            continue
        seen.add(repo.casefold())
        candidates.append({"id": f"latest_hf_{org.lower()}_{slug.lower()}", "vendor": vendor,
                           "url": f"https://huggingface.co/{quote(repo, safe='/')}/raw/main/README.md",
                           "format": "markdown", "dynamic": True, "primary_model": slug,
                           "discovered_date": _iso(item.get("createdAt") or ""), "keep_header_sup": org == "moonshotai"})
    # API returns creation order; explicitly use the date where supplied.
    return sorted(candidates, key=lambda s: s["discovered_date"], reverse=True)[:4]


def _xml_text(node: ET.Element, field: str) -> str:
    return next(((child.text or "").strip() for child in node if child.tag.rsplit("}", 1)[-1] == field), "")


def _from_index(text: str, kind: str, vendor: str) -> list[dict]:
    # These public indexes do not require entity declarations.
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.I):
        raise ValueError("unsupported XML declarations")
    root = ET.fromstring(text)
    candidates = []
    expected = {"openai": "openai.com", "anthropic": "www.anthropic.com", "gemini": "deepmind.google"}[kind]
    for node in root.iter() if kind == "openai" else root:
        if node.tag.rsplit("}", 1)[-1] != ("item" if kind == "openai" else "url"):
            continue
        url = _xml_text(node, "link" if kind == "openai" else "loc")
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != expected or parts.query or parts.fragment:
            continue
        slug = parts.path.rstrip("/").rsplit("/", 1)[-1]
        prefix = parts.path.strip("/").split("/")[:-1]
        family, version, published = "", (), ""
        if kind == "openai" and prefix == ["index"] and (m := _RELEASE.fullmatch(slug)):
            family = "gpt"
            version = tuple(int(v or 0) for v in m.groups())
            try:
                published = parsedate_to_datetime(_xml_text(node, "pubDate")).date().isoformat()
            except (ValueError, TypeError, OverflowError):
                pass
        elif kind == "anthropic" and prefix in ([], ["news"]) and (m := _CLAUDE.fullmatch(slug)):
            family = m[1] or m[6]
            version = (int(m[2] or m[4]), int(m[3] or m[5] or 0))
        elif kind == "gemini" and prefix == ["models", "model-cards"] and (m := _GEMINI.fullmatch(slug)):
            family = m[3]
            version = (int(m[1]), int(m[2] or 0))
            published = _iso(_xml_text(node, "lastmod"))
        else:
            continue
        candidates.append(((version, published, not prefix or kind != "anthropic"), family, {
            "id": f"latest_{kind}_{slug}", "url": url, "vendor": vendor, "dynamic": True,
            "primary_model": slug, "discovered_date": published,
        }))
    selected = []
    families: dict[str, int] = {}
    seen = set()
    for _, family, source in sorted(candidates, key=lambda item: item[0], reverse=True):
        if source["id"] in seen or families.get(family, 0) >= (7 if kind == "openai" else 1):
            continue
        if kind == "gemini" and selected and _GEMINI.fullmatch(source["primary_model"])[1] != _GEMINI.fullmatch(selected[0]["primary_model"])[1]:
            continue
        selected.append(source)
        families[family] = families.get(family, 0) + 1
        seen.add(source["id"])
    return selected[:8]


def _from_qwen_blog(text: str) -> list[dict]:
    from .vendor_report_sources import qwen_blog_source

    payload = json.loads(text)
    data = payload.get('data') if isinstance(payload, dict) else None
    articles = data.get('articles') if isinstance(data, dict) else None
    if not isinstance(articles, list):
        raise ValueError('unexpected Qwen index shape')
    sources = []
    for article in articles:
        if not isinstance(article, dict) or article.get('type') != 'qwen_ai' or article.get('language') != 'en-US':
            continue
        path, extra = article.get('path'), article.get('extra')
        if not isinstance(extra, dict) or not isinstance(path, str) or not re.fullmatch(
                r'qwen\d+(?:\.\d+)?(?:-(?:max|plus|turbo|flash|pro|\d+b|\d{4}|a\d+b))*', path, re.I):
            continue
        if not any(isinstance(tag, str) and tag.casefold() == 'release' for tag in extra.get('tags') or []):
            continue
        sources.append(qwen_blog_source(path, path, _iso(extra.get('date') or '')))
    return sorted(sources, key=lambda source: source['discovered_date'], reverse=True)[:8]


def discover_reports(fetch_text, *, timeout: float) -> tuple[list[dict], list[dict]]:
    """Return bounded newest-first candidates and explicit index diagnostics."""
    def run(index: tuple[str, str, str]) -> tuple[list[dict], dict]:
        key, vendor, url = index
        try:
            text = fetch_text(url, timeout)
            specs = (_from_hf(text, next(o for o in HF_ORGS if f"hf_{o.lower()}" == key))
                     if key.startswith("hf_") else _from_qwen_blog(text) if key == 'qwen_blog' else _from_index(text, key, vendor))
            if not specs:
                raise ValueError("no matching official report entries")
            return specs, {"id": key, "vendor": vendor, "url": url, "status": "online",
                           "candidates": [s["primary_model"] for s in specs]}
        except (OSError, EOFError, ValueError, LookupError, ET.ParseError) as exc:
            return [], {"id": key, "vendor": vendor, "url": url, "status": "offline",
                        "error": f"{type(exc).__name__}: {exc}", "candidates": []}

    with ThreadPoolExecutor(max_workers=13) as pool:
        results = list(pool.map(run, INDEXES))
    return [s for specs, _ in results for s in specs], [status for _, status in results]


def new_sources(discovered: list[dict], fixed: tuple[dict, ...]) -> list[dict]:
    seen = {_key_for_url(s["url"]) for s in fixed}
    result = []
    for source in discovered:
        key = _key_for_url(source["url"])
        if key not in seen:
            result.append(source)
            seen.add(key)
    return result